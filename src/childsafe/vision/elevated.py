"""Conservative image-plane proximity and uncalibrated elevated-view quality gates."""
from __future__ import annotations

import math

import cv2
import numpy as np

MOUTH_POLYGON = [78, 13, 308, 14]
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
LAPLACE = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)


def mouth_center(lm):
    """Mean of the four mouth landmarks (two corners, upper and lower lip), in pixels."""
    if lm is None or getattr(lm, 'face', None) is None:
        return (math.nan, math.nan)
    pts = np.asarray(lm.face, float)[MOUTH_POLYGON, :2]
    return tuple(float(v) for v in pts.mean(0)) if np.isfinite(pts).all() else (math.nan, math.nan)


def mask_tip(mask, point):
    """Visible mask pixel nearest to `point` (the object's end towards the mouth), in pixels.

    Used to match the same physical end of an object across two camera views. It is a measured
    pixel of the mask, never extrapolated past what the camera sees.
    """
    if mask is None or not all(math.isfinite(v) for v in point):
        return (math.nan, math.nan)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return (math.nan, math.nan)
    i = int(np.argmin((xs - point[0]) ** 2 + (ys - point[1]) ** 2))
    return (float(xs[i]), float(ys[i]))


def mask_region_distance(mask, polygon):
    """Minimum distance from visible foreground pixel centers to a convex mouth region.

    Tests/use rely only on visible masks, never a box center or an inferred object tip.
    Polygon winding may be either direction. Distances are pixels, not centimetres.
    """
    polygon = np.asarray(polygon, float)
    if mask is None or len(polygon) < 3 or not np.isfinite(polygon).all():
        return math.nan
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return math.nan
    a, b = polygon, np.roll(polygon, -1, axis=0)
    segments = b-a
    # 1) Only pixels inside the polygon's bounding box can lie inside the (convex) mouth region.
    px0, py0 = np.floor(polygon.min(0)).astype(int)
    px1, py1 = np.ceil(polygon.max(0)).astype(int)
    px0, py0 = max(px0, 0), max(py0, 0)
    ys, xs = np.nonzero(mask[py0:py1+1, px0:px1+1]) if px1 >= 0 and py1 >= 0 else ((), ())
    if len(xs):
        delta = np.column_stack((xs+px0, ys+py0))[:,None,:]-a[None,:,:]
        cross = segments[None,:,0]*delta[:,:,1]-segments[None,:,1]*delta[:,:,0]
        if (np.all(cross >= -1e-8,axis=1) | np.all(cross <= 1e-8,axis=1)).any():
            return 0.
    # 2) Otherwise the nearest mask pixel is on the mask boundary (an interior pixel always has a
    # neighbour closer to an outside convex region), so only boundary pixels are measured. Same
    # distances as measuring every pixel, within <1 px, at a fraction of the cost for large masks.
    y0, y1, x0, x1 = rows[0], rows[-1]+1, cols[0], cols[-1]+1
    roi = np.pad(mask[y0:y1, x0:x1], 1).astype(np.uint8)
    boundary = roi.astype(bool) & ~cv2.erode(roi, CROSS).astype(bool)
    ys, xs = np.nonzero(boundary[1:-1, 1:-1])
    best = math.inf
    for start in range(0,len(xs),8192):
        points = np.column_stack((xs[start:start+8192]+x0,ys[start:start+8192]+y0))
        delta = points[:,None,:]-a[None,:,:]
        projection = np.clip((delta*segments[None,:,:]).sum(2) /
                             np.maximum((segments*segments).sum(1),1e-9),0,1)
        distances = np.linalg.norm(delta-projection[:,:,None]*segments[None,:,:],axis=2)
        best = min(best,float(distances.min()))
    return best


def light(roi):
    """(brightness, sharpness): mean gray level and variance of the 4-neighbour Laplacian."""
    if not roi.size:
        return 0., 0.
    red, green, blue = cv2.split(roi)
    total = cv2.add(cv2.add(red, green, dtype=cv2.CV_16U), blue, dtype=cv2.CV_16U)   # exact sum
    gray = total.astype(np.float32) * np.float32(1/3)
    if min(gray.shape[:2]) <= 2:
        return float(cv2.mean(gray)[0]), 0.
    lap = cv2.filter2D(gray, cv2.CV_32F, LAPLACE, borderType=cv2.BORDER_REPLICATE)[1:-1,1:-1]
    return float(cv2.mean(gray)[0]), float(cv2.meanStdDev(lap)[1][0, 0] ** 2)


class ElevatedQuality:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prev_mouth = self.prev_t = None

    def measure(self, rgb, lm, features, whole=None):
        """whole: gives light(rgb), so that several people without a visible face share one calculation."""
        qc = self.cfg
        h, w = rgb.shape[:2]
        bounds = (0, 0, w, h)
        if lm is not None and lm.face is not None:
            points = lm.face[:, :2]
            if np.isfinite(points).all():
                lo, hi = np.floor(points.min(0)).astype(int), np.ceil(points.max(0)).astype(int) + 1
                bounds = (max(0, int(lo[0])), max(0, int(lo[1])),
                          min(w, int(hi[0])), min(h, int(hi[1])))
        x0, y0, x1, y1 = bounds
        roi = rgb[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else rgb[:0, :0]
        whole_picture = bounds == (0, 0, w, h)
        # Sharpness is judged at one face size. The same face with more pixels has softer steps between neighbours, so
        # measured on the original pixels a sharp face close to an HD camera scored lower than a small one far away.
        most = qc.get('sharpness_face_px', 64)
        if not whole_picture and most and max(roi.shape[:2]) > most:
            scale = most / max(roi.shape[:2])
            roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        brightness, sharpness = whole() if whole is not None and whole_picture else light(roi)
        reasons = []
        if not qc.get('min_brightness',40) <= brightness <= qc.get('max_brightness',220):
            reasons.append('poor exposure')
        if sharpness < qc.get('min_sharpness',20):
            reasons.append('blurred image')
        visible = lm is not None and lm.face is not None
        yaw = pitch = math.nan
        face_px = float(features.get('face_width', 0))
        mouth_px = hand_px = 0.
        zoom = float(getattr(lm, 'scale', 1.) or 1.) if lm is not None else 1.
        if visible:
            # Coordinates have already been mapped to original pixels. Zoom adds no detail.
            if face_px < qc.get('min_face_px',40):
                reasons.append('face too small')
                visible = False
            matrix = getattr(lm,'face_matrix',None)
            if matrix is None or np.shape(matrix) != (4,4) or not np.isfinite(matrix).all():
                reasons.append('head orientation unavailable')
                visible = False
            else:
                rotation = np.asarray(matrix)[:3,:3]
                # Remove any uniform scale; these are camera-image orientation proxies.
                rotation = rotation / np.maximum(np.linalg.norm(rotation,axis=0),1e-9)
                yaw = math.degrees(math.atan2(-rotation[2,0], math.hypot(rotation[0,0],rotation[1,0])))
                pitch = math.degrees(math.atan2(rotation[2,1],rotation[2,2]))
                if abs(yaw) > qc.get('max_yaw_deg',60) or abs(pitch) > qc.get('max_pitch_deg',45):
                    reasons.append('mouth hidden by head orientation')
                    visible = False
            mouth = lm.face[MOUTH_POLYGON,:2]
            mouth_px = float(np.ptp(mouth[:,0]))
            if mouth_px < qc.get('min_mouth_px',4):
                reasons.append('mouth too small')
                visible = False
            current = mouth.mean(0)
            if self.prev_mouth is not None and 0 < lm.t-self.prev_t <= .25:
                jitter = float(np.linalg.norm(current-self.prev_mouth)/max(features.get('face_width',1),1))
                if jitter > qc.get('max_landmark_jump',.35):
                    reasons.append('unstable mouth landmarks')
                    visible = False
            self.prev_mouth,self.prev_t = current,lm.t
            if lm.hands:
                hand_extent = max(float(np.ptp(hand[:,:2],axis=0).max()) for hand in lm.hands)
                hand_px = hand_extent
                if hand_extent < qc.get('min_hand_px',10):
                    reasons.append('hand too small')
            else:
                reasons.append('no observable hand')
        if 'poor exposure' in reasons or 'blurred image' in reasons:
            visible = False
        return dict(mouth_visible=visible, head_yaw=yaw, head_pitch=pitch,
                    brightness=brightness, sharpness=sharpness, quality_reasons=reasons,
                    quality_schema_version=3, quality_roi_x0=x0, quality_roi_y0=y0,
                    quality_roi_x1=x1, quality_roi_y1=y1, landmark_scale=zoom,
                    original_face_px=face_px, original_mouth_px=mouth_px, original_hand_px=hand_px)


def box_region_distance(box,polygon,width,height):
    """Distance of a clipped rectangle to the mouth; candidate evidence ONLY.

    Compute rectangle geometry directly; never manufacture foreground pixels or
    claim the rectangle contains a visible object tip.
    """
    if box is None or len(box)!=4 or not np.isfinite(box).all():
        return math.nan
    x0,y0,x1,y1=box
    x0,y0,x1,y1=max(0,x0),max(0,y0),min(width,x1),min(height,y1)
    if x1<=x0 or y1<=y0:
        return math.nan
    mouth=np.asarray(polygon,dtype=np.float32)
    if len(mouth)<3 or not np.isfinite(mouth).all():
        return math.nan
    mouth=cv2.convexHull(mouth).reshape(-1,2)
    rect=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],dtype=np.float32)
    if ((mouth[:,0]>=x0)&(mouth[:,0]<=x1)&(mouth[:,1]>=y0)&(mouth[:,1]<=y1)).any():
        return 0.
    if len(mouth)>=3 and cv2.intersectConvexConvex(rect,mouth)[0]>0:
        return 0.
    def vertices_to_edges(points,region):
        edges=np.roll(region,-1,axis=0)-region
        delta=points[:,None,:]-region[None,:,:]
        projection=np.clip((delta*edges).sum(2)/np.maximum((edges*edges).sum(1),1e-9),0,1)
        return float(np.linalg.norm(delta-projection[:,:,None]*edges,axis=2).min())
    return min(vertices_to_edges(mouth,rect),vertices_to_edges(rect,mouth))


def object_proximity(detection, lm, f, cfg):
    mask = detection.mask if detection is not None else None
    mask_present = (mask is not None and mask.shape == (lm.height,lm.width) and
                    np.count_nonzero(mask) >= cfg.get('min_mask_px',16)) if lm is not None else False
    mask_ok = mask_present and detection.confidence >= cfg.get('min_mask_conf',.6)
    geometry_ok=False
    if mask_present:
        ys,xs=np.nonzero(mask)
        x0,y0,x1,y1=detection.box
        inside=((xs>=x0-2)&(xs<x1+2)&(ys>=y0-2)&(ys<y1+2)).mean()
        roi=mask[ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(roi,connectivity=8)
        dominant=float(stats[1:,cv2.CC_STAT_AREA].max())/len(xs)
        geometry_ok=(inside>=cfg.get('min_mask_in_box',.8) and dominant>=cfg.get('min_mask_component_fraction',.8))
    mask_ok=mask_ok and geometry_ok
    # mouth_claimed: no hand found, but the object was assigned because it touches this mouth.
    holder = f.get('hand_ok',False) or f.get('mouth_claimed',False)
    observable = (f.get('mouth_visible',False) and holder and
                  not f.get('association_ambiguous',False) and
                  'hand too small' not in f.get('quality_reasons',[]))
    trusted = (mask_ok and f.get('mouth_visible',False) and holder and
               not f.get('association_ambiguous',False) and 'hand too small' not in f.get('quality_reasons',[]))
    # Low-confidence localization can request attention, but never supplies
    # confirmed evidence or dwell toward a danger alert.
    candidate = (detection is not None and observable and
                 detection.confidence >= cfg.get('min_candidate_mask_conf',.5))
    candidate_mask = candidate and mask_present and geometry_ok
    measured = (mask_region_distance(mask,lm.face[MOUTH_POLYGON,:2])
                if trusted or candidate_mask else math.nan)
    d_px = measured if trusted else math.nan
    candidate_px = measured if candidate_mask else (
        box_region_distance(detection.box,lm.face[MOUTH_POLYGON,:2],lm.width,lm.height) if candidate else math.nan)
    candidate_source=('mask' if candidate_mask else 'box') if math.isfinite(candidate_px) else ''
    box=detection.box if detection is not None else (math.nan,)*4
    mouth = mouth_center(lm) if f.get('mouth_visible', False) else (math.nan, math.nan)
    tip = mask_tip(mask, mouth) if mask_present and geometry_ok else (math.nan, math.nan)
    return dict(mask_reliable=mask_ok, mouth_x=mouth[0], mouth_y=mouth[1],
                object_face_widths=max(box[2]-box[0],box[3]-box[1])/max(f.get('face_width',math.nan),1),
                object_tip_x=tip[0], object_tip_y=tip[1], proximity_evidence=bool(trusted), object_d_px=d_px,
                mask_geometry_ok=geometry_ok,
                object_d_relative=d_px/max(f.get('face_width',1),1) if trusted else math.nan,
                candidate_object_d_relative=candidate_px/max(f.get('face_width',1),1) if candidate else math.nan,
                candidate_object_d_px=candidate_px if candidate else math.nan,
                candidate_localization=candidate_source,
                object_mask_pixels=int(np.count_nonzero(mask)) if mask is not None else 0,
                object_box_width_px=box[2]-box[0],object_box_height_px=box[3]-box[1],
                object_x0=box[0],object_y0=box[1],object_x1=box[2],object_y1=box[3],
                object_label=detection.label if detection is not None else '',
                object_conf=detection.confidence if detection is not None else math.nan,
                object_name=detection.name if detection is not None else '',
                object_name_conf=detection.name_conf if detection is not None else math.nan,
                object_kind=detection.kind if detection is not None else '')
