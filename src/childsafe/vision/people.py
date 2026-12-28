"""Person crop transforms and landmark ownership in original-image coordinates."""
from dataclasses import dataclass
import cv2
import numpy as np
import time
from childsafe.vision.tracking import iou, to_original


@dataclass(frozen=True)
class PersonCrop:
    box: tuple[int,int,int,int]
    scale: float


class FaceSearch:
    """Where to look for one person's face.

    MediaPipe's face finder shrinks whatever it is given to 128 px and misses a face narrower than about a fifth of
    it, which is what someone two metres from the camera has in a whole frame. So it gets a square: around the face
    of a moment ago, else around the head end of the person's box, and in turn everything that is searched for hands.
    """
    def __init__(self):
        self.last=None                      # (centre x, centre y, size, time) of the last face
        self.turn=0                         # which place is next while there is no face
        self.wide=-float('inf')             # when a place was last searched that did not come from a face

    def places(self,box,crop,w,h,cfg):
        bw,bh=box[2]-box[0],box[3]-box[1]
        def head(part):
            side=max(24.,min(1.1*bw,part*bh))
            return _square((box[0]+box[2])/2,box[1]+.4*side,side,w,h)
        return [head(part) for part in cfg.get('face_head_parts',(.75,.6))]+[crop]

    def next(self,box,crop,w,h,t,cfg):
        """The place to search now. Every call without a face in between gives another one."""
        places,follow=self.places(box,crop,w,h,cfg),None
        if self.last is not None and 0<=t-self.last[3]<=cfg.get('face_follow_s',.6):
            x,y,size,_=self.last; x0,y0,x1,y1=places[0]
            on_the_head=x0<=x<=x1 and y0<=y<=y1 and size>=.15*(x1-x0)
            # A face elsewhere may be a print on a shirt or someone behind: now and then the head is searched as well.
            if on_the_head or 0<=t-self.wide<cfg.get('face_check_s',2.):
                follow=_square(x,y,size*cfg.get('face_follow_scale',2.),w,h)
        if follow is not None:
            place,self.last=follow,None     # if the face is gone from there, the next call looks elsewhere
        else:
            place=places[self.turn%len(places)]; self.turn+=1; self.wide=t
        return place if min(place[2]-place[0],place[3]-place[1])>=16 else crop

    def found(self,face,t):
        low,high=face[:,:2].min(0),face[:,:2].max(0)
        self.last=(*((low+high)/2),float((high-low).max()),t); self.turn=0


def _square(x,y,side,w,h):
    x0,y0=x-side/2,y-side/2
    return (int(max(0,x0)),int(max(0,y0)),int(min(w,x0+side)),int(min(h,y0+side)))


def _plan(box,w,h,cfg,lone,grow=0.):
    """Which part of the picture to search for this person, and whether to enlarge it."""
    bw,bh=box[2]-box[0],box[3]-box[1]
    far=bool(cfg.get('zoom',True) and bh<cfg.get('zoom_below_frac',.6)*h)
    if lone and not far:
        return (0,0,w,h),far
    mx,my=(int(bw*.15),int(bh*.1)) if far else (int(bw*grow),int(bh*grow))
    return (max(0,box[0]-mx),max(0,box[1]-my),min(w,box[2]+mx),min(h,box[3]+my)),far


def _cut(rgb,place,target=0,most=3.):
    """That part of the picture, enlarged until its longest side is `target`, and by how much."""
    image=rgb[place[1]:place[3],place[0]:place[2]]; scale=1.
    longest=max(image.shape[:2])
    if 0<longest<target:
        scale=min(target/longest,most)
        image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image),scale


def _look(detector,rgb,crop,far,t,cfg,face_place=None):
    h,w=rgb.shape[:2]
    image,scale=_cut(rgb,crop,cfg.get('zoom_target_px',640) if far else 0,cfg.get('zoom_max_scale',3.))
    if face_place is None or not _apart(detector,cfg):
        return to_original(detector.detect(image,t),crop,w,h,scale)
    head,enlarged=_cut(rgb,face_place,cfg.get('face_square_px',256))
    lm=detector.detect(image,t,head)
    face,lm.face=lm.face,None
    lm=to_original(lm,crop,w,h,scale)
    lm.face=_back(face,face_place,enlarged)
    return lm


def _apart(detector,cfg):
    return bool(cfg.get('face_square',True) and getattr(detector,'finds_face_apart',False))


def _back(face,place,scale):
    return None if face is None else face/np.float32(scale)+np.array([place[0],place[1],0],np.float32)


class EarlyLook:
    """Face and hands of someone who was in the last picture, looked for where they were then, while the object
    detector is still busy with this picture. Used only if they are still there; otherwise they are looked for again."""
    def __init__(self,submit,detector,rgb,box,lone,t,cfg,search=None):
        h,w=rgb.shape[:2]
        self.box,self.lone=box,lone
        self.crop,self.far=_plan(box,w,h,cfg,lone,grow=.06)
        place=search.next(box,self.crop,w,h,t,cfg) if search is not None and _apart(detector,cfg) else None
        self.answer=submit(_look,detector,rgb,self.crop,self.far,t,cfg,place)

    def fits(self,box,far,lone):
        if (far,lone)!=(self.far,self.lone): return False
        if lone and not far: return True                      # the whole picture either way: the same answer
        slack=(.02*(box[2]-box[0]),.02*(box[3]-box[1]))
        return (iou(box,self.box)>=.8 and box[0]>=self.crop[0]-slack[0] and box[1]>=self.crop[1]-slack[1]
                and box[2]<=self.crop[2]+slack[0] and box[3]<=self.crop[3]+slack[1])


def detect_person(detector,rgb,box,t,cfg,lone=False,deadline=None,early=None,search=None):
    h,w=rgb.shape[:2]
    crop,far=_plan(box,w,h,cfg,lone)
    if early is not None and early.fits(box,far,lone):
        lm=early.answer.result()
    else:
        place=search.next(box,crop,w,h,t,cfg) if search is not None and _apart(detector,cfg) else None
        lm=_look(detector,rgb,crop,far,t,cfg,place)
    return _own(detector,rgb,box,t,cfg,lm,deadline,crop,search)


def _own(detector,rgb,box,t,cfg,lm,deadline,crop=None,search=None):
    """Keep the face and hands inside this person's box; look once more for a missing face, and for a missing hand
    near the mouth."""
    h,w=rgb.shape[:2]
    def inside(points):
        return box[0]<=points[:,0].mean()<=box[2] and box[1]<=points[:,1].mean()<=box[3]
    def time_for(budget):
        return deadline is None or deadline-time.perf_counter()>=budget
    if lm.face is not None and not inside(lm.face): lm.face=None
    lm.head_recovery_attempted=False; lm.head_recovery_found=False; lm.head_recovery_angle=0.
    if lm.face is None and cfg.get('head_recovery', False):
        from childsafe.vision.head_recovery import recover_face_in_person_box
        face, meta = recover_face_in_person_box(detector, rgb, box, t, cfg, deadline)
        lm.head_recovery_attempted = bool(meta.get('attempted', False))
        lm.head_recovery_angle = float(meta.get('angle', 0.0))
        if face is not None:
            lm.face = face
            lm.head_recovery_found = True
    owned=[i for i,hand in enumerate(lm.hands) if inside(hand)]
    lm.hands=[lm.hands[i] for i in owned]
    if hasattr(lm,'handedness'):
        lm.handedness=[lm.handedness[i] for i in owned if i<len(lm.handedness)]
    if search is not None and _apart(detector,cfg):
        if lm.face is None and time_for(cfg.get('face_retry_budget_s',.03)):
            place=search.next(box,crop,w,h,t,cfg)
            head,enlarged=_cut(rgb,place,cfg.get('face_square_px',256))
            face,matrix=detector.detect_face(head)
            face=_back(face,place,enlarged)
            if face is not None and inside(face): lm.face,lm.face_matrix=face,matrix
        if lm.face is not None: search.found(lm.face,t)
    lm.hand_roi_attempted=False; lm.hand_roi_found=0; lm.hand_roi_error=''
    if (cfg.get('hand_roi_retry',False) and not lm.hands and lm.face is not None
            and hasattr(detector,'detect_hands') and time_for(cfg.get('hand_roi_budget_s',.045))):
        from childsafe.vision.geometry import face_measures
        fm=face_measures(lm.face); fw=fm['face_width']
        if fw>=cfg.get('hand_roi_min_face_px',40):
            side=min(max(fw*cfg.get('hand_roi_scale',3.),cfg.get('hand_roi_min_px',128)),min(w,h))
            if side*side<=cfg.get('hand_roi_max_frame_frac',.35)*w*h:
                center=fm['mouth']+np.array([0.,fw*.35])
                rx=int(min(max(center[0]-side/2,0),w-side))
                ry=int(min(max(center[1]-side/2,0),h-side))
                roi=(rx,ry,int(rx+side),int(ry+side))
                lm.hand_roi_attempted=True; lm.hand_roi_box=roi
                try:
                    retry=to_original(detector.detect_hands(np.ascontiguousarray(rgb[roi[1]:roi[3],roi[0]:roi[2]]),t),roi,w,h)
                    owned=[i for i,hand in enumerate(retry.hands) if inside(hand)]
                    lm.hands=[retry.hands[i] for i in owned]
                    lm.handedness=[retry.handedness[i] for i in owned if i<len(retry.handedness)]
                    lm.hand_roi_found=len(lm.hands)
                except Exception as exc:
                    lm.hand_roi_error=type(exc).__name__  # keep the primary face result
    return lm


def one_face_each(people,boxes,share=.5):
    """Take a face away from everyone but the person whose head it can be, and say from whom. With one box in front
    of another, the search for a face that is turned away finds the neighbour's."""
    robbed=set()
    faces=[(pid,lm.face) for pid,lm in people.items() if lm is not None and lm.face is not None and pid in boxes]
    def off(pid,face):                      # how far the face is from the middle of the top of that person's box
        x0,y0,x1,y1=boxes[pid]; x,y=face[:,:2].mean(0)
        return abs(x-(x0+x1)/2)/max(x1-x0,1)+abs(y-y0)/max(y1-y0,1)
    for i,(a,first) in enumerate(faces):
        for b,second in faces[i+1:]:
            if a in robbed or b in robbed: continue
            size=min(np.ptp(first[:,0]),np.ptp(second[:,0]))
            if np.linalg.norm(first[:,:2].mean(0)-second[:,:2].mean(0))<share*size:
                robbed.add(a if off(a,first)>off(b,second) else b)
    for pid in robbed: people[pid].face=people[pid].face_matrix=None
    return robbed
