"""Per-person object assignment and temporal mask evidence, without physical-distance claims."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from childsafe.vision.tracking import iou,object_candidates


def same_object(prev_box,prev_label,obj,decisive=None):
    """Is `obj` the object of the last picture? `decisive`: names that raise no alert, and knife, fork, scissors. With it, a
    box that has hardly moved stays the same object under another name, unless one of the two is decisive: time as a cup
    never counts for a phone, nor time as a knife for a spoon."""
    if prev_label!=obj.label:
        return (decisive is not None and prev_label not in decisive and obj.label not in decisive
                and iou(prev_box,obj.box)>=.5)
    if iou(prev_box,obj.box)>=.2: return True
    a=np.asarray(prev_box); b=np.asarray(obj.box)
    size=max(a[2]-a[0],a[3]-a[1])
    return np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)<=size


@dataclass
class ObjectAssignments:
    owned: dict
    ambiguous: set


def assign_objects(objects,people,landmarks,max_distance_ratio=1.5,at_mouth=None,matters=None):
    """Each object goes to the one person with a hand near it. With the hands of several people near it:
      - at_mouth {id(object): person}: it belongs to the one whose mouth it is at, whoever's hand is near. A child with a
        toothbrush next to a parent raised nothing before 24/12/2026;
      - otherwise nobody gets it. The people become ambiguous, which stops every alert about them, only for an object
        that `matters` in a hand (knife, scissors, fork). A table between two people says nothing about either.
    Without at_mouth and matters: every such object makes them ambiguous."""
    result=ObjectAssignments({p.person_id:[] for p in people},set())
    for obj in objects:
        ids=object_candidates(obj,people,landmarks,max_distance_ratio=max_distance_ratio)
        if len(ids)>1 and at_mouth and at_mouth.get(id(obj)) in ids: ids=[at_mouth[id(obj)]]
        if len(ids)==1: result.owned[ids[0]].append(obj)
        elif ids and (matters is None or obj.label in matters): result.ambiguous.update(ids)
    return result


def sharp_without_hand(objects,people,landmarks,labels,min_conf,min_inside=.5):
    """A fist around a knife handle often hides the hand from the landmark model (0 of 113 knife
    frames in one webcam test). A confident knife/scissors no hand claimed goes to the one person
    whose box holds at least min_inside of it, when that person has no observable hand."""
    out={}
    for obj in objects:
        if obj.label not in labels or obj.confidence<min_conf: continue
        x0,y0,x1,y1=obj.box; area=max((x1-x0)*(y1-y0),1e-9)
        inside=[p for p in people if max(0,min(x1,p.box[2])-max(x0,p.box[0]))*
                max(0,min(y1,p.box[3])-max(y0,p.box[1]))/area>=min_inside]
        if len(inside)==1:
            lm=landmarks.get(inside[0].person_id)
            if lm is None or not len(lm.hands): out.setdefault(inside[0].person_id,[]).append(obj)
    return out


def object_at_mouth(objects,people,landmarks,max_face_widths=.35,max_size_face_widths=2.5,min_inside=.5,
                    small_face_widths=0.,small_min_inside=.1):
    """An object at the mouth that no hand claimed: a hand gripping it is often lost by the landmark
    model, and a pacifier or toy can sit in the mouth with the hands elsewhere. It goes to the one
    person whose mouth its box comes within max_face_widths of (face visible), when at least
    min_inside of the box lies in that person's box and the object is not larger than
    max_size_face_widths face widths (a shelf or screen behind the head is not a held object).
    When nobody qualifies, small_min_inside of a box up to small_face_widths is enough: of somebody bent over a table YOLO
    often boxes only the upper body, and the fork at the mouth sticks out of that box.
    Two candidate people: nobody gets it. Proximity, mask stability and dwell are still checked later."""
    from childsafe.vision.geometry import face_measures
    out={}
    for obj in objects:
        x0,y0,x1,y1=obj.box; area=max((x1-x0)*(y1-y0),1e-9)
        owners,loose=[],[]
        for p in people:
            lm=landmarks.get(p.person_id)
            if lm is None or lm.face is None or getattr(p,'ambiguous',False): continue
            fm=face_measures(lm.face); mx,my=fm['mouth']; fw=max(fm['face_width'],1e-6)
            gap=math.hypot(max(x0-mx,0.,mx-x1),max(y0-my,0.,my-y1))
            inside=max(0,min(x1,p.box[2])-max(x0,p.box[0]))*max(0,min(y1,p.box[3])-max(y0,p.box[1]))/area
            size=max(x1-x0,y1-y0)/fw
            if gap<=max_face_widths*fw and size<=max_size_face_widths:
                if inside>=min_inside: owners.append(p.person_id)
                elif size<=small_face_widths and inside>=small_min_inside: loose.append(p.person_id)
        owners=owners or loose
        if len(owners)==1: out.setdefault(owners[0],[]).append(obj)
    return out


class MaskEvidence:
    def __init__(self,cfg,max_gap_s=.25,decisive=None):
        self.cfg,self.max_gap_s,self.decisive=cfg,max_gap_s,decisive      # decisive: see same_object
        self.reset()

    def reset(self):
        self.previous=None; self.observed_s=0.; self.missing=False

    def apply(self,obj,t,proximity):
        result=dict(proximity); stable=False
        # Confidence hysteresis (quality.mask_conf_hold): YOLO's score for one held object swings
        # around min_mask_conf frame to frame (0.41-0.85 for a phone at the mouth, median 0.59, in one
        # webcam session). The same object, seen with a reliable mask in the previous frame, keeps
        # its reliable mask while its score stays >= mask_conf_hold, its mask passes the geometry
        # checks and its distance is measured from that mask. A new object still needs min_mask_conf.
        hold=self.cfg.get('mask_conf_hold')
        if (hold is not None and obj is not None and not result.get('mask_reliable') and self.previous is not None
                and not self.missing and result.get('candidate_localization')=='mask'
                and obj.confidence>=hold and 0<t-self.previous[0]<=self.max_gap_s
                and same_object(self.previous[1],self.previous[2],obj,self.decisive)):
            result.update(mask_reliable=True,proximity_evidence=True,mask_conf_held=True,
                          object_d_relative=result['candidate_object_d_relative'],
                          object_d_px=result.get('candidate_object_d_px',math.nan))
        if obj is None and self.previous is not None and 0<t-self.previous[0]<=self.max_gap_s:
            self.missing=True  # pause: never add an unobserved interval to stability
        elif obj is None or not result.get('mask_reliable'):
            self.reset()
        else:
            ys,xs=np.nonzero(obj.mask)
            crop=obj.mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
            signature=cv2.resize(crop.astype(np.uint8),(32,32),interpolation=cv2.INTER_NEAREST).astype(bool)
            area=int(obj.mask.sum())
            if self.previous is not None:
                pt,box,label,old_signature,old_area=self.previous
                overlap=np.count_nonzero(signature&old_signature)/max(np.count_nonzero(signature|old_signature),1)
                continuous=(0<t-pt<=self.max_gap_s and same_object(box,label,obj,self.decisive) and
                            max(area,old_area)/max(min(area,old_area),1)<=self.cfg.get('max_mask_area_ratio',2.) and
                            overlap>=self.cfg.get('min_mask_shape_iou',.5))
                if not continuous:
                    self.observed_s=0.
                elif not self.missing:
                    self.observed_s+=t-pt
            else: self.observed_s=0.
            self.previous=(t,obj.box,obj.label,signature,area)
            self.missing=False
            stable=self.observed_s+1e-9>=self.cfg.get('mask_stability_s',.1)
        result['mask_temporally_stable']=stable
        if not stable:
            result.update(proximity_evidence=False,object_d_px=math.nan,object_d_relative=math.nan)
        return result
