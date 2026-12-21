"""Context policy, separate from the checkpoint's historical safe/unsafe labels."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class HazardAssessment:
    status: str
    kind: str
    policy_version: str = 'mouth-proximity-v1'


def strong_detector_category(features, cfg):
    """Raw category evidence only, never a calibrated probability or contact claim."""
    policy = cfg.get('hazard_policy', {})
    label, score = features.get('object_label', ''), features.get('object_conf', math.nan)
    try:
        strong = math.isfinite(score) and score >= policy.get('detector_min_conf', .75)
    except TypeError:
        strong = False
    usable = (features.get('frame_valid', True) and features.get('source_ok', True)
              and features.get('detector_ok', False) and features.get('object_present', False)
              and not features.get('association_ambiguous', False))
    return label if usable and strong and isinstance(label, str) and label else None


def detector_hazard(features, cfg):
    """Independent category evidence; caller still requires visible stable mask+dwell.

    Boxes and unknown classes cannot supply confirmed localization regardless of score.
    """
    policy = cfg.get('hazard_policy', {})
    kinds = dict(policy.get('mouth_hazards', {}))
    kinds.update(policy.get('supplemental_hazards', {}))
    label = strong_detector_category(features, cfg)
    return HazardAssessment('known_hazard', kinds[label], 'mouth-proximity-v2') if label in kinds else None


def food_category(features, obj_class, class_conf, dataset_status, cfg):
    """Name of the food this person holds, or ''.

    Food when YOLO names a food class (food.detector_labels, e.g. COCO banana/apple/sandwich) with at
    least food.min_detector_conf, or, only when YOLO gives no label at all, when the ChildSUn crop
    classifier says a food class (food.classifier_classes) with at least food.classifier_min_conf.
    A non-food YOLO label (phone, cup...) is never overruled by the crop classifier, and a crop the
    classifier calls unsafe is never food. Says nothing about whether the food is safe to eat."""
    fc = cfg.get('food', {})
    if not fc.get('enabled', False) or dataset_status == 'unsafe':
        return ''
    if (not features.get('object_present', False) or features.get('association_ambiguous', False)
            or not features.get('frame_valid', True) or not features.get('source_ok', True)):
        return ''
    label, score = features.get('object_label', ''), features.get('object_conf', math.nan)
    label = label if isinstance(label, str) else ''

    def strong(value, threshold):
        try:
            return math.isfinite(value) and value >= threshold
        except TypeError:
            return False
    if label:
        return label if label in fc.get('detector_labels', []) and strong(score, fc.get('min_detector_conf', .5)) else ''
    if obj_class in fc.get('classifier_classes', []) and strong(class_conf, fc.get('classifier_min_conf', .8)):
        return obj_class
    return ''


def assess_hazard(category, dataset_status, cfg, object_gate=True):
    if not object_gate:
        return HazardAssessment('known_hazard','ablation_any_object')
    if dataset_status in ('none','uncertain'):
        return HazardAssessment('unclassified','unknown')
    kinds = cfg.get('hazard_policy',{}).get('mouth_hazards',{})
    kind = kinds.get(category)
    if kind and dataset_status == 'unsafe':
        return HazardAssessment('known_hazard',kind)
    # A toy/fruit/spoon label says nothing about size, fragments or suitability.
    return HazardAssessment('context_unknown','unknown')
