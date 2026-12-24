"""Context policy, separate from the checkpoint's historical safe/unsafe labels."""
from dataclasses import dataclass
import math

from childsafe.vision.tracking import iou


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


def _known_hazards(cfg):
    policy = cfg.get('hazard_policy', {})
    return {**policy.get('mouth_hazards', {}), **policy.get('supplemental_hazards', {})}


def named_harm(label, score, face_widths, cfg, kept='', kind=''):
    """What this name says about harm at the mouth: 'harmless', 'watch' (screen only), 'too_big', 'food' or ''.

    '' means alert: a dangerous name, one nobody listed, or a name YOLO is not sure of. `kept`: the name the same object
    had moments ago; it stays believed down to object_harm.keep_conf, so a score that wobbles does not raise an alert.
    `kind`: what the finer names agree on (vision/many_names.py). 'hazard' ends the quiet of a cup or a toy; 'food' makes
    food of what would alert, but never of a known hazard, nor of something small enough to be choked on: many small hard
    foods (peanut, longan) have no name the network could give."""
    if not isinstance(label, str) or not label or label in _known_hazards(cfg):
        return ''
    level = _yolos_harm(label, score, face_widths, cfg, kept)
    if kind == 'hazard' and level in ('harmless', 'watch'):
        return ''
    big_enough = isinstance(face_widths, (int, float)) and face_widths >= cfg.get('many_names', {}).get(
        'food_min_face_widths', .35)                                                # NaN, size unknown: no
    return 'food' if not level and kind == 'food' and big_enough and cfg.get('food', {}).get('enabled', False) else level


def _yolos_harm(label, score, face_widths, cfg, kept):
    rule, food = cfg.get('object_harm', {}), cfg.get('food', {})

    def believed(threshold):
        try:
            return score >= (min(threshold, rule.get('keep_conf', threshold)) if label == kept else threshold)
        except TypeError:
            return False
    if food.get('enabled', False) and label in food.get('detector_labels', []):
        return 'food' if believed(food.get('min_detector_conf', .5)) else ''
    if not rule.get('enabled', False) or not believed(rule.get('min_conf', .5)):
        return ''
    for level in ('harmless', 'watch'):
        if label in rule.get(level, []):
            return level
    big = isinstance(face_widths, (int, float)) and face_widths >= rule.get('too_big_face_widths', 2.5)     # NaN: no
    return 'too_big' if big and label in rule.get('too_big', []) else ''


def object_harm(features, dataset_status, cfg, kept=''):
    """named_harm for the object this person holds. A crop the classifier calls dangerous is never harmless, whatever
    YOLO calls it (a fork named "spoon"); something far bigger than a face is no crop the classifier can judge."""
    if (not features.get('object_present', False) or features.get('association_ambiguous', False)
            or not features.get('frame_valid', True) or not features.get('source_ok', True)):
        return ''
    kind = named_harm(features.get('object_label', ''), features.get('object_conf', math.nan),
                      features.get('object_face_widths', math.nan), cfg, kept, features.get('object_kind', ''))
    return '' if kind == 'food' or (dataset_status == 'unsafe' and kind != 'too_big') else kind


def pick_object(objects, distances, face_widths, cfg, current=None):
    """Index of the object a person's alert is about: the nearest to the mouth, but an object that can alert goes before a
    harmless one when both are at the mouth, so a cup never hides a coin. `current`: is this the object of the last frame?

    One object often gets two boxes with two names. The weaker name then counts only if it is a known hazard."""
    near, stay = cfg['temporal']['d_enter'], cfg['temporal']['d_exit']
    order = {'': 0, 'food': 1, 'watch': 1, 'harmless': 2, 'too_big': 2}
    known = _known_hazards(cfg)

    def key(i):
        o, d = objects[i], distances[i] if math.isfinite(distances[i]) else math.inf
        same = current is not None and current(o)
        second_name = o.label not in known and any(other.confidence > o.confidence and iou(o.box, other.box) > .7
                                                   for other in objects if other is not o)
        if d > (stay if same else near) or second_name:
            return 3, d
        return order[named_harm(o.label, o.confidence, face_widths[i], cfg, o.label if same else '', getattr(o, 'kind', ''))], d
    return min(range(len(objects)), key=key)


def food_category(features, obj_class, class_conf, dataset_status, cfg, kept=''):
    """Name of the food this person holds, or ''.

    Food when YOLO names a food class (food.detector_labels, e.g. COCO banana/apple/sandwich) with at
    least food.min_detector_conf, or, only when YOLO gives no label at all, when the ChildSUn crop
    classifier says a food class (food.classifier_classes) with at least food.classifier_min_conf.
    A non-food YOLO label (phone, cup...) is never overruled by the crop classifier, and a crop the
    classifier calls unsafe is never food. Says nothing about whether the food is safe to eat.
    `kept`: see named_harm."""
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
        kind = features.get('object_kind', '')
        if named_harm(label, score, features.get('object_face_widths', math.nan), cfg, kept, kind) != 'food':
            return ''
        return (features.get('object_name') or 'food') if kind == 'food' and label not in fc.get('detector_labels', []) else label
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
