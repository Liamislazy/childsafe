import pandas as pd
import pytest

from childsafe.config import load_config
from childsafe.evaluation import trials


def tables():
    videos = pd.DataFrame([dict(video='a', split='dev', subject='p1', condition='light', consent='yes'),
                           dict(video='b', split='test', subject='p2', condition='light', consent='yes')])
    labels = pd.DataFrame([dict(video='a', start=0., end=5., label='non_event', activity='nose_scratch'),
                           dict(video='a', start=10., end=15., label='unsafe_mouthing', activity='phone')])
    return videos, labels


def test_validate_rejects_leaky_or_unconsented_trials():
    videos, labels = tables()
    trials.validate(videos, labels)
    with pytest.raises(ValueError, match='both dev and test'):
        trials.validate(videos.assign(subject='p1'), labels)
    with pytest.raises(ValueError, match='consent'):
        trials.validate(videos.assign(consent=['yes', 'no']), labels)
    with pytest.raises(ValueError, match='labels must be'):
        trials.validate(videos, labels.assign(label='eating'))


def features(cfg):
    """Hand near the mouth in both clips; a reliable phone mask at the mouth only in the second."""
    rows = []
    for i in range(80):
        t = i * .2
        phone, near = 10 <= t < 15, t < 5 or 10 <= t < 15
        d = .1 if near else 2.
        rows.append(dict(t=t, schema_version=2, person_id=1, session_id=1, video='a', frame_valid=True, source_ok=True,
                         mouth_visible=True, face_ok=True, hand_ok=True, detector_ok=True, classifier_ok=True,
                         object_present=phone, proximity_evidence=phone, object_label='cell phone' if phone else '',
                         object_conf=.9 if phone else float('nan'),
                         object_d_relative=.1 if phone else float('nan'), d_hand=d,
                         **{'d_face_width': d, 'd_' + cfg['landmarks']['normalizer']: d}))
    return pd.DataFrame(rows)


def test_compare_separates_the_full_system_from_distance_only():
    cfg = load_config()
    _, labels = tables()
    result = trials.compare([dict(video='a', features=features(cfg), labels=labels, duration=16.)], cfg)
    full, base = result['full'], result['distance_only']
    assert (full['hits'], full['false_alarms']) == (1, 0)
    assert (base['hits'], base['false_alarms']) == (1, 1)           # alarms on a bare hand
    assert result['known_hazards_only']['hits'] == 0                # a phone is not a listed hazard
    assert full['false_alarm_clips_by_activity'] == {'nose_scratch': '0/1'}
    assert base['false_alarm_clips_by_activity'] == {'nose_scratch': '1/1'}
    text = trials.markdown(result, 'x')
    assert '| full | 1/1 |' in text and 'nose_scratch' in text


def test_paired_test_counts_only_disagreements():
    r = trials.paired_p([True] * 6 + [False], [False] * 6 + [False])
    assert (r['only_first'], r['only_second']) == (6, 0) and r['p'] == pytest.approx(2 / 64)
    assert trials.paired_p([True], [True])['p'] == 1.
