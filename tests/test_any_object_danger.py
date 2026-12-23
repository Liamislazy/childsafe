"""rules.any_object_danger: any held object but food and the names in object_harm is DANGER at the mouth, with the
knife rule's evidence. Synthetic features check the rule, not model recognition."""
import pytest

from test_expanded_hazards import run   # replays every run and checks live == replay


@pytest.mark.parametrize('label', ['cell phone', 'sports ball', 'vase', 'remote'])
def test_any_non_food_object_with_a_reliable_mask_is_danger(label):
    out = run(category=label)
    assert out['level'] == 2 and out['reason'] == 'non-food object near mouth'


def test_food_at_the_mouth_stays_caution():
    out = run(category='banana')
    assert out['level'] == 1 and out['eating'] and out['reason'] == 'food near mouth'


@pytest.mark.parametrize('kwargs', [dict(mask=False), dict(detector_ok=False), dict(mouth_visible=False),
                                    dict(association_ambiguous=True), dict(frame_valid=False)])
def test_without_reliable_evidence_a_non_food_object_never_reaches_danger(kwargs):
    assert run(category='cell phone', **kwargs)['level'] <= 1


def test_known_hazards_keep_their_own_reason():
    out = run(category='scissors')
    assert out['level'] == 2 and out['reason'] == 'detected hazard near mouth in image'
