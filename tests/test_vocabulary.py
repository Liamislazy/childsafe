"""The list of names (configs/ten_vat.txt) and how the names of public photo sets map to it."""
import pytest

from childsafe.config import load_config
from childsafe.data import name_map
from childsafe.vision import vocabulary

COCO = ('person bicycle car motorcycle airplane bus train truck boat,traffic light,fire hydrant,stop sign,parking meter,bench bird cat dog '
        'horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard,sports ball,kite,'
        'baseball bat,baseball glove,skateboard surfboard,tennis racket,bottle,wine glass,cup fork knife spoon bowl banana apple sandwich '
        'orange broccoli carrot,hot dog,pizza donut cake chair couch,potted plant,bed,dining table,toilet tv laptop mouse remote keyboard,'
        'cell phone,microwave oven toaster sink refrigerator book clock vase scissors,teddy bear,hair drier,toothbrush')
TWO_WORDS = {'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'sports ball', 'baseball bat', 'baseball glove', 'tennis racket',
             'wine glass', 'hot dog', 'potted plant', 'dining table', 'cell phone', 'teddy bear', 'hair drier'}


def coco():
    return [n for part in COCO.split(',') for n in ([part] if part in TWO_WORDS else part.split())]


def test_names_are_unique_in_both_languages_and_grouped():
    names = vocabulary.read()
    assert len(names) > 600
    shown = [vietnamese for vietnamese, _ in names.values()]
    assert len(set(shown)) == len(shown)
    assert all(group for _, group in names.values())


def test_every_yolo_name_has_a_vietnamese_one():
    assert len(coco()) == 80
    assert [n for n in coco() if vocabulary.vietnamese(n) == n] == ['pizza']          # the same word


def test_unknown_name_is_shown_as_it_is():
    assert vocabulary.vietnamese('flux capacitor') == 'flux capacitor' and vocabulary.group('flux capacitor') == ''


def test_a_broken_line_is_reported_with_its_number(tmp_path):
    file = tmp_path / 'names.txt'
    file.write_text('[nhóm]\nspoon = cái muỗng\nfork\n', encoding='utf-8')
    with pytest.raises(ValueError, match='dòng 3'):
        vocabulary.read(file)
    file.write_text('[nhóm]\nspoon = cái muỗng\nspoon = muỗng\n', encoding='utf-8')
    with pytest.raises(ValueError, match='dòng 3'):
        vocabulary.read(file)


def test_foods_the_rules_know_are_food_in_the_list():
    assert {vocabulary.group(n) for n in load_config()['food']['detector_labels']} == {'đồ ăn'}


def test_dataset_names_map_to_the_list():
    assert name_map.plain('monitor_(computer_equipment) computer_monitor') == 'monitor computer monitor'
    assert name_map.ours('spoon') == 'spoon' and name_map.ours('no such thing') is None
    pairs, alike = name_map._file()                 # raises when a line names something that is not in the list
    assert len(pairs) > 300 and alike
    a, b = sorted(alike[0])[:2]
    assert name_map.alike(a, b) and name_map.alike(a, a) and not name_map.alike('spoon', 'chair')
