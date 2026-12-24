"""Unit tests for V3Det missing-name collection and merging into train_names format."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v3 = _load_script('collect_v3det_names')
train_names = _load_script('train_names')


def test_select_v3det_boxes_filters_people_and_matches_missing_names():
    annotations = {
        'categories': [
            {'id': 1, 'name': 'pill'},
            {'id': 2, 'name': 'person'},
            {'id': 3, 'name': 'screw'},
            {'id': 4, 'name': 'apple'},
        ],
        'images': [
            {'id': 10, 'width': 400, 'height': 400, 'coco_url': 'http://example/10.jpg'},
            {'id': 11, 'width': 400, 'height': 400, 'coco_url': 'http://example/11.jpg'},
            {'id': 12, 'width': 400, 'height': 400, 'coco_url': 'http://example/12.jpg'},
        ],
        'annotations': [
            {'image_id': 10, 'category_id': 1, 'bbox': [50, 50, 80, 80], 'iscrowd': 0},
            {'image_id': 11, 'category_id': 1, 'bbox': [50, 50, 80, 80], 'iscrowd': 0},
            {'image_id': 11, 'category_id': 2, 'bbox': [0, 0, 200, 200], 'iscrowd': 0},  # person -> exclude image 11
            {'image_id': 12, 'category_id': 3, 'bbox': [60, 60, 100, 90], 'iscrowd': 0},
            {'image_id': 12, 'category_id': 4, 'bbox': [10, 10, 50, 50], 'iscrowd': 0},  # not in wanted
        ],
    }
    df = v3.select_v3det_boxes(annotations, wanted={'pill', 'screw'})
    assert set(df['image']) == {'v3det_10', 'v3det_12'}
    assert set(df['c']) == {'pill', 'screw'}


def test_pack_and_merge_compatible_with_train_names_crops(tmp_path):
    dummy_img = np.full((300, 300, 3), 120, dtype=np.uint8)
    cv2.rectangle(dummy_img, (80, 80), (180, 180), (20, 200, 50), -1)

    base_df = pd.DataFrame([dict(image='oi_1', url='u1', name='knife', c='knife', x0=.2, y0=.2, x1=.6, y1=.6)])
    extra_df = pd.DataFrame([dict(image='v3det_10', url='u2', name='pill', c='pill', x0=.25, y0=.25, x1=.65, y1=.65)])

    base_dir, extra_dir, merged_dir = tmp_path / 'base', tmp_path / 'extra', tmp_path / 'merged'
    loader = lambda image_id, url: dummy_img
    v3.pack_crops(base_df, base_dir, tmp_path / 'cache', workers=1, image_loader=loader)
    v3.pack_crops(extra_df, extra_dir, tmp_path / 'cache', workers=1, image_loader=loader)
    merged = v3.merge_name_stores(base_dir, extra_dir, merged_dir)
    assert len(merged) == 2 and set(merged['c']) == {'knife', 'pill'}

    crops = train_names.Crops(merged_dir, merged)
    for idx in range(len(merged)):
        tensor = crops.view(idx)
        assert tuple(tensor.shape) == (3, 224, 224)
