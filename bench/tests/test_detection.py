"""Detection fallback and public CLI/API contracts, independent of weights."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from czur_doc.runner import detect_quad


def detector(boxes, points=None):
    result = SimpleNamespace(boxes=boxes, keypoints=points)
    return SimpleNamespace(predict=lambda **kwargs: [result])


@pytest.mark.parametrize('shape', [(65, 97), (97, 65), (1, 1)])
@pytest.mark.parametrize('boxes', [None, torch.empty((0, 6))])
def test_empty_boxes_return_original_corners(shape, boxes):
    h, w = shape
    score, quad = detect_quad(detector(boxes), np.zeros((h, w, 3), np.uint8), 'cpu')
    assert score is None
    assert quad.dtype == np.float32
    np.testing.assert_array_equal(quad, [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def test_valid_detection_keeps_highest_score_and_existing_filtering():
    class Boxes:
        conf = torch.tensor([.8, .95, .99, .4])
        def __len__(self):
            return len(self.conf)
    quad = np.array([[10, 10], [80, 10], [80, 50], [10, 50]], np.float32)
    points = np.stack([quad, quad+1, quad*.01, quad])
    score, found = detect_quad(detector(Boxes(), SimpleNamespace(data=torch.from_numpy(points))),
                               np.zeros((65, 97, 3), np.uint8), 'cpu')
    assert score == pytest.approx(.95)
    np.testing.assert_array_equal(found, quad+1)


def test_boxes_without_keypoints_remain_subject_to_policy():
    assert detect_quad(detector(torch.ones((1, 6))), np.zeros((65, 97, 3)), 'cpu') is None


def test_explicit_error_still_rejects_boxes_with_unreliable_corners(tmp_path):
    import cv2
    from czur_doc.runner import Models
    model = Models.__new__(Models)
    model.device = torch.device('cpu')
    model.detector = detector(torch.ones((1, 6)))
    path = tmp_path/'input.png'
    cv2.imwrite(str(path), np.zeros((65, 97, 3), np.uint8))
    with pytest.raises(ValueError, match='No reliable document corners'):
        model.process(path, tmp_path, SimpleNamespace(on_no_document='error'))
