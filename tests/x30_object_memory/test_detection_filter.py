from types import SimpleNamespace as N

import numpy as np

from x30_object_memory.detection_filter import filter_instances

SHAPE = (480, 640)


def inst(label, score, box):
    mask = np.zeros(SHAPE, bool)
    y1, x1, y2, x2 = box
    mask[y1:y2, x1:x2] = True
    return N(label=label, score=score, mask=mask)


def labels(instances):
    return [i.label for i in filter_instances(instances, SHAPE)]


def test_keeps_a_normal_object():
    assert labels([inst('chair', .6, (100, 100, 220, 200))]) == ['chair']


def test_drops_room_structure_and_scene_words():
    assert labels([inst('kitchen floor', .9, (300, 0, 480, 400)), inst('reveal', .7, (10, 10, 60, 90)),
                   inst('sauna', .8, (100, 300, 200, 420)), inst('chair', .5, (100, 100, 220, 200))]) == ['chair']


def test_drops_specks_and_wall_sized_masks():
    assert labels([inst('cup', .9, (10, 10, 20, 20)), inst('painting', .9, (0, 0, 480, 640))]) == []


def test_same_mask_under_two_labels_keeps_the_higher_score():
    assert labels([inst('couch', .5, (100, 100, 300, 300)), inst('sofa', .7, (100, 100, 300, 300))]) == ['sofa']


def test_different_objects_side_by_side_both_stay():
    assert sorted(labels([inst('chair', .5, (100, 50, 220, 150)), inst('table', .5, (100, 300, 220, 420))])) == ['chair', 'table']
