import pickle

from src.data.dataset import emnist_transform, label_to_character


def test_label_to_character_boundaries():
    assert label_to_character(0) == "0"
    assert label_to_character(9) == "9"
    assert label_to_character(10) == "A"
    assert label_to_character(35) == "Z"
    assert label_to_character(36) == "a"
    assert label_to_character(61) == "z"


def test_emnist_transform_is_picklable():
    pickle.dumps(emnist_transform())
