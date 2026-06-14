import pytest
from neurodynamics import contact, distance, self_position


class _Agent:
    def __init__(self, position):
        self.position = position


def test_import():
    assert contact and distance and self_position


def test_contact_within_threshold():
    a, b = _Agent(0.0), _Agent(0.1)
    assert contact(a, b, 0.2) == 1.0


def test_contact_outside_threshold():
    a, b = _Agent(0.0), _Agent(0.5)
    assert contact(a, b, 0.2) == 0.0


def test_contact_at_threshold_inclusive():
    a, b = _Agent(0.0), _Agent(0.2)
    assert contact(a, b, 0.2) == 1.0


def test_contact_returns_float():
    a, b = _Agent(0.0), _Agent(0.1)
    result = contact(a, b, 0.5)
    assert isinstance(result, float)


def test_distance_correct():
    assert distance(1.0, 3.5) == pytest.approx(2.5)


def test_distance_symmetric():
    assert distance(1.0, 4.0) == distance(4.0, 1.0)


def test_distance_zero():
    assert distance(2.0, 2.0) == pytest.approx(0.0)


def test_self_position():
    a = _Agent(0.75)
    assert self_position(a) == 0.75
