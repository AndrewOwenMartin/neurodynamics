import pytest
from neurodynamics import contact, distance, self_position
from neurodynamics.environment import Environment


class _Agent:
    def __init__(self, position):
        self.position = position


@pytest.fixture
def env():
    return Environment([], target=0.0)


def test_import():
    assert contact and distance and self_position


def test_contact_within_threshold(env):
    a, b = _Agent(0.0), _Agent(0.1)
    assert contact(a, b, 0.2, env) == 1.0


def test_contact_outside_threshold(env):
    a, b = _Agent(0.0), _Agent(0.5)
    assert contact(a, b, 0.2, env) == 0.0


def test_contact_at_threshold_inclusive(env):
    a, b = _Agent(0.0), _Agent(0.2)
    assert contact(a, b, 0.2, env) == 1.0


def test_contact_returns_float(env):
    a, b = _Agent(0.0), _Agent(0.1)
    result = contact(a, b, 0.5, env)
    assert isinstance(result, float)


def test_contact_wraps(env):
    # 0.05 and 0.95 are 0.1 apart via the wrap — within a 0.2 threshold
    a, b = _Agent(0.05), _Agent(0.95)
    assert contact(a, b, 0.2, env) == 1.0


def test_distance_simple(env):
    assert distance(0.1, 0.4, env) == pytest.approx(0.3)


def test_distance_wraps(env):
    # shortest path from 0.9 to 0.1 is 0.2 via the wrap, not 0.8 the long way
    assert distance(0.9, 0.1, env) == pytest.approx(0.2)


def test_distance_symmetric(env):
    assert distance(0.1, 0.9, env) == pytest.approx(distance(0.9, 0.1, env))


def test_distance_zero(env):
    assert distance(0.5, 0.5, env) == pytest.approx(0.0)


def test_self_position():
    a = _Agent(0.75)
    assert self_position(a) == 0.75
