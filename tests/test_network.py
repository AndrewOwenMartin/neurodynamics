import math
import pytest
from neurodynamics import Network, Neuron, Connection


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def make_neuron(tau=1.0, bias=0.0, gain=1.0, state=0.0):
    return Neuron(tau=tau, bias=bias, gain=gain, state=state)


def test_import():
    assert Network and Neuron and Connection


def test_step_returns_list_of_sigmoid_outputs():
    net = Network([make_neuron(), make_neuron()], [])
    outputs = net.step(0.1, [0.0, 0.0])
    assert len(outputs) == 2
    assert all(isinstance(v, float) for v in outputs)


def test_state_property():
    net = Network([make_neuron(state=1.5), make_neuron(state=-0.5)], [])
    assert net.state == [1.5, -0.5]


def test_state_at_rest_zero():
    # zero initial state, no connections, no input — state stays zero
    net = Network([make_neuron(bias=0.0, state=0.0)], [])
    net.step(0.1, [0.0])
    # ds = (-0 + 0 + 1*0) / 1 = 0; state stays 0
    assert net.state[0] == pytest.approx(0.0)


def test_decay():
    # positive initial state, no connections, no input → state decreases
    tau, s0, dt = 1.0, 2.0, 0.1
    net = Network([make_neuron(tau=tau, bias=0.0, gain=1.0, state=s0)], [])
    net.step(dt, [0.0])
    expected = s0 + dt * (-s0 + 0.0 + 0.0) / tau
    assert net.state[0] == pytest.approx(expected)


def test_external_input():
    # G*I drives state at the correct rate
    tau, G, I, dt = 2.0, 3.0, 0.5, 0.1
    net = Network([make_neuron(tau=tau, bias=0.0, gain=G, state=0.0)], [])
    net.step(dt, [I])
    expected = 0.0 + dt * (0.0 + G * I) / tau
    assert net.state[0] == pytest.approx(expected)


def test_self_connection():
    # self-connection: recurrent input from neuron to itself
    s0, w, dt = 1.0, 2.0, 0.1
    net = Network(
        [make_neuron(tau=1.0, bias=0.0, gain=1.0, state=s0)],
        [Connection(src=0, dst=0, weight=w)],
    )
    recurrent = w * sigmoid(s0 + 0.0)
    ds = (-s0 + recurrent + 0.0) / 1.0
    expected = s0 + dt * ds
    net.step(dt, [0.0])
    assert net.state[0] == pytest.approx(expected)


def test_two_neuron_connection():
    # output of neuron 0 drives state of neuron 1
    s0, w, dt = 1.5, 0.8, 0.1
    n0 = make_neuron(state=s0)
    n1 = make_neuron(state=0.0)
    net = Network([n0, n1], [Connection(src=0, dst=1, weight=w)])
    net.step(dt, [0.0, 0.0])
    # n1: ds = (-0 + w*sigmoid(s0+0) + 0) / 1
    expected_s1 = 0.0 + dt * (w * sigmoid(s0) / 1.0)
    assert net.state[1] == pytest.approx(expected_s1)


def test_tau_scaling():
    # larger tau slows dynamics proportionally
    s0, dt = 1.0, 0.1
    net_fast = Network([make_neuron(tau=1.0, state=s0)], [])
    net_slow = Network([make_neuron(tau=2.0, state=s0)], [])
    net_fast.step(dt, [0.0])
    net_slow.step(dt, [0.0])
    # delta_fast should be 2x delta_slow
    delta_fast = net_fast.state[0] - s0
    delta_slow = net_slow.state[0] - s0
    assert delta_fast == pytest.approx(2 * delta_slow)


def test_multiple_sequential_steps():
    # state accumulates correctly over multiple steps
    tau, G, I, dt = 1.0, 1.0, 1.0, 0.1
    net = Network([make_neuron(tau=tau, gain=G, state=0.0)], [])
    s = 0.0
    for _ in range(5):
        net.step(dt, [I])
        ds = (-s + G * I) / tau
        s += dt * ds
    assert net.state[0] == pytest.approx(s)


def test_step_output_uses_post_update_state():
    # step() returns sigmoid of state AFTER the update
    net = Network([make_neuron(tau=1.0, bias=0.5, gain=1.0, state=0.0)], [])
    outputs = net.step(0.1, [1.0])
    assert outputs[0] == pytest.approx(sigmoid(net.state[0] + 0.5))
