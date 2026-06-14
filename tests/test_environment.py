import pytest
from neurodynamics import Network, Neuron, Connection, Agent, Environment


def make_network(state=0.0):
    return Network([Neuron(tau=1.0, bias=0.0, gain=1.0, state=state)], [])


def test_import():
    assert Agent and Environment


def test_agent_construction():
    net = make_network()
    a = Agent(network=net, sense=lambda a, e: [0.0], act=lambda a, o: None, position=0.5)
    assert a.position == 0.5
    assert a.network is net


def test_agent_default_position():
    net = make_network()
    a = Agent(network=net, sense=lambda a, e: [0.0], act=lambda a, o: None)
    assert a.position == 0.0


def test_env_attributes_readable():
    a = Agent(make_network(), lambda a, e: [0.0], lambda a, o: None, position=0.1)
    env = Environment([a], target=0.7)
    assert env.target == 0.7
    assert env.agents[0] is a
    env.step(0.1)
    assert env.target == 0.7
    assert env.agents[0] is a


def test_sense_before_network_step():
    # sense functions must all be called before any network step
    order = []

    def sense(agent, env):
        order.append(('sense', id(agent)))
        return [0.0]

    def act(agent, outputs):
        order.append(('act', id(agent)))

    agents = [
        Agent(make_network(), sense, act),
        Agent(make_network(), sense, act),
    ]
    env = Environment(agents, target=0.0)
    env.step(0.1)

    sense_indices = [i for i, (kind, _) in enumerate(order) if kind == 'sense']
    act_indices = [i for i, (kind, _) in enumerate(order) if kind == 'act']
    assert max(sense_indices) < min(act_indices)


def test_all_sense_before_any_act():
    # both sense calls complete before either act call
    order = []

    agents = [
        Agent(make_network(), lambda a, e: order.append('sense0') or [0.0], lambda a, o: order.append('act0')),
        Agent(make_network(), lambda a, e: order.append('sense1') or [0.0], lambda a, o: order.append('act1')),
    ]
    env = Environment(agents, target=0.0)
    env.step(0.1)

    assert order == ['sense0', 'sense1', 'act0', 'act1']


def test_act_receives_current_step_outputs():
    # act gets the output from this step's network update — a list of floats
    received = []

    a = Agent(make_network(state=0.0), lambda a, e: [1.0], lambda a, o: received.append(list(o)))
    env = Environment([a], target=0.0)
    env.step(0.1)

    assert len(received) == 1
    assert isinstance(received[0], list)
    assert len(received[0]) == 1


def test_two_agent_loop():
    positions = []

    def sense(agent, env):
        return [0.0]

    def act(agent, outputs):
        agent.position = min(1.0, agent.position + outputs[0] * 0.01)

    agents = [
        Agent(make_network(state=0.5), sense, act, position=0.2),
        Agent(make_network(state=0.5), sense, act, position=0.8),
    ]
    env = Environment(agents, target=0.6)

    for _ in range(10):
        env.step(0.1)
        positions.append([a.position for a in env.agents])

    assert len(positions) == 10
    assert all(len(p) == 2 for p in positions)


def test_act_output_is_from_this_step():
    # verify act receives the fresh output, not a stale one
    outputs_seen = []

    net = make_network(state=0.0)

    def sense(agent, env):
        return [2.0]  # strong input drives state up

    def act(agent, out):
        outputs_seen.append(out[0])

    a = Agent(net, sense, act)
    env = Environment([a], target=0.0)

    env.step(0.1)
    env.step(0.1)

    # second step output should differ from first as state has accumulated
    assert outputs_seen[0] != outputs_seen[1]
