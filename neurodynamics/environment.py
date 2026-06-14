from neurodynamics.agent import Agent


class Environment:
    def __init__(self, agents: list[Agent], target: float) -> None:
        self.agents = agents
        self.target = target

    def step(self, dt: float) -> None:
        inputs = [agent.sense(agent, self) for agent in self.agents]
        outputs = [agent.network.step(dt, inp) for agent, inp in zip(self.agents, inputs)]
        for agent, out in zip(self.agents, outputs):
            agent.act(agent, out)
