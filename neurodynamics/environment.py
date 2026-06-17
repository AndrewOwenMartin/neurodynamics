from neurodynamics.agent import Agent


class Environment:
    def __init__(self, agents: list[Agent], target: float, length: float = 1.0) -> None:
        self.agents = agents
        self.target = target
        self.length = length

    def distance(self, pos1: float, pos2: float) -> float:
        """Signed shortest distance from pos1 to pos2 on the looping environment.

        Positive means pos2 is to the right of pos1; negative means left.
        Callers can take abs() when only magnitude is needed.
        """
        d = (pos2 - pos1) % self.length
        if d > self.length / 2:
            d -= self.length
        return d

    def step(self, dt: float) -> None:
        inputs = [agent.sense(agent, self) for agent in self.agents]
        outputs = [agent.network.step(dt, inp) for agent, inp in zip(self.agents, inputs)]
        for agent, out in zip(self.agents, outputs):
            agent.act(agent, out)
