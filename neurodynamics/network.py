from dataclasses import dataclass, field
import random
import math


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class Neuron:
    tau: float
    bias: float
    gain: float
    state: float = field(default_factory=lambda: random.uniform(0, 1))


@dataclass
class Connection:
    src: int
    dst: int
    weight: float


class Network:
    def __init__(self, neurons: list[Neuron], connections: list[Connection]) -> None:
        self._neurons = neurons
        self._connections = connections

    @property
    def state(self) -> list[float]:
        return [n.state for n in self._neurons]

    def step(self, dt: float, inputs: list[float]) -> list[float]:
        activations = [_sigmoid(n.state + n.bias) for n in self._neurons]

        recurrent = [0.0] * len(self._neurons)
        for c in self._connections:
            recurrent[c.dst] += c.weight * activations[c.src]

        for i, n in enumerate(self._neurons):
            ds = (-n.state + recurrent[i] + n.gain * inputs[i]) / n.tau
            n.state += dt * ds

        return [_sigmoid(n.state + n.bias) for n in self._neurons]
