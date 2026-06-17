from dataclasses import dataclass
from typing import Callable
from neurodynamics.network import Network


@dataclass
class Agent:
    network: Network
    sense: Callable
    act: Callable
    position: float = 0.0
    domain: tuple[float, float] | None = (0.0, 0.33)
