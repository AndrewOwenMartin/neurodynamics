from dataclasses import dataclass
from typing import Callable
from neurodynamics.network import Network


@dataclass
class Agent:
    network: Network
    sense: Callable
    act: Callable
    position: float
    domain: tuple[float, float] | None