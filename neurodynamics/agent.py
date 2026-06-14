from dataclasses import dataclass, field
from typing import Callable
from neurodynamics.network import Network


@dataclass
class Agent:
    network: Network
    sense: Callable
    act: Callable
    position: float = 0.0
