# Neurodynamics — Domain Glossary

## Network
A Continuous-Time Recurrent Neural Network (CTRNN). The core computational unit. Has no position, no sensors, no awareness of any environment. Owns a list of Neurons and a list of Connections. Constructed with all parameters including initial neuron states — no reset method; construct a fresh Network per trial. Exposes a `step(dt, inputs)` interface that advances the dynamics one timestep using Euler integration. Inputs and outputs are lists indexed by neuron.

Governed by: τᵢ·ds_i/dt = -s_i + Σⱼ ωⱼᵢ·σ(sⱼ + θⱼ) + Gᵢ·Iᵢ

where σ(x) = 1 / (1 + e^(−x)).

`step(dt, inputs)` returns the sigmoid outputs σ(s + θ) — the activations visible to the outside world (motor, analysis). Raw internal state s is readable via `network.state` for dynamical/phase-space analysis.

No reset method. Callers construct a fresh Network per trial with explicitly specified initial states. Initial state is a meaningful parameter for CTRNN dynamics — a zero default would be misleading.

## Neuron
A dataclass holding the parameters and current state of a single neuron: time constant τ, bias θ, gain G, and internal state s. State is mutable (updated each step). Structural parameters (τ, θ, G) are fixed for the lifetime of the Network.

## Connection
A dataclass representing a single weighted directed link between two neurons: `src` (index), `dst` (index), `weight`. Networks are sparse — only existing connections are represented. Self-connections are allowed. Weight is the only evolved parameter.

## Agent
Wraps a Network and holds the minimal state needed to place it in an Environment: primarily position (a scalar on a 1D line). Acts as the translation layer between the Environment and the Network: maps environment state into a Network input vector, and maps Network output back into motor commands. The Network is unaware of the world; the Agent is the boundary. Owns very little state beyond position.

Constructor: `Agent(network, sense, act, position=0.0, domain=(0.0, 0.33))`.
- `sense(agent, env) -> list[float]` — maps environment state into a Network input vector. The `agent` arg is the calling agent; `env` gives access to all agents and the target.
- `act(agent, outputs) -> None` — maps Network sigmoid outputs into a motor command. Mutates `agent` in place (e.g. updates `agent.position`). Both are plain functions, not methods.
- `domain: tuple[float, float] | None` — if set, the agent's position is clamped within `(lo, hi)`; if `None`, position wraps freely around the environment (caller's act function must implement both behaviours).

## Environment
Holds a collection of Agents and a target position. Responsible for stepping the whole system forward in a synchronous manner: all sense functions are called first (against current state), then all Networks are stepped, then all act functions are applied. Exposes raw state only — agent positions, target position — no pre-computed signals. Derived signals (contact, distance) live in a separate sensor utilities module, not on Environment.

## Sensor Utilities
A module of plain functions for mapping Environment state into sensory inputs for sense functions. Starting set: contact (binary: are two agents within threshold distance?), self-position (scalar), distance (scalar between two positions). These are composable building blocks; they do not live on Network, Agent, or Environment.
