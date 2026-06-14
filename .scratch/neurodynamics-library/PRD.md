Status: ready-for-agent

# PRD: Neurodynamics Library — Core Implementation + Milestone 1

## Problem Statement

There is no clean Python library for running Continuous-Time Recurrent Neural Networks (CTRNNs) in an embodied agent-environment setting. Existing implementations (e.g. `madvn/CTRNN`) are dense-matrix, headless, and have no concept of an Agent or Environment. Researchers wanting to reproduce or extend Campos & Froese 2017 — or explore Freeman neurodynamics in an interactive setting — must either build from scratch or import a library whose abstractions don't match the domain.

## Solution

Build the `neurodynamics` Python library from scratch: a minimal, pure-Python package whose abstractions map one-to-one onto the domain glossary (Network, Neuron, Connection, Agent, Environment, Sensor Utilities). Once the library exists, use it to reproduce the 3-node CTRNN from Fig 4 of Campos & Froese 2017 — two agents in a 1D environment, one sender and one receiver, demonstrating emergent referential communication.

## User Stories

1. As a researcher, I want to construct a Network from a list of Neurons and Connections so that I can represent a sparse CTRNN topology without allocating entries for absent connections.
2. As a researcher, I want to call `network.step(dt, inputs)` so that the Network advances one Euler timestep and returns the current sigmoid outputs.
3. As a researcher, I want to read `network.state` after each step so that I can inspect the raw internal state of each Neuron for phase-space analysis.
4. As a researcher, I want each Neuron to hold its own τ, θ, G, and mutable state so that I can vary time constants and biases per-neuron without a global parameter array.
5. As a researcher, I want each Connection to be a named dataclass (src, dst, weight) so that I can read Fig 4 of a paper and transcribe each arrow directly into one line of code.
6. As a researcher, I want to construct a fresh Network per trial (with caller-specified initial states) so that the library never silently reuses state across trials and I am never surprised by zero-default initialisations.
7. As a researcher, I want to define a `sense(agent, env) -> list[float]` function so that I can map environment state into a Network input vector using whatever sensory modalities I choose.
8. As a researcher, I want to define an `act(agent, outputs) -> None` function so that I can map Network sigmoid outputs into motor commands, mutating the Agent's position in place.
9. As a researcher, I want `Agent(network, sense, act)` to be a named bundle of network + callbacks + position so that the Agent owns no logic and I can swap sense/act functions freely without subclassing.
10. As a researcher, I want `env.step(dt)` to execute the strictly synchronous sense-all → network-step-all → act-all protocol so that no agent's action contaminates another agent's sensory input within the same timestep.
11. As a researcher, I want `env.agents` and `env.target` to be readable plain attributes after each `env.step()` so that I can collect history in my own loop without the library imposing a recording format.
12. As a researcher, I want a `contact(agent1, agent2, threshold) -> float` sensor utility so that I can compute the binary contact signal between two agents as a plain function call.
13. As a researcher, I want a `distance(pos1, pos2) -> float` sensor utility so that I can compute the scalar distance between two positions without writing inline arithmetic in my sense function.
14. As a researcher, I want a `self_position(agent) -> float` sensor utility so that I can include an agent's own position as a sensory input in a readable way.
15. As a researcher, I want the library to have no numpy dependency so that installation is lightweight and the topology remains legible as Connection objects rather than matrix cells.
16. As a researcher, I want to reproduce the Campos & Froese 2017 sender/receiver experiment so that I can validate the library produces recognisable neurodynamics (the "dance then shoot" behaviour).
17. As a researcher, I want to run ~10 trials with randomised starting positions in the 1D environment so that I can manually inspect agent positions and neuron activations over time.
18. As a researcher, I want the sender agent restricted to the left half of the environment and the receiver free to roam so that the spatial constraint from the paper is correctly reproduced.
19. As a researcher, I want the receiver's target sensor fixed at −1 (a constant) so that the receiver has no direct knowledge of the target location and must infer it through interaction.
20. As a researcher, I want time-series data captured in a plain Python list of dicts so that I can post-process or plot it with any library I choose without the neurodynamics library imposing a data format.

## Implementation Decisions

- **Package layout**: flat — `neurodynamics/__init__.py`, `network.py`, `agent.py`, `environment.py`, `sensors.py`. No subpackages until complexity demands otherwise.
- **No numpy**: pure Python + dataclasses throughout. Networks in scope are too small to benefit from vectorisation. If performance becomes a bottleneck, connections can be compiled to a matrix internally without changing the public API (see ADR 0001).
- **CTRNN equation**: `τᵢ·ds_i/dt = −s_i + Σⱼ ωⱼᵢ·σ(sⱼ + θⱼ) + Gᵢ·Iᵢ` where `σ(x) = 1 / (1 + e^(−x))`. Euler integration: `s_i += dt * ds_i/dt`.
- **`Network.step()` return value**: returns sigmoid outputs `σ(s + θ)` based on state *after* the Euler update. Raw state is separately readable via `network.state`.
- **Connection direction**: `ωⱼᵢ` means weight from j to i, so `Connection(src=j, dst=i, weight=w)`.
- **No reset on Network**: construct a fresh Network per trial. Initial neuron state is caller-specified; no zero default.
- **Agent constructor**: `Agent(network, sense, act)`. Both callbacks are plain functions, not methods.
- **`sense` signature**: `sense(agent, env) -> list[float]` — indexed by neuron. The sense function is responsible for combining multiple sensory signals into a single float per neuron.
- **`act` signature**: `act(agent, outputs) -> None` — mutates `agent.position` (or other agent state) in place.
- **`Environment.step()` protocol**: strictly synchronous — collect all sense outputs first, then step all Networks, then apply all act calls. No interleaving.
- **Evolution out of scope**: the library supports constructing a Network with given parameters and running it. Users write their own evolutionary algorithm outside the library.
- **Milestone 1 script**: a standalone script (not part of the library) that loads the Fig 4 network, constructs two agents, runs trials, and prints or plots time-series data for manual inspection.
- **Milestone 1 parameters**: exact values from Fig 4 of Campos & Froese 2017 (read from the PDF). Environment: length 1 unit, max agent speed 0.01, contact threshold 0.2, sender restricted to left region, target positions drawn from [0.5, 1.0], trial length 300 time units, dt = 0.01.

## Testing Decisions

A good test verifies external behaviour — what goes in, what comes out, what state is observable — not how the implementation achieves it.

**`Network.step()`** is the highest-value seam and should be tested exhaustively:
- State-at-rest: zero input, zero connections, zero initial state → state stays zero.
- Decay: positive initial state, no input, no connections → state decays by the expected Euler increment.
- External input: verify `G * I` drives state at the correct rate for a given τ.
- Self-connection: verify weighted recurrent input accumulates correctly.
- Two-neuron connection: verify output of neuron 0 drives state of neuron 1 via the connection weight.
- Bias (θ): verify it shifts the sigmoid output without affecting the state update rate directly.
- τ scaling: verify a larger time constant slows dynamics proportionally.
- Multiple steps: verify state accumulates correctly across sequential calls.

**`Environment.step()`** tests the synchronous protocol:
- Use trivial `sense`/`act` lambdas to verify that act receives outputs from *this* step, not the previous one.
- Verify that all sense functions are called before any act function (ordering matters for fairness).

**Sensor utilities** — pure functions, trivially tested with scalar inputs:
- `contact`: returns expected value at, above, and below the threshold.
- `distance`: returns correct scalar between two positions.
- `self_position`: returns agent's current position.

No automated test for milestone 1 correctness — the "dance then shoot" behaviour requires human inspection of time-series plots.

## Out of Scope

- **Evolutionary algorithm**: the library does not include an EA. Users write their own.
- **Visualisation / GUI**: no plotting or animation in the library. The milestone 1 script may use matplotlib for manual inspection, but this is not part of the library.
- **History recording**: no trial runner or log format in the library. Users own the loop.
- **numpy / vectorisation**: out of scope unless performance becomes a bottleneck.
- **Multi-context or 2D environments**: the current scope is a 1D environment as in Campos & Froese 2017.
- **Reset method on Network**: not provided; construct a fresh Network per trial.

## Further Notes

- Cross-reference implementation against `madvn/CTRNN` (PyPI) to sanity-check the Euler step equation — it implements the same Beer 1995 equation. Do not use it as a dependency.
- The receiver agent's target sensor is fixed at −1 (a constant, not the real target distance). This is a key detail from the paper — the receiver has no direct target knowledge.
- Fig 4 of `paper/camposfroese_2017.pdf` contains the exact τ, θ, and weight values needed for milestone 1. Read every arrow in the figure before transcribing connections.
