# Neurodynamics — Coding Session Handoff

## What this session is for

Implement the `neurodynamics` Python library from scratch. Design is fully resolved — no architectural decisions left to make. Start coding.

## Already documented — read these first

- **`/home/claude/projects/neurodynamics/CONTEXT.md`** — authoritative glossary: Network, Neuron, Connection, Agent, Environment, Sensor Utilities. The domain language to use everywhere.
- **`/home/claude/projects/neurodynamics/docs/adr/0001-sparse-connections-over-weight-matrix.md`** — why weights are `Connection` dataclasses, not a numpy matrix.
- **`/home/claude/projects/neurodynamics/paper/camposfroese_2017.pdf`** — the paper being reproduced. Fig 4 has the exact network topology and parameter values needed for milestone 1.
- **`/home/claude/projects/neurodynamics/paper/intro.md`** — background on the project's theoretical framing (Freeman neurodynamics + Campos/Froese minimal cognition).

---

## Package structure

```
neurodynamics/
    __init__.py       # re-exports Network, Neuron, Connection, Agent, Environment
    network.py        # Network, Neuron, Connection
    agent.py          # Agent
    environment.py    # Environment
    sensors.py        # contact(), distance(), self_position() — plain functions
```

No subpackages. Flat until complexity demands otherwise.

---

## Key decisions NOT yet in CONTEXT.md

### No numpy
Pure Python + dataclasses throughout. No numpy dependency. Networks are too small to need vectorisation. If performance ever becomes a bottleneck, the connection list can be compiled to a matrix internally without changing the public API (see ADR 0001).

### Agent constructor
```python
Agent(network, sense, act)
```
- `sense(agent, env) -> list[float]` — maps environment state into a Network input vector. Called by Environment before each network step. The `agent` arg is the calling agent (for its own position etc.); `env` gives access to all other agents and the target.
- `act(agent, outputs) -> None` — maps Network sigmoid outputs into a motor command. Mutates `agent` in place (e.g. updates `agent.position` or `agent.velocity`). Called by Environment after each network step.

Both are plain functions, not methods. The Agent owns no logic — it's a named bundle of (Network, sense, act, position).

### Environment step protocol
Strictly synchronous — no ordering artifacts:
1. Call `sense(agent, env)` for **all** agents → collect input vectors
2. Call `network.step(dt, inputs)` for **all** agents → collect output vectors
3. Call `act(agent, outputs)` for **all** agents → update positions

`env.step(dt)` does all three in order.

### Data capture — caller owns the loop
The library provides no trial runner, no history log. Users write:
```python
history = []
for _ in range(steps):
    env.step(dt)
    history.append({
        'positions': [a.position for a in env.agents],
        'states': [list(a.network.state) for a in env.agents],
    })
```
All state is readable as plain attributes after each `env.step()`.

### No reset method on Network
Construct a fresh `Network` per trial. Initial neuron state is caller-specified at construction (no zero default — initial state matters for CTRNN dynamics and a zero default would be misleading).

### Evolution is out of scope
The library does not include an evolutionary algorithm. Users write their own. The only thing the library needs to support is: construct a `Network` with given parameters, run it, read results. Weights in `Connection` objects are plain floats — mutate them however you like outside the library.

---

## Milestone 1: reproduce Campos & Froese 2017

Goal: load the exact 3-node CTRNN from Fig 4 of the paper, construct two agents in a 1D environment, run trials with randomised starting positions, and manually inspect the time-series data to confirm the sender/receiver behaviour emerges.

**Read Fig 4 from the PDF for exact values.** The approximate values visible in the figure (use the PDF for precision):
- y1: τ ≈ 65.485, θ ≈ −3.900
- y2: τ ≈ 56.069, θ ≈ 7.345
- y3: τ ≈ 90.707, θ ≈ −1.785
- Connections include self-connections on all three neurons and several cross-connections; weights range roughly 1–15. Read every arrow in Fig 4.
- Sensors: Contact sensor feeds y1 and y3; Self-position sensor feeds y3; Target/Constant-value sensor feeds y2.
- Motor reads from y1.
- The receiver agent's target sensor is fixed at −1 (a constant, not the real target distance).

**1D environment details (from the paper):**
- Environment length: 1 unit
- Max agent speed: 0.01 units per time unit
- Contact threshold: 0.2 units (agents are "in contact" when within this distance)
- Sender is restricted to a subsection of the environment (left region); receiver can roam freely
- Target positions drawn from [0.5, 1.0]
- Trial length: 300 time units; dt = 0.01 (not specified in paper — use a small fixed value)

**Validation:** You won't be able to formally verify this is correct without re-running the evolutionary search. Instead: run ~10 trials with randomised starting positions and plot agent positions + neuron activations over time. Look for the characteristic "dance" (prolonged contact) followed by the receiver shooting off toward the target.

---

## Existing libraries (for reference only — do not depend on)

- [`madvn/CTRNN`](https://github.com/madvn/CTRNN) on PyPI — implements the same Beer 1995 equation with `euler_step()`. Useful as a cross-check that your equation and integration are correct. Dense matrix, no Agent/Environment — do not use as a dependency.
- [`neat-python` CTRNN module](https://neat-python.readthedocs.io/en/latest/ctrnn.html) — reference for ETD1 integration (alternative to Euler, not needed here).

---

## Suggested skills

- `/tdd` — the Network dynamics are pure functions and highly testable. Write tests for `step()` against known values before implementing the full stack.
- `/prototype` — if any design question comes up during coding (e.g. how the sense/act protocol feels in practice), prototype it before committing.
- `/code-review` — once a working milestone-1 script exists, run a review pass before declaring it done.
