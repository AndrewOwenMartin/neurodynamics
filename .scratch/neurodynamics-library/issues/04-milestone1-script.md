Status: ready-for-agent

## What to build

Write a standalone script that reproduces the Campos & Froese 2017 experiment from Fig 4 and confirms it produces structurally valid time-series data.

Read the exact τ, θ, and weight values from Fig 4 of `paper/camposfroese_2017.pdf` — every arrow in the figure is a Connection. Approximate values from the handoff doc:
- y1: τ ≈ 65.485, θ ≈ −3.900
- y2: τ ≈ 56.069, θ ≈ 7.345
- y3: τ ≈ 90.707, θ ≈ −1.785

Sensor wiring (from the paper):
- Contact sensor feeds y1 and y3
- Self-position sensor feeds y3
- Target/constant-value sensor feeds y2
- Motor reads from y1
- The receiver agent's target sensor is fixed at −1 (a constant — the receiver has no direct knowledge of the target)

1D environment parameters:
- Environment length: 1 unit
- Max agent speed: 0.01 units/time-unit
- Contact threshold: 0.2 units
- Sender restricted to the left region of the environment
- Target positions drawn from [0.5, 1.0]
- Trial length: 300 time units, dt = 0.01

Run ~10 trials with randomised starting positions. After each `env.step()`, append to a history list:

```python
history.append({
    'positions': [a.position for a in env.agents],
    'states': [list(a.network.state) for a in env.agents],
    'outputs': [outputs_for_agent for outputs_for_agent in ...],
})
```

At the end of each trial, print a summary confirming the data is present and well-formed (e.g. correct number of timesteps, position values within [0, 1], state values finite).

The goal of this issue is **correct schema and valid data**, not behavioural validation — that is issue #05.

## Acceptance criteria

- [ ] Script reads exact parameter values from Fig 4 of the PDF (not just the approximations in the handoff doc)
- [ ] Both agents are constructed with a 3-neuron Network using the Fig 4 parameters
- [ ] Sender is constrained to the left region of the environment; receiver roams freely
- [ ] Receiver's target sensor is fixed at −1 (constant), not the real target distance
- [ ] Script runs 10 trials without error
- [ ] Each trial produces a history list with 30,000 entries (300 time units / dt=0.01)
- [ ] Each history entry contains `positions` (2 floats), `states` (2 × 3 floats), and at minimum enough to reconstruct what happened
- [ ] All position values remain within [0, 1] throughout every trial
- [ ] All state values are finite (no NaN or Inf)
- [ ] Script prints a per-trial summary confirming the above

## Blocked by

- `03-agent-environment.md`
