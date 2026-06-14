Status: done

## What to build

Implement the `Network`, `Neuron`, and `Connection` types that form the core of the library, and set up the package so it can be imported.

`Neuron` and `Connection` are dataclasses. `Network` wraps a list of Neurons and a list of Connections and exposes two things: a `step(dt, inputs)` method that advances the CTRNN one Euler timestep and returns the current sigmoid outputs, and a `state` property that returns the raw internal state of each neuron as a list.

The CTRNN equation is: `τᵢ·ds_i/dt = −s_i + Σⱼ ωⱼᵢ·σ(sⱼ + θⱼ) + Gᵢ·Iᵢ` where `σ(x) = 1 / (1 + e^(−x))`. `Connection(src=j, dst=i, weight=w)` means weight from j to i. Euler integration: `s_i += dt * ds_i/dt`. `step()` returns sigmoid outputs based on state *after* the update.

Also create `neurodynamics/__init__.py` re-exporting `Network`, `Neuron`, `Connection` (and later `Agent`, `Environment`, sensor utilities) so callers use a single import.

No numpy. No reset method on Network — callers construct a fresh Network per trial with caller-specified initial states.

## Acceptance criteria

- [x] `from neurodynamics import Network, Neuron, Connection` works
- [x] `Network.step(dt, inputs)` returns a list of sigmoid outputs (length = number of neurons)
- [x] `network.state` returns the current raw internal state as a list of floats
- [x] State at rest: zero initial state, no connections, no input → state stays zero after a step
- [x] Decay: positive initial state, no connections, no input → state decreases by the correct Euler increment
- [x] External input: `G * I` drives state at the correct rate for a given τ
- [x] Self-connection: weighted recurrent input accumulates correctly
- [x] Two-neuron connection: output of neuron 0 drives state of neuron 1 via connection weight
- [x] τ scaling: larger time constant slows dynamics proportionally
- [x] Multiple sequential steps accumulate state correctly
- [x] All tests pass

## Blocked by

None — can start immediately.
