Status: ready-for-agent

## What to build

Implement `Agent` and `Environment` — the layer that places Networks in a world and runs them forward in time.

`Agent(network, sense, act)` is a named bundle: it holds a Network, a `sense(agent, env) -> list[float]` callback, an `act(agent, outputs) -> None` callback, and a `position` scalar. The Agent owns no logic — it's purely a container. `position` should be settable at construction (e.g. `Agent(network, sense, act, position=0.5)`).

`Environment(agents, target)` holds a list of Agents and a target position. `env.step(dt)` advances the whole system one timestep using a strictly synchronous protocol:
1. Call `sense(agent, env)` for **all** agents and collect input vectors.
2. Call `network.step(dt, inputs)` for **all** agents using the collected vectors and collect output vectors.
3. Call `act(agent, outputs)` for **all** agents.

No interleaving — all sense calls complete before any network step, all network steps complete before any act call. This ensures no agent's action contaminates another agent's sensory input within the same timestep.

`env.agents` and `env.target` are plain readable attributes after each `env.step()`. The library records nothing — callers own the history loop.

Also update `neurodynamics/__init__.py` to re-export `Agent` and `Environment`.

## Acceptance criteria

- [ ] `from neurodynamics import Agent, Environment` works
- [ ] `Agent` accepts `network`, `sense`, `act`, and `position` at construction
- [ ] `Environment.step(dt)` runs the full sense-all → network-step-all → act-all protocol
- [ ] All sense functions are called before any network step (verified via ordering test with side-effect tracking)
- [ ] All network steps are called before any act call (verified via ordering test)
- [ ] `act` receives the output vector produced by *this* step's network update, not the previous step's
- [ ] `env.agents` and `env.target` are readable after each step
- [ ] A minimal two-agent loop runs end-to-end: construct two Agents, run 10 steps, read agent positions
- [ ] All tests pass

## Blocked by

- `01-network-package-scaffold.md`
- `02-sensor-utilities.md`
