Status: done

## What to build

Implement the Sensor Utilities module: three plain functions in `neurodynamics/sensors.py` that map Environment state into sensory inputs for sense functions.

- `contact(agent1, agent2, threshold) -> float` — returns 1.0 if the two agents are within `threshold` distance of each other, 0.0 otherwise.
- `distance(pos1, pos2) -> float` — returns the absolute scalar distance between two positions.
- `self_position(agent) -> float` — returns the agent's current position.

These are composable building blocks. They do not live on Network, Agent, or Environment — they are standalone functions callers use inside their own `sense` callbacks.

Also update `neurodynamics/__init__.py` to re-export `contact`, `distance`, `self_position`.

No numpy.

## Acceptance criteria

- [x] `from neurodynamics import contact, distance, self_position` works
- [x] `contact(a, b, threshold)` returns `1.0` when agents are within threshold, `0.0` otherwise
- [x] `contact` returns `1.0` at exactly the threshold distance (boundary condition is inclusive)
- [x] `distance(pos1, pos2)` returns the correct absolute distance
- [x] `distance` is symmetric: `distance(a, b) == distance(b, a)`
- [x] `self_position(agent)` returns the agent's `.position` attribute
- [x] All tests pass

## Blocked by

None — can start immediately.
