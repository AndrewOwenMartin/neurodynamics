# ADR 0002: Scope and constraints

## Status
Accepted

## No numpy (for now)

Pure Python throughout. No numpy or pandas dependency.

The networks in scope are tiny (≤10 nodes) and the library has no other need for array operations. numpy adds no benefit at this scale.

This is worth recording because neural network code conventionally reaches for numpy by default. The decision here is simply that it isn't needed yet — not that it is unwelcome. If performance becomes a bottleneck or numpy enables something practical (e.g. batch trial runs, vectorised evolution), add it then.

## Caller owns the loop

The library provides no trial runner, history logger, or data capture mechanism. Callers write their own loop:

```python
history = []
for _ in range(steps):
    env.step(dt)
    history.append({
        'positions': [a.position for a in env.agents],
        'states': [list(a.network.state) for a in env.agents],
    })
```

All state is readable as plain attributes after each `env.step()`. The library records nothing.

## Evolution out of scope

The library constructs and runs CTRNNs. Evolutionary search is the caller's responsibility. `Connection.weight` is a plain float — callers mutate it however they like outside the library.
