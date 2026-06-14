# ADR 0001: Sparse Connection dataclasses over a dense weight matrix

## Status
Accepted

## Context
Most CTRNN implementations represent weights as a dense N×N matrix (numpy array), which enables vectorised updates via matrix multiplication. The canonical CTRNN equation (τᵢṡᵢ = −sᵢ + Σⱼ ωⱼᵢσ(sⱼ+θⱼ) + GᵢIᵢ) maps naturally onto a matrix-vector product.

## Decision
Weights are represented as a list of `Connection(src, dst, weight)` dataclasses. There is no weight matrix.

## Reasons
- Networks in scope are tiny (≤10 nodes, ≤100 weights) — no performance argument for vectorisation.
- The topologies of interest are sparse small-world networks: clusters of tightly connected nodes with few long-range links. A dense matrix forces every absent connection to be explicitly zeroed and makes topology invisible.
- Individual connections are the unit of evolution and analysis. A `Connection` object can be named, inspected, and mutated directly; a matrix cell cannot.
- Reading Fig 4 of Campos & Froese 2017 into code is a one-to-one transcription: each arrow becomes one `Connection(src=..., dst=..., weight=...)` line.

## Consequences
- The inner loop of `Network.step()` iterates over connections rather than doing a matrix multiply. Acceptable at this scale.
- If performance becomes a bottleneck, the connection list can be compiled to a matrix at construction time as an internal optimisation without changing the public API.
