# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`CONTEXT.md`** at the repo root — authoritative glossary: Network, Neuron, Connection, Agent, Environment, Sensor Utilities.
- **`docs/adr/`** — read ADRs that touch the area you're about to work in.

If any of these files don't exist, **proceed silently**.

## File structure

Single-context repo:

```
/
├── CONTEXT.md
├── docs/
│   └── adr/
│       └── 0001-sparse-connections-over-weight-matrix.md
└── neurodynamics/
```

This repo is currently single-context. If it grows to justify separate concerns (e.g. a simulation layer vs. a library layer), it will adopt `CONTEXT-MAP.md` pointing to per-context `CONTEXT.md` files.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `CONTEXT.md`. Canonical terms: **Network**, **Neuron**, **Connection**, **Agent**, **Environment**, **Sensor Utilities**.

Don't drift to synonyms — e.g. say "Network" not "model", "Connection" not "edge" or "weight", "Agent" not "bot" or "entity".

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly:

> _Contradicts ADR-0001 (sparse connections over weight matrix) — but worth reopening because…_
