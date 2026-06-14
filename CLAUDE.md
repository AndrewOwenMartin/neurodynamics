# Neurodynamics

A Python library implementing Continuous-Time Recurrent Neural Networks (CTRNNs) for minimal cognitive modelling, based on Campos & Froese 2017.

## Development setup

Virtual environment is at `.venv/`. Run tests with:

```
PYTHONPATH=. .venv/bin/pytest
```

The package is not installed into the venv — `PYTHONPATH=.` is required. Do not use `pip install -e .`; the setuptools editable install does not work with this Python version.

## Agent skills

### Issue tracker

Issues live as local markdown files under `.scratch/<feature-slug>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at repo root, ADRs in `docs/adr/`. See `docs/agents/domain.md`.
