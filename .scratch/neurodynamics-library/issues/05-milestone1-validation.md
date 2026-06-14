Status: ready-for-human

## What to build

Inspect the time-series data produced by the milestone 1 script and determine whether the expected emergent behaviour from Campos & Froese 2017 is present. Explore parameter tweaks if the behaviour is absent or marginal.

The expected behaviour: sender and receiver agents initially roam seemingly randomly; once they come into contact they "dance" (prolonged contact); after the dance, the receiver shoots off and gradually stops at the target location.

This is a human-in-the-loop issue. The script from issue #04 produces the raw data; this issue is about reading it.

Suggested approach:
- Plot agent positions over time for several trials
- Plot neuron activations (sigmoid outputs) for both agents over time
- Look for the characteristic contact period followed by directed receiver movement
- If the behaviour is absent: check parameter transcription against Fig 4, check the contact/target sensor wiring, check the motor mapping, consider trying different random seeds or initial conditions
- If the behaviour is marginal: try small perturbations to weights or τ values and observe effect

## Acceptance criteria

- [ ] At least one trial shows the characteristic "dance then shoot" pattern (prolonged contact followed by receiver moving to target)
- [ ] Neuron activation plots are inspected and make qualitative sense (e.g. y1 motor neuron changes during and after contact)
- [ ] Findings documented — either "behaviour confirmed" or a note on what diverges from the paper and what was tried

## Blocked by

- `04-milestone1-script.md`
