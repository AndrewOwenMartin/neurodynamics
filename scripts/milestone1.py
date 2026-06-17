"""
Milestone 1 — Campos & Froese (2017) Fig 4 reproduction.

Runs 10 trials with randomised starting positions and prints a per-trial
summary confirming the time-series data is structurally valid.

All network parameters are transcribed directly from Fig 4 of:
  paper/camposfroese_2017.pdf
"""

import math
import random

from neurodynamics.agent import Agent
from neurodynamics.environment import Environment
from neurodynamics.network import Connection, Network, Neuron
import neurodynamics.sensors as sensors

# ── Fig 4 neuron parameters ───────────────────────────────────────────────────
# τ (time constant), θ (bias).  Gain G=1 for all neurons; sensor weights are
# applied in the sense functions rather than via the per-neuron gain field.
# Source: docs/weights.md (signs determined from arrowhead shape in Fig 4).
_NEURON_PARAMS: list[tuple[float, float]] = [
    (65.465, -3.900),   # y1 (index 0) — drives motor
    (56.069,  7.946),   # y2 (index 1) — target / constant-value sensor
    (90.707, -1.785),   # y3 (index 2) — self-position sensor
]

# ── Fig 4 inter-neuron connection weights ─────────────────────────────────────
# (src, dst, weight).  Negative = inhibitory (circle arrowhead in Fig 4).
_CONNECTION_PARAMS: list[tuple[int, int, float]] = [
    (0, 0, -13.805),   # y1 → y1 (self, inhibitory)
    (1, 1,   2.591),   # y2 → y2 (self)
    (2, 2,   8.036),   # y3 → y3 (self)
    (0, 1,   9.994),   # y1 → y2
    (1, 0,  -6.876),   # y2 → y1 (inhibitory)
    (0, 2, -13.988),   # y1 → y3 (inhibitory)
    (2, 0,  -5.588),   # y3 → y1 (inhibitory)
    (2, 1,  10.117),   # y3 → y2
    (1, 2, -14.843),   # y2 → y3 (inhibitory)
]

# ── Fig 4 sensor-to-neuron weights ────────────────────────────────────────────
# These scale raw sensor values in the sense functions.
# Contact sensor feeds y1 only (not y3).
W_CONTACT_Y1 =  -1.752   # contact sensor → y1 (inhibitory)
W_SELFPOS_Y3 = -13.456   # self-position sensor → y3 (inhibitory)
W_TARGET_Y2  =   6.792   # target / constant-value sensor → y2
W_MOTOR_Y1   =  13.011   # y1 → Motor (used in act)

# ── Environment / trial parameters ────────────────────────────────────────────
MAX_SPEED         = 0.01    # units per time-unit
CONTACT_THRESHOLD = 0.2     # units
ENV_LIMIT         = 1.0     # environment length

TRIAL_LENGTH      = 300.0   # time units
DT                = 0.01    # time units per step
STEPS             = int(TRIAL_LENGTH / DT)   # 30 000

NUM_TRIALS        = 10
INITIAL_POS_MAX   = 0.3     # both agents start in [0, INITIAL_POS_MAX]
TARGET_MIN        = 0.5     # targets drawn from [TARGET_MIN, ENV_LIMIT]


# ── Network factory ───────────────────────────────────────────────────────────

def _make_network() -> Network:
    neurons = [Neuron(tau=tau, bias=bias, gain=1.0)
               for tau, bias in _NEURON_PARAMS]
    connections = [Connection(src=s, dst=d, weight=w)
                   for s, d, w in _CONNECTION_PARAMS]
    return Network(neurons, connections)


# ── Sense functions ───────────────────────────────────────────────────────────

def _sender_sense(agent: Agent, env: Environment) -> list[float]:
    other = env.agents[1]
    c = sensors.contact(agent, other, CONTACT_THRESHOLD, env)
    d = sensors.distance(agent.position, env.target, env)
    p = sensors.self_position(agent)
    return [
        W_CONTACT_Y1 * c,          # y1: contact (inhibitory)
        W_TARGET_Y2  * d,          # y2: distance to target
        W_SELFPOS_Y3 * p,          # y3: self-position (inhibitory)
    ]


def _receiver_sense(agent: Agent, env: Environment) -> list[float]:
    other = env.agents[0]
    c = sensors.contact(agent, other, CONTACT_THRESHOLD, env)
    p = sensors.self_position(agent)
    return [
        W_CONTACT_Y1 * c,          # y1: contact (inhibitory)
        W_TARGET_Y2  * (-1.0),     # y2: fixed at -1, no direct target knowledge
        W_SELFPOS_Y3 * p,          # y3: self-position (inhibitory)
    ]


# ── Act functions ─────────────────────────────────────────────────────────────

def _make_act():
    """y1 output drives velocity.

    If agent.domain is set, position is clamped within (lo, hi).
    If agent.domain is None, position wraps around the full environment.
    """
    def act(agent: Agent, outputs: list[float]) -> None:
        velocity = MAX_SPEED * (2.0 * outputs[0] - 1.0)
        new_pos = agent.position + velocity * DT
        if agent.domain is not None:
            lo, hi = agent.domain
            agent.position = max(lo, min(hi, new_pos))
        else:
            agent.position = new_pos % ENV_LIMIT
    return act


# ── Trial runner ──────────────────────────────────────────────────────────────

def run_trial(
    target: float,
    sender_pos: float,
    receiver_pos: float,
) -> list[dict]:
    sender = Agent(
        network=_make_network(),
        sense=_sender_sense,
        act=_make_act(),
        position=sender_pos,
        # domain defaults to (0.0, 0.33) — sender is restricted to left region
    )
    receiver = Agent(
        network=_make_network(),
        sense=_receiver_sense,
        act=_make_act(),
        position=receiver_pos,
        domain=None,  # receiver wraps freely around the full environment
    )
    env = Environment(agents=[sender, receiver], target=target)

    history: list[dict] = []
    for _ in range(STEPS):
        # Synchronous update: sense all → step all → act all
        all_inputs  = [a.sense(a, env) for a in env.agents]
        all_outputs = [a.network.step(DT, inp)
                       for a, inp in zip(env.agents, all_inputs)]
        for a, out in zip(env.agents, all_outputs):
            a.act(a, out)

        history.append({
            'positions': [a.position for a in env.agents],
            'states':    [list(a.network.state) for a in env.agents],
            'outputs':   [list(o) for o in all_outputs],
        })

    return history


# ── Per-trial validation ──────────────────────────────────────────────────────

def _validate(trial_num: int, history: list[dict], target: float) -> bool:
    steps_ok = len(history) == STEPS

    pos_ok = all(
        0.0 <= p <= 1.0
        for entry in history
        for p in entry['positions']
    )
    states_ok = all(
        math.isfinite(s)
        for entry in history
        for row in entry['states']
        for s in row
    )

    final = history[-1]
    print(f"Trial {trial_num:02d}  target={target:.4f}")
    print(f"  steps={len(history)}/{STEPS}  "
          f"sender_final={final['positions'][0]:.4f}  "
          f"receiver_final={final['positions'][1]:.4f}")
    print(f"  steps_ok={steps_ok}  pos_in_[0,1]={pos_ok}  states_finite={states_ok}")

    return steps_ok and pos_ok and states_ok


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    random.seed(42)
    all_ok = True

    for i in range(1, NUM_TRIALS + 1):
        target      = random.uniform(TARGET_MIN, ENV_LIMIT)
        sender_pos  = random.uniform(0.0, INITIAL_POS_MAX)
        receiver_pos = random.uniform(0.0, INITIAL_POS_MAX)

        history = run_trial(target, sender_pos, receiver_pos)
        ok = _validate(i, history, target)
        all_ok = all_ok and ok

    print()
    print("All trials passed." if all_ok else "Some trials FAILED.")


if __name__ == '__main__':
    main()
