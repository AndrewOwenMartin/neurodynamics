"""
Inspect a single Campos & Froese trial in detail.

Runs one trial and produces:
  - Text step log to stdout (every --interval steps, default 1000)
  - positions.png  — agent positions + contact shading
  - neurons.png    — per-neuron sigmoid outputs, sensor inputs, motor velocity

Usage:
    .venv/bin/python scripts/inspect_trial.py [--seed N] [--trial N]
                                               [--interval N] [--out DIR]

--seed and --trial together reproduce any trial from milestone1.py exactly.
--interval 0 suppresses the text log.
"""

import argparse
import math
import os
import random

import matplotlib.pyplot as plt

from neurodynamics.agent import Agent
from neurodynamics.environment import Environment
from neurodynamics.network import Connection, Network, Neuron
import neurodynamics.sensors as sensors


# ── Fig 4 parameters (must match milestone1.py) ───────────────────────────────
_NEURON_PARAMS = [
    (65.465, -3.900),   # y1 — drives motor
    (56.069,  7.946),   # y2 — target / constant-value sensor
    (90.707, -1.785),   # y3 — self-position sensor
]
_CONNECTION_PARAMS = [
    (0, 0, -13.805),
    (1, 1,   2.591),
    (2, 2,   8.036),
    (0, 1,   9.994),
    (1, 0,  -6.876),
    (0, 2, -13.988),
    (2, 0,  -5.588),
    (2, 1,  10.117),
    (1, 2, -14.843),
]

W_CONTACT_Y1 =  -1.752
W_SELFPOS_Y3 = -13.456
W_TARGET_Y2  =   6.792

MAX_SPEED         = 0.01
CONTACT_THRESHOLD = 0.2
ENV_LIMIT         = 1.0
TRIAL_LENGTH      = 300.0
DT                = 0.01
STEPS             = int(TRIAL_LENGTH / DT)


# ── Network / agent construction ──────────────────────────────────────────────

def _make_network() -> Network:
    neurons = [Neuron(tau=tau, bias=bias, gain=1.0) for tau, bias in _NEURON_PARAMS]
    print(f"{neurons=}")
    connections = [Connection(src=s, dst=d, weight=w) for s, d, w in _CONNECTION_PARAMS]
    return Network(neurons, connections)


def _sender_sense(agent: Agent, env: Environment) -> list[float]:
    other = env.agents[1]
    c = sensors.contact(agent, other, CONTACT_THRESHOLD, env)
    d = sensors.distance(agent.position, env.target, env)
    p = sensors.self_position(agent)
    return [W_CONTACT_Y1 * c, W_TARGET_Y2 * d, W_SELFPOS_Y3 * p]


def _receiver_sense(agent: Agent, env: Environment) -> list[float]:
    other = env.agents[0]
    c = sensors.contact(agent, other, CONTACT_THRESHOLD, env)
    p = sensors.self_position(agent)
    return [W_CONTACT_Y1 * c, W_TARGET_Y2 * (-1.0), W_SELFPOS_Y3 * p]


def _act(agent: Agent, outputs: list[float]) -> None:
    velocity = MAX_SPEED * (2.0 * outputs[0] - 1.0)
    new_pos = agent.position + velocity * DT
    if agent.domain is not None:
        lo, hi = agent.domain
        agent.position = max(lo, min(hi, new_pos))
    else:
        agent.position = new_pos % ENV_LIMIT


# ── Trial runner ──────────────────────────────────────────────────────────────

def run_trial(target: float, sender_pos: float, receiver_pos: float) -> list[dict]:
    sender = Agent(
        network=_make_network(),
        sense=_sender_sense,
        act=_act,
        position=sender_pos,
        domain=(0.0, 0.33),
        # domain defaults to (0.0, 0.33) — sender stays in left region
    )
    receiver = Agent(
        network=_make_network(),
        sense=_receiver_sense,
        act=_act,
        position=receiver_pos,
        domain=None,
    )
    env = Environment(agents=[sender, receiver], target=target)

    history: list[dict] = []
    for _ in range(STEPS):
        all_inputs  = [a.sense(a, env) for a in env.agents]
        all_outputs = [a.network.step(DT, inp) for a, inp in zip(env.agents, all_inputs)]
        for a, out in zip(env.agents, all_outputs):
            a.act(a, out)
        history.append({
            'positions': [a.position for a in env.agents],
            'states':    [list(a.network.state) for a in env.agents],
            'outputs':   [list(o) for o in all_outputs],
            'inputs':    [list(inp) for inp in all_inputs],
        })
    return history


# ── Text log ──────────────────────────────────────────────────────────────────

def _in_contact(s_pos: float, r_pos: float) -> bool:
    dist = abs(s_pos - r_pos)
    return min(dist, ENV_LIMIT - dist) < CONTACT_THRESHOLD


def print_text_log(history: list[dict], interval: int) -> None:
    if interval <= 0:
        return
    print(f"\n{'step':>6}  {'time':>7}  {'sender':>8}  {'receiver':>9}  {'contact':>7}")
    print("-" * 52)
    for i, entry in enumerate(history):
        if i % interval == 0 or i == len(history) - 1:
            t = (i + 1) * DT
            s_pos, r_pos = entry['positions']
            flag = 'CONTACT' if _in_contact(s_pos, r_pos) else '-'
            print(f"{i+1:>6}  {t:>7.2f}  {s_pos:>8.4f}  {r_pos:>9.4f}  {flag:>7}")


# ── Plots ──────────────────────────────────────────────────────────────────────

def _contact_spans(history: list[dict]) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    in_c = False
    start = 0.0
    for i, e in enumerate(history):
        s, r = e['positions']
        c = _in_contact(s, r)
        t = (i + 1) * DT
        if c and not in_c:
            start = t
            in_c = True
        elif not c and in_c:
            spans.append((start, t))
            in_c = False
    if in_c:
        spans.append((start, (len(history)) * DT))
    return spans


def plot_positions(history: list[dict], target: float, out_path: str) -> None:
    times = [(i + 1) * DT for i in range(len(history))]
    sender_pos   = [e['positions'][0] for e in history]
    receiver_pos = [e['positions'][1] for e in history]

    fig, ax = plt.subplots(figsize=(13, 4))
    for start, end in _contact_spans(history):
        ax.axvspan(start, end, alpha=0.15, color='grey', lw=0)
    ax.plot(times, sender_pos,   lw=0.7, color='steelblue',  label='sender')
    ax.plot(times, receiver_pos, lw=0.7, color='darkorange', label='receiver')
    ax.axhline(target, color='crimson', ls='--', lw=1.0, label=f'target = {target:.3f}')
    ax.set_xlim(0, TRIAL_LENGTH)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('position')
    ax.set_title('Agent positions  (grey = contact)')
    ax.legend(loc='upper right', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def plot_neurons(history: list[dict], out_path: str) -> None:
    times = [(i + 1) * DT for i in range(len(history))]
    contact_spans = _contact_spans(history)

    n_agents  = 2
    n_neurons = 3
    agent_labels  = ['sender', 'receiver']
    neuron_labels = ['y1  (motor neuron)', 'y2  (target input)', 'y3  (self-position)']

    # Collect per-agent, per-neuron series
    outputs    = [[[] for _ in range(n_neurons)] for _ in range(n_agents)]
    inp_series = [[[] for _ in range(n_neurons)] for _ in range(n_agents)]
    motor_vel  = [[] for _ in range(n_agents)]

    for e in history:
        for ag in range(n_agents):
            for n in range(n_neurons):
                outputs[ag][n].append(e['outputs'][ag][n])
                inp_series[ag][n].append(e['inputs'][ag][n])
            motor_vel[ag].append(MAX_SPEED * (2.0 * e['outputs'][ag][0] - 1.0))

    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True)

    for ag in range(n_agents):
        # y1 / y2 / y3 rows
        for n in range(n_neurons):
            ax = axes[n][ag]
            for start, end in contact_spans:
                ax.axvspan(start, end, alpha=0.12, color='grey', lw=0)
            ax.plot(times, outputs[ag][n], lw=0.7, color='steelblue', label='output σ(s+θ)')
            ax2 = ax.twinx()
            ax2.plot(times, inp_series[ag][n], lw=0.5, color='darkorange',
                     alpha=0.75, ls='--', label='weighted sensor input')
            ax2.tick_params(axis='y', labelsize=7, labelcolor='darkorange')
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel(neuron_labels[n], fontsize=8)
            if n == 0:
                ax.set_title(agent_labels[ag], fontsize=10, fontweight='bold')

        # motor velocity row
        ax = axes[3][ag]
        for start, end in contact_spans:
            ax.axvspan(start, end, alpha=0.12, color='grey', lw=0)
        ax.plot(times, motor_vel[ag], lw=0.7, color='seagreen')
        ax.axhline(0, color='grey', ls=':', lw=0.8)
        ax.set_ylabel('motor velocity', fontsize=8)
        ax.set_xlabel('time (s)')
        ax.set_xlim(0, TRIAL_LENGTH)

    # Shared legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color='steelblue',  lw=1.5, label='sigmoid output'),
        Line2D([0], [0], color='darkorange', lw=1.5, ls='--', label='weighted sensor input'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Neuron outputs and sensor inputs  (grey = contact)', fontsize=11)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Inspect one Campos & Froese trial: text log + position and neuron plots.'
    )
    parser.add_argument('--seed',     type=int, default=42,
                        help='random seed matching milestone1.py (default 42)')
    parser.add_argument('--trial',    type=int, default=1,
                        help='trial number 1-indexed (default 1)')
    parser.add_argument('--interval', type=int, default=1000,
                        help='text log step interval (0 = off, default 1000)')
    parser.add_argument('--out',      type=str, default='.',
                        help='directory for saved plots (default .)')
    args = parser.parse_args()

    # Fast-forward the RNG to the requested trial
    random.seed(args.seed)
    for _ in range(args.trial - 1):
        random.uniform(0.5, 1.0)   # target
        random.uniform(0.0, 0.3)   # sender_pos
        random.uniform(0.0, 0.3)   # receiver_pos

    target       = random.uniform(0.5, 1.0)
    sender_pos   = random.uniform(0.0, 0.3)
    receiver_pos = random.uniform(0.0, 0.3)

    print(f"Trial {args.trial}  seed={args.seed}")
    print(f"  target={target:.4f}  sender_pos={sender_pos:.4f}  receiver_pos={receiver_pos:.4f}")
    print(f"  running {STEPS} steps...")

    history = run_trial(target, sender_pos, receiver_pos)

    s_final, r_final = history[-1]['positions']
    print(f"  done.  sender_final={s_final:.4f}  receiver_final={r_final:.4f}")

    all_finite = all(
        math.isfinite(s)
        for e in history for row in e['states'] for s in row
    )
    print(f"  states_finite={all_finite}")

    print_text_log(history, args.interval)

    os.makedirs(args.out, exist_ok=True)
    prefix = os.path.join(args.out, f"trial{args.trial:02d}_seed{args.seed}")
    plot_positions(history, target, f"{prefix}_positions.png")
    plot_neurons(history,           f"{prefix}_neurons.png")


if __name__ == '__main__':
    main()
