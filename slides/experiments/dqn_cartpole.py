"""Lecture 11: DQN on CartPole-v1 and what its two tricks buy.

Variants (same network, optimiser, exploration and number of gradient steps):
  dqn        replay buffer (10 000 transitions, random minibatches of 128) + target network (copied every 100 steps)
  no_target  replay buffer, the target computed with the online network itself
  online     no replay buffer: one gradient step per environment step on the newest transition only (target network)
  double     dqn with the Double DQN target (online network picks the action, target network evaluates it)
  ln_no_target  no_target with LayerNorm after each hidden linear layer (the idea of PQN, Gallici et al. 2025)
  ln_dqn        dqn with the same LayerNorm network
8 seeds each, 50 000 environment steps, one gradient step per environment step after 1 000 random steps.
Every 1 000 steps: 5 greedy evaluation episodes (return, and the discounted return from the start state) and the
network's own estimate max_a Q(s0, a) of that discounted return (overestimation).
For seed 0 of "dqn": greedy episodes at a few checkpoints (cart position, angle, Q-values per step) for the replay
widget.

Run: .venv/bin/python experiments/dqn_cartpole.py   (about 10 minutes on 8 CPU cores; per-run results cached in
experiments/data/dqn/). Output: assets/lecture11/data/dqn_cartpole.json.
"""
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "experiments" / "data" / os.environ.get("CACHE", "dqn")
OUT = ROOT / "assets" / "lecture11" / "data" / "dqn_cartpole.json"

VARIANTS = os.environ.get("VARIANTS", "dqn,no_target,online,double,ln_no_target,ln_dqn").split(",")
SEEDS = list(range(8))
STEPS = 50_000
START = 1_000          # random actions before learning starts
BUFFER = 10_000
BATCH = 128
GAMMA = 0.99
TARGET_EVERY = int(os.environ.get("TARGET_EVERY", "100"))
LR = float(os.environ.get("LR", "5e-4"))
EPS_START, EPS_END, EPS_STEPS = 1.0, 0.05, 10_000
EVAL_EVERY, EVAL_EPISODES = 1_000, 5
CHECKPOINTS = [0, 3_000, 8_000, 20_000, 50_000]


def mlp(ln=False):
    if ln:   # Linear -> LayerNorm -> ReLU, as in PQN
        return nn.Sequential(nn.Linear(4, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 128), nn.LayerNorm(128),
                             nn.ReLU(), nn.Linear(128, 2))
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))


def greedy_episode(net, env, seed, record=False):
    s, _ = env.reset(seed=seed)
    total, disc, g, traj = 0.0, 0.0, 1.0, []
    q0 = None
    done = False
    while not done:
        with torch.no_grad():
            q = net(torch.as_tensor(s, dtype=torch.float32)[None])[0]
        if q0 is None:
            q0 = float(q.max())
        a = int(q.argmax())
        if record:
            traj.append([round(float(s[0]), 4), round(float(s[2]), 4), round(float(q[0]), 2), round(float(q[1]), 2), a])
        s, r, term, trunc, _ = env.step(a)
        total += r
        disc += g * r
        g *= GAMMA
        done = term or trunc
    return total, disc, q0, traj


def run(args):
    variant, seed = args
    path = CACHE / f"{variant}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env, eval_env = gym.make("CartPole-v1"), gym.make("CartPole-v1")
    ln = variant.startswith("ln_")
    net = mlp(ln)
    target = mlp(ln); target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    use_replay = variant in ("dqn", "no_target", "double", "ln_no_target", "ln_dqn")
    use_target = variant in ("dqn", "double", "online", "ln_dqn")
    online = variant == "online"
    cap = BUFFER if use_replay else BATCH
    S = np.zeros((cap, 4), np.float32); A = np.zeros(cap, np.int64); R = np.zeros(cap, np.float32)
    S2 = np.zeros((cap, 4), np.float32); D = np.zeros(cap, np.float32)
    n, idx = 0, 0
    s, _ = env.reset(seed=seed)
    ep_ret, train_returns = 0.0, []
    evals, episodes = [], {}
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            res = [greedy_episode(net, eval_env, 10_000 + 100 * seed + k) for k in range(EVAL_EPISODES)]
            evals.append([step, float(np.mean([r[0] for r in res])), float(np.mean([r[1] for r in res])),
                          float(np.mean([r[2] for r in res]))])
        if variant == "dqn" and seed == 0 and step in CHECKPOINTS:
            tot, _, _, traj = greedy_episode(net, eval_env, 777, record=True)
            episodes[str(step)] = {"return": tot, "traj": traj}
        if step == STEPS:
            break
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * step / EPS_STEPS)
        if step < START or random.random() < eps:
            a = random.randrange(2)
        else:
            with torch.no_grad():
                a = int(net(torch.as_tensor(s, dtype=torch.float32)[None])[0].argmax())
        s2, r, term, trunc, _ = env.step(a)
        S[idx], A[idx], R[idx], S2[idx], D[idx] = s, a, r, s2, float(term)
        idx = (idx + 1) % cap; n = min(n + 1, cap)
        ep_ret += r
        s = s2
        if term or trunc:
            train_returns.append([step + 1, ep_ret]); ep_ret = 0.0
            s, _ = env.reset()
        if step >= START:
            if use_replay:
                b = np.random.randint(0, n, BATCH)
            elif online:
                b = np.array([(idx - 1) % cap])
            else:
                b = (idx - 1 - np.arange(BATCH)) % cap   # the most recent BATCH transitions, in order
            st, at, rt = torch.as_tensor(S[b]), torch.as_tensor(A[b]), torch.as_tensor(R[b])
            s2t, dt = torch.as_tensor(S2[b]), torch.as_tensor(D[b])
            with torch.no_grad():
                tnet = target if use_target else net
                if variant == "double":
                    a2 = net(s2t).argmax(1, keepdim=True)
                    q2 = tnet(s2t).gather(1, a2)[:, 0]
                else:
                    q2 = tnet(s2t).max(1).values
                y = rt + GAMMA * (1 - dt) * q2
            q = net(st).gather(1, at[:, None])[:, 0]
            loss = F.smooth_l1_loss(q, y)
            opt.zero_grad(); loss.backward(); opt.step()
            if use_target and (step - START) % TARGET_EVERY == 0:
                target.load_state_dict(net.state_dict())
    out = {"variant": variant, "seed": seed, "evals": evals, "train_returns": train_returns, "episodes": episodes}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"{variant} seed {seed}: final eval {evals[-1][1]:.0f}, best {max(e[1] for e in evals):.0f}", flush=True)
    return out


def main():
    jobs = [(v, s) for v in VARIANTS for s in SEEDS]
    workers = int(os.environ.get("WORKERS", "8"))
    with Pool(workers) as p:
        runs = p.map(run, jobs, chunksize=1)
    by = {v: [r for r in runs if r["variant"] == v] for v in VARIANTS}
    summary = {}
    for v, rs in by.items():
        E = np.array([r["evals"] for r in rs])            # seeds x evals x 4
        steps = E[0, :, 0].astype(int).tolist()
        ret = E[:, :, 1]
        last10 = ret[:, -10:].mean(1)                    # mean greedy return over the last 10 000 steps
        summary[v] = {
            "steps": steps,
            "return_mean": np.round(ret.mean(0), 1).tolist(),
            "return_seeds": np.round(ret, 1).tolist(),
            "disc_return_mean": np.round(E[:, :, 2].mean(0), 2).tolist(),
            "q0_mean": np.round(E[:, :, 3].mean(0), 2).tolist(),
            "last10k_per_seed": np.round(last10, 1).tolist(),
            "last10k_mean": round(float(last10.mean()), 1),
            "solved_evals_frac": round(float((ret >= 475).mean()), 3),
        }
        print(f"{v:10s} last 10k steps: {summary[v]['last10k_mean']:6.1f}  per seed {summary[v]['last10k_per_seed']}"
              f"  evals at >= 475: {summary[v]['solved_evals_frac']:.2f}"
              f"  final Q(s0) {summary[v]['q0_mean'][-1]:.1f} vs discounted return {summary[v]['disc_return_mean'][-1]:.1f}")
    dqn0 = next(r for r in by["dqn"] if r["seed"] == 0)
    out = {
        "config": {"steps": STEPS, "start": START, "buffer": BUFFER, "batch": BATCH, "gamma": GAMMA,
                   "target_every": TARGET_EVERY, "lr": LR, "eps": [EPS_START, EPS_END, EPS_STEPS],
                   "eval_every": EVAL_EVERY, "eval_episodes": EVAL_EPISODES, "seeds": len(SEEDS),
                   "net": "4-128-128-2 MLP, ReLU, Adam, Huber loss"},
        "variants": summary,
        "train_returns_dqn_seed0": dqn0["train_returns"],
        "episodes": dqn0["episodes"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        r = run((sys.argv[2], int(sys.argv[3])))
        print(r["evals"][-5:])
    else:
        main()
