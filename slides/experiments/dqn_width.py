"""Lecture 11: aliasing. Do bigger networks generalize less "inappropriately" between states, and diverge less?

Same setup as experiments/dqn_cartpole.py (CartPole-v1, Adam 5e-4, Huber, buffer 10 000, batch 128, gamma 0.99,
epsilon 1 -> 0.05 over 10k steps, 50 000 steps, 8 seeds), but the two hidden layers have width 16, 64, 256 or 1024,
and two variants: "dqn" (target network copied every 100 steps) and "no_target" (targets from the online network).

Aliasing is measured directly every 5 000 steps: for 64 fixed transitions (s_i, a_i) from the replay buffer, the
gradients g_i = d Q(s_i, a_i) / d theta. A gradient step that raises Q(s_i, a_i) changes Q(s_j, a_j) by
lr * g_j . g_i (to first order), so the cosine |g_i . g_j| / (|g_i| |g_j|), averaged over pairs i != j, says how much
an update at one state drags the others along (1: all move together; 0: independent).

Run: .venv/bin/python experiments/dqn_width.py   (about 30 minutes on 8 CPU cores; per-run results cached in
experiments/data/dqn_width/). Output: assets/lecture11/data/dqn_width.json and dqn_width_chart.json.

Result (8 seeds): with the target network, width 16 -> 1024 lowers the cosine 0.50 -> 0.39, Q(s0) 1e6 -> 108 and raises
the return 19 -> 450; without it every width diverges (Q(s0) 4e6 -> 1e10, cosine 0.50 -> 0.46).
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
CACHE = ROOT / "experiments" / "data" / "dqn_width"
OUT = ROOT / "assets" / "lecture11" / "data" / "dqn_width.json"
CHART = ROOT / "assets" / "lecture11" / "data" / "dqn_width_chart.json"

WIDTHS = [16, 64, 256, 1024]
VARIANTS = ["no_target", "dqn"]
SEEDS = list(range(8))
STEPS = 50_000
START = 1_000
BUFFER = 10_000
BATCH = 128
GAMMA = 0.99
TARGET_EVERY = 100
LR = 5e-4
EPS_START, EPS_END, EPS_STEPS = 1.0, 0.05, 10_000
EVAL_EVERY, EVAL_EPISODES = 1_000, 5
ALIAS_EVERY, ALIAS_N = 5_000, 64


def mlp(w):
    return nn.Sequential(nn.Linear(4, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 2))


def greedy_episode(net, env, seed):
    s, _ = env.reset(seed=seed)
    total, disc, g, q0, done = 0.0, 0.0, 1.0, None, False
    while not done:
        with torch.no_grad():
            q = net(torch.as_tensor(s, dtype=torch.float32)[None])[0]
        if q0 is None:
            q0 = float(q.max())
        s, r, term, trunc, _ = env.step(int(q.argmax()))
        total += r; disc += g * r; g *= GAMMA
        done = term or trunc
    return total, disc, q0


def gradient_cosine(net, S, A):
    """Mean |cos| between the parameter gradients of Q(s_i, a_i) over pairs i != j."""
    G = []
    for s, a in zip(S, A):
        net.zero_grad()
        net(torch.as_tensor(s)[None])[0, int(a)].backward()
        G.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
    G = torch.stack(G)
    G = G / G.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = (G @ G.T).abs()
    n = len(S)
    return float((C.sum() - C.diagonal().sum()) / (n * (n - 1)))


def run(args):
    variant, width, seed = args
    path = CACHE / f"{variant}_{width}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env, eval_env = gym.make("CartPole-v1"), gym.make("CartPole-v1")
    net = mlp(width)
    target = mlp(width); target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    use_target = variant == "dqn"
    S = np.zeros((BUFFER, 4), np.float32); A = np.zeros(BUFFER, np.int64); R = np.zeros(BUFFER, np.float32)
    S2 = np.zeros((BUFFER, 4), np.float32); D = np.zeros(BUFFER, np.float32)
    n, idx = 0, 0
    s, _ = env.reset(seed=seed)
    evals, alias = [], []
    probe = None
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            res = [greedy_episode(net, eval_env, 10_000 + 100 * seed + k) for k in range(EVAL_EPISODES)]
            evals.append([step, float(np.mean([r[0] for r in res])), float(np.mean([r[1] for r in res])),
                          float(np.mean([r[2] for r in res]))])
        if step >= START and step % ALIAS_EVERY == 0:
            if probe is None:          # fixed probe transitions, taken from the buffer once learning starts
                pi = np.random.RandomState(1234 + seed).choice(n, ALIAS_N, replace=False)
                probe = (S[pi].copy(), A[pi].copy())
            alias.append([step, gradient_cosine(net, *probe)])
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
        idx = (idx + 1) % BUFFER; n = min(n + 1, BUFFER)
        s = s2
        if term or trunc:
            s, _ = env.reset()
        if step >= START:
            b = np.random.randint(0, n, BATCH)
            st, at, rt = torch.as_tensor(S[b]), torch.as_tensor(A[b]), torch.as_tensor(R[b])
            s2t, dt = torch.as_tensor(S2[b]), torch.as_tensor(D[b])
            with torch.no_grad():
                y = rt + GAMMA * (1 - dt) * (target if use_target else net)(s2t).max(1).values
            q = net(st).gather(1, at[:, None])[:, 0]
            loss = F.smooth_l1_loss(q, y)
            opt.zero_grad(); loss.backward(); opt.step()
            if use_target and (step - START) % TARGET_EVERY == 0:
                target.load_state_dict(net.state_dict())
    out = {"variant": variant, "width": width, "seed": seed, "evals": evals, "alias": alias}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"{variant} w{width} seed {seed}: final eval {evals[-1][1]:.0f}, Q(s0) {evals[-1][3]:.3g}, "
          f"alias {alias[-1][1]:.3f}", flush=True)
    return out


def main():
    # the widest runs first, so that the slow ones do not end up last
    jobs = [(v, w, s) for w in WIDTHS[::-1] for v in VARIANTS for s in SEEDS]
    with Pool(int(os.environ.get("WORKERS", "8"))) as p:
        runs = p.map(run, jobs, chunksize=1)
    summary = {}
    for v in VARIANTS:
        for w in WIDTHS:
            rs = [r for r in runs if r["variant"] == v and r["width"] == w]
            E = np.array([r["evals"] for r in rs])
            Al = np.array([r["alias"] for r in rs])
            last10 = E[:, -10:, 1].mean(1)
            q_last = E[:, -1, 3]
            summary[f"{v}_{w}"] = {
                "steps": E[0, :, 0].astype(int).tolist(),
                "return_mean": np.round(E[:, :, 1].mean(0), 1).tolist(),
                "q0_median": np.round(np.median(E[:, :, 3], 0), 2).tolist(),
                "disc_return_mean": np.round(E[:, :, 2].mean(0), 2).tolist(),
                "last10k_mean": round(float(last10.mean()), 1),
                "last10k_per_seed": np.round(last10, 1).tolist(),
                "q0_final_per_seed": [float(f"{x:.4g}") for x in q_last],
                "alias_steps": Al[0, :, 0].astype(int).tolist(),
                "alias_mean": np.round(Al[:, :, 1].mean(0), 4).tolist(),
                "alias_final_mean": round(float(Al[:, -1, 1].mean()), 4),
            }
            m = summary[f"{v}_{w}"]
            print(f"{v:9s} width {w:5d}: last 10k return {m['last10k_mean']:6.1f}  median final Q(s0) "
                  f"{np.median(q_last):.4g}  gradient cosine {m['alias_final_mean']:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"config": {"widths": WIDTHS, "variants": VARIANTS, "seeds": len(SEEDS),
                                          "steps": STEPS, "lr": LR, "gamma": GAMMA, "target_every": TARGET_EVERY,
                                          "alias_every": ALIAS_EVERY, "alias_n": ALIAS_N},
                               "runs": summary}, separators=(",", ":")))
    print("wrote", OUT)
    # the per-width summary plotted in the deck (one point per width)
    chart = {"width": WIDTHS, "bound": [100] * len(WIDTHS)}
    for v in VARIANTS:
        rs = [summary[f"{v}_{w}"] for w in WIDTHS]
        chart.setdefault("alias", {})[v] = [r["alias_final_mean"] for r in rs]
        chart.setdefault("ret", {})[v] = [r["last10k_mean"] for r in rs]
        chart.setdefault("q", {})[v] = [float(np.median(r["q0_final_per_seed"])) for r in rs]
    CHART.write_text(json.dumps(chart, separators=(",", ":")))
    print("wrote", CHART)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        r = run((sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
        print(r["evals"][-3:], r["alias"])
    else:
        main()
