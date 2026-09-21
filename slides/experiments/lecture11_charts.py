"""Chart data for lecture 11 from experiments/dqn_cartpole.py, and the numbers quoted in the slide text.

Reads assets/lecture11/data/dqn_cartpole.json and writes assets/lecture11/data/charts.json:
  step                                   evaluation points (every 1 000 environment steps)
  ret.{dqn,online,double,no_target,ln_no_target,ln_dqn}  greedy return, mean over the seeds
  seeds.s0 … s7                          greedy return of each DQN seed
  q.{dqn,double,no_target,ln_no_target,ln_dqn}             the network's estimate max_a Q(s0, a) at the start state, mean over seeds
  disc.{dqn,double}                      the discounted return actually obtained from s0 (greedy), mean over seeds
  bound                                  100 = 1 / (1 − γ), the largest possible discounted return
Run: .venv/bin/python experiments/lecture11_charts.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / 'assets/lecture11/data'


def main():
    d = json.loads((D / 'dqn_cartpole.json').read_text())
    V = d['variants']
    steps = V['dqn']['steps']
    out = {
        'step': steps,
        'ret': {k: V[k]['return_mean'] for k in ('dqn', 'online', 'double', 'no_target', 'ln_no_target', 'ln_dqn')},
        'seeds': {f's{i}': s for i, s in enumerate(V['dqn']['return_seeds'])},
        'q': {k: V[k]['q0_mean'] for k in ('dqn', 'double', 'no_target', 'ln_no_target', 'ln_dqn')},
        'disc': {k: V[k]['disc_return_mean'] for k in ('dqn', 'double')},
        'bound': [round(1 / (1 - d['config']['gamma']), 1)] * len(steps),
    }
    (D / 'charts.json').write_text(json.dumps(out, separators=(',', ':')))
    for k in ('dqn', 'online', 'double', 'no_target', 'ln_no_target', 'ln_dqn'):
        v = V[k]
        print(f"{k:10s} mean greedy return over the last 10k steps {v['last10k_mean']:6.1f} (seeds {v['last10k_per_seed']}); "
              f"final Q(s0) {v['q0_mean'][-1]:.4g}, discounted return {v['disc_return_mean'][-1]:.1f}")
    s = V['dqn']['return_seeds']
    drops = sum(1 for r in s for a, b in zip(r, r[1:]) if a >= 475 and b < 200)
    print(f"DQN: evaluations at 500 then below 200 at the next one: {drops} times over {len(s)} seeds")
    print('episodes (seed 0):', {k: e['return'] for k, e in d['episodes'].items()})


if __name__ == '__main__':
    main()
