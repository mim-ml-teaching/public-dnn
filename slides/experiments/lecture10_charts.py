"""Chart data for lecture 10 from the experiment outputs, and the numbers quoted in the slide text.

Reads assets/lecture10/data/{moe,vit_mnist,kv_cache,compute,scaling_laws}.json and writes
  assets/lecture10/data/moe_chart.json   (validation curves: dense 0.83M, MoE, dense 4.8M, on common steps)
  assets/lecture10/data/vit_chart.json   (test accuracy vs number of training images, ViT and CNN)
and prints the values the slides quote (run it after the experiments; the slide text is edited by hand).

Run: .venv/bin/python experiments/lecture10_charts.py
"""
import json

from lecture08_common import ROOT

D = ROOT / 'assets/lecture10/data'


def load(name):
    p = D / f'{name}.json'
    return json.loads(p.read_text()) if p.exists() else None


def main():
    moe = load('moe')
    if moe:
        steps = [c['step'] for c in moe['curve']]
        dense = {c['step']: c['val_bpc'] for c in moe['dense']['0.83M']['curve']}
        big = {c['step']: c['val_bpc'] for c in moe['dense']['4.8M']['curve']}
        chart = {'step': steps, 'moe': [c['val_bpc'] for c in moe['curve']],
                 'dense': [dense.get(s) for s in steps], 'dense_big': [big.get(s) for s in steps]}
        (D / 'moe_chart.json').write_text(json.dumps(chart))
        print(f"MoE: {moe['params_total'] / 1e6:.1f}M total, {moe['params_active'] / 1e6:.2f}M active; val {moe['val_bpc']:.3f}; "
              f"dense 0.83M {moe['dense']['0.83M']['val_bpc']:.3f}; dense 4.8M {moe['dense']['4.8M']['val_bpc']:.3f}; "
              f"time MoE {moe['seconds']:.0f}s vs dense {moe['dense']['0.83M']['seconds']:.0f}s")
        for r in moe['routing']:
            spec = {k: max(v) for k, v in r['by_kind'].items()}
            print(f"  layer {r['layer']}: load {' '.join(f'{x:.2f}' for x in r['load'])}; max share by kind "
                  + ', '.join(f'{k} {v:.2f}' for k, v in spec.items()))
    vit = load('vit_mnist')
    if vit:
        chart = {'n': vit['sizes'], 'vit': [r['test_acc'] for r in vit['vit']], 'cnn': [r['test_acc'] for r in vit['cnn']]}
        (D / 'vit_chart.json').write_text(json.dumps(chart))
        print('ViT', chart['vit'], 'CNN', chart['cnn'], 'params', vit['vit_params'], vit['cnn_params'],
              'neighbour', vit['pos_nearest_is_neighbour'])
    kv = load('kv_cache')
    if kv:
        s = kv['speed']
        print(f"KV: full {s['total_full_s']:.1f}s, cached {s['total_cached_s']:.1f}s; per token at the end "
              f"{s['full_ms'][-1]:.1f} vs {s['cached_ms'][-1]:.1f} ms; max {max(s['full_ms']):.0f} ms")
    comp = load('compute')
    if comp:
        print(f"laptop {comp['laptop_gflops']:.0f} GFLOP/s ({comp['threads']} threads): GPT-3 in {comp['gpt3_on_laptop_years']:,.0f} years")
    sc = load('scaling_laws')
    if sc:
        for b, v in sc['budgets'].items():
            print(f"C={b}: N_opt {v['opt_n'] / 1e3:.0f}k, {v['opt_chars'] / v['opt_n']:.0f} chars/param, {v['opt_bpc']:.3f}")
        print(f"slope {sc['opt_slope']:.2f}")


if __name__ == '__main__':
    main()
