import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
OUT = Path(__file__).resolve().parent
DRAWS = 5000
SEED = 20261209

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def measurements(c):
    tn, fp, fn, tp = (c[..., 0], c[..., 1], c[..., 2], c[..., 3])
    safe = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    return {'f1': safe(2 * tp, 2 * tp + fp + fn), 'recall': safe(tp, tp + fn), 'fpr': safe(fp, fp + tn), 'precision': safe(tp, tp + fp), 'accuracy': safe(tp + tn, tn + fp + fn + tp)}

def main():
    start = time.perf_counter()
    p = pd.read_csv(OUT / 'predictions.csv')
    a = p[(p.method == 'Core_Ensemble_F1') & (p.threshold_mode == 'default')].copy().sort_values('ID')
    b = p[(p.method == 'Core_FullFusion_mean3std') & (p.threshold_mode == 'default')].copy().sort_values('ID')
    assert len(a) == len(b) == 1516 and a.ID.is_unique and b.ID.is_unique
    assert np.array_equal(a.ID, b.ID) and np.array_equal(a.Ransomware, b.Ransomware)
    assert np.array_equal(a.feature_group, b.feature_group)
    assert a.groupby('feature_group').outer_fold.nunique().max() == 1
    g, groupnames = pd.factorize(a.feature_group, sort=True)
    G = len(groupnames)
    y = a.Ransomware.to_numpy()
    predictions = [a.prediction.to_numpy(), b.prediction.to_numpy()]
    counts = np.zeros((G, 2, 4), dtype=np.int64)
    for model, pred in enumerate(predictions):
        for j, condition in enumerate([(y == 0) & (pred == 0), (y == 0) & (pred == 1), (y == 1) & (pred == 0), (y == 1) & (pred == 1)]):
            counts[:, model, j] = np.bincount(g, weights=condition.astype(int), minlength=G).astype(np.int64)
    observed = measurements(counts.sum(axis=0))
    rng = np.random.default_rng(SEED)
    rows = []
    for begin in range(0, DRAWS, 128):
        n = min(128, DRAWS - begin)
        selected = rng.integers(0, G, size=(n, G))
        sums = counts[selected].sum(axis=1)
        metrics = measurements(sums)
        block = {'draw': np.arange(begin + 1, begin + n + 1), 'sampled_rows': sums[:, 0].sum(axis=1)}
        for name, values in metrics.items():
            block['ensemble_' + name] = values[:, 0]
            block['fusion_' + name] = values[:, 1]
            block['delta_' + name] = values[:, 1] - values[:, 0]
        rows.append(pd.DataFrame(block))
        if begin % 1024 == 0:
            print(f'paired cluster bootstrap {begin + n}/{DRAWS}', flush=True)
    draws = pd.concat(rows, ignore_index=True)
    draws.to_csv(OUT / 'paired_group_bootstrap_draws.csv', index=False, float_format='%.17g')
    summaries = []
    for name in observed:
        delta = draws['delta_' + name].to_numpy()
        low, high = np.quantile(delta, [0.025, 0.975])
        summaries.append(dict(metric=name, ensemble_observed=float(observed[name][0]), fusion_observed=float(observed[name][1]), difference_fusion_minus_ensemble=float(observed[name][1] - observed[name][0]), bootstrap_difference_mean=float(delta.mean()), percentile_ci95_low=float(low), percentile_ci95_high=float(high), bootstrap_fraction_delta_positive=float((delta > 0).mean()), bootstrap_fraction_delta_zero=float((delta == 0).mean()), bootstrap_fraction_delta_negative=float((delta < 0).mean())))
    pd.DataFrame(summaries).to_csv(OUT / 'paired_group_bootstrap_summary.csv', index=False, float_format='%.17g')
    result = dict(retained_rows=len(a), full_vector_groups=G, elapsed_seconds=time.perf_counter() - start, prediction_file_sha256=sha(OUT / 'predictions.csv'), summary=summaries)
    dump(OUT / 'paired_group_bootstrap_summary.json', result)
    print('paired bootstrap COMPLETE', time.perf_counter() - start, flush=True)
if __name__ == '__main__':
    main()
