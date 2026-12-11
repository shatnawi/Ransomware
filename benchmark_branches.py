from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
import torch
import run_experiments as core
setattr(sys.modules['__main__'], 'TrainPreprocessor', core.TrainPreprocessor)
BASE = Path(__file__).resolve().parent
NAMES = ['DT', 'RF', 'SVM']
PROCESS = psutil.Process()

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def dump(path, value):

    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + '\n')

def process_snapshot():
    rows = []
    for p in psutil.process_iter(['pid', 'ppid', 'name', 'cmdline', 'cpu_times', 'create_time']):
        try:
            d = p.info
            args = d['cmdline'] or []
            if p.pid != os.getpid() and ('python' in (d['name'] or '').lower() or any(('run_experiments.py' in a or 'run_mlran.py' in a for a in args))):
                cpu = d.pop('cpu_times')
                d['lifetime_cpu_seconds'] = float(cpu.user + cpu.system) if cpu else None
                d['cmdline'] = args
                rows.append(d)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return rows

def system_snapshot():
    cpu = subprocess.run(['lscpu'], capture_output=True, text=True, check=False).stdout
    cgroup = {}
    for key in ['cpu.max', 'cpu.stat', 'cpuset.cpus.effective', 'memory.max']:
        p = Path('/sys/fs/cgroup') / key
        if p.exists():
            cgroup[key] = p.read_text().strip()
    return {'utc': utc_now(), 'load_average': os.getloadavg(), 'known_python_processes': process_snapshot(), 'lscpu': cpu, 'cgroup': cgroup, 'process_rss_bytes': PROCESS.memory_info().rss}

def paired_analysis(pred, fold, stats_path, out, resamples, seed):
    y = pred.Ransomware.to_numpy(dtype=int)
    ens = pred.pred_Ensemble_F1.to_numpy(dtype=int)
    fusion = pred.pred_FullFusion_mean3std.to_numpy(dtype=int)
    vae = pred.pred_VAE_mean3std.to_numpy(dtype=int)
    assert np.array_equal(fusion, ens | vae)
    codes, labels = pd.factorize(pred.feature_group, sort=True)
    g = len(labels)
    assert g > 1
    row_counts = np.column_stack([np.ones(len(y), dtype=int), ens == y, fusion == y, (ens == 1) & (y == 1), (ens == 1) & (y == 0), (ens == 0) & (y == 1), (fusion == 1) & (y == 1), (fusion == 1) & (y == 0), (fusion == 0) & (y == 1)]).astype(np.int64)
    grouped = np.zeros((g, row_counts.shape[1]), dtype=np.int64)
    np.add.at(grouped, codes, row_counts)
    rng = np.random.default_rng(seed)
    delta_acc = np.empty(resamples)
    delta_f1 = np.empty(resamples)
    replicate_n = np.empty(resamples, dtype=int)
    for i in range(resamples):
        counts = grouped[rng.integers(0, g, size=g)].sum(axis=0)
        n, ec, fc, etp, efp, efn, ftp, ffp, ffn = counts
        replicate_n[i] = n
        delta_acc[i] = (fc - ec) / n
        ed = 2 * etp + efp + efn
        fd = 2 * ftp + ffp + ffn
        delta_f1[i] = (2 * ftp / fd if fd else 0.0) - (2 * etp / ed if ed else 0.0)
    e_acc, f_acc = (accuracy_score(y, ens), accuracy_score(y, fusion))
    e_f1, f_f1 = (f1_score(y, ens, zero_division=0), f1_score(y, fusion, zero_division=0))
    metrics = pd.read_csv(fold / 'metrics.csv')
    agreement = {}
    for method, acc, f1 in [('Ensemble_F1', e_acc, e_f1), ('FullFusion_mean3std', f_acc, f_f1)]:
        match = metrics[(metrics.method == method) & (metrics.task == 'binary_detection')]
        assert len(match) == 1
        np.testing.assert_allclose([acc, f1], match[['accuracy', 'f1']].iloc[0].to_numpy(float), atol=1e-14, rtol=0)
        agreement[method] = True
    sizes = np.bincount(codes)
    stats = {'created_utc': utc_now(), 'fold': fold.name, 'predictions_file': str(fold / 'predictions.csv'), 'predictions_sha256': digest(fold / 'predictions.csv'), 'comparison': 'FullFusion_mean3std minus Ensemble_F1', 'rows': len(y), 'benign_rows': int((y == 0).sum()), 'ransomware_rows': int(y.sum()), 'behavior_groups': g, 'groups_with_multiple_rows': int((sizes > 1).sum()), 'maximum_group_size': int(sizes.max()), 'group_size_distribution': {str(k): int(v) for k, v in pd.Series(sizes).value_counts().sort_index().items()}, 'groups_with_multiple_families': int((pred.groupby('feature_group').Ransomware_Family.nunique() > 1).sum()), 'groups_with_conflicting_binary_labels': int((pred.groupby('feature_group').Ransomware.nunique() > 1).sum()), 'method': 'Paired nonparametric percentile bootstrap of exact predictor-vector behavior groups', 'resampling_unit': 'Exact full float32 predictor-vector SHA256 group (feature_group), not ransomware family', 'sampling': '', 'resamples': resamples, 'rng': 'numpy.random.default_rng (PCG64)', 'seed': seed, 'confidence_level': 0.95, 'percentiles': [2.5, 97.5], 'quantile_method': 'linear', 'Ensemble_F1': {'accuracy': e_acc, 'f1': e_f1, 'confusion_matrix_tn_fp_fn_tp': confusion_matrix(y, ens, labels=[0, 1]).ravel()}, 'FullFusion_mean3std': {'accuracy': f_acc, 'f1': f_f1, 'confusion_matrix_tn_fp_fn_tp': confusion_matrix(y, fusion, labels=[0, 1]).ravel()}, 'accuracy_difference': float(f_acc - e_acc), 'accuracy_difference_95_percentile_ci': np.percentile(delta_acc, [2.5, 97.5], method='linear'), 'accuracy_difference_percentage_points': float(100 * (f_acc - e_acc)), 'accuracy_difference_95_ci_percentage_points': np.percentile(delta_acc, [2.5, 97.5], method='linear') * 100, 'f1_difference': float(f_f1 - e_f1), 'f1_difference_95_percentile_ci': np.percentile(delta_f1, [2.5, 97.5], method='linear'), 'replicate_row_count_min_max': [int(replicate_n.min()), int(replicate_n.max())], 'saved_metric_agreement': agreement, 'overlap': {'ensemble_false_negatives': int(((y == 1) & (ens == 0)).sum()), 'vae_rescued_malware': int(((y == 1) & (ens == 0) & (vae == 1)).sum()), 'vae_added_false_alarms': int(((y == 0) & (ens == 0) & (vae == 1)).sum()), 'ensemble_false_alarms': int(((y == 0) & (ens == 1)).sum()), 'both_missed_malware': int(((y == 1) & (fusion == 0)).sum()), 'both_correct_rows': int(((ens == y) & (fusion == y)).sum()), 'ensemble_only_correct_rows': int(((ens == y) & (fusion != y)).sum()), 'fusion_only_correct_rows': int(((ens != y) & (fusion == y)).sum()), 'both_incorrect_rows': int(((ens != y) & (fusion != y)).sum()), 'prediction_disagreements': int((ens != fusion).sum())}, 'interpretation': ''}
    dump(stats_path, stats)
    pd.DataFrame({'replicate': np.arange(1, resamples + 1), 'rows': replicate_n, 'accuracy_difference': delta_acc, 'f1_difference': delta_f1}).to_csv(out / 'bootstrap_replicates.csv', index=False, float_format='%.17g')
    return stats

def load_inputs(fold, data_csv, pred):
    bundle = joblib.load(fold / 'fitted_models.joblib')
    pre = bundle['preprocessor']
    names = bundle.get('ensemble_names', NAMES)
    assert list(names) == NAMES, f'Unexpected fusion classifiers: {names}'
    weights = np.asarray(bundle['weights'], dtype=float)
    assert weights.shape == (3,) and np.isclose(weights.sum(), 1.0)
    models = {name: bundle['models'][name] for name in NAMES}
    for model in models.values():
        if 'n_jobs' in model.get_params():
            model.set_params(n_jobs=1)
    selected = pd.read_csv(fold / 'selected_features.csv').sort_values('rank')
    indexes = selected.predictor_index_zero_based.to_numpy(dtype=int)
    np.testing.assert_array_equal(indexes, pre.selected)
    columns = selected.source_csv_column_one_based.to_numpy(dtype=int) - 1
    np.testing.assert_array_equal(columns, indexes + 3)
    frame = pd.read_csv(data_csv, header=None, usecols=[0, *columns.tolist()], dtype=np.float32)
    assert frame[0].is_unique
    frame.index = frame[0].astype(int)
    wanted = pred.ID.to_numpy(dtype=int)
    assert len(np.unique(wanted)) == len(wanted)
    raw = np.ascontiguousarray(frame.loc[wanted, columns].to_numpy(dtype=np.float32))
    assert raw.shape == (len(pred), len(columns)) and np.isfinite(raw).all()
    checkpoint = torch.load(fold / 'VAE.pt', map_location='cpu', weights_only=True)
    assert checkpoint['k'] == len(columns) and checkpoint['vae'] is True
    vae = core.ReconstructionNet(len(columns), vae=True)
    vae.load_state_dict(checkpoint['state_dict'])
    vae.eval()
    threshold = float(bundle['thresholds']['VAE_mean3std'])
    np.testing.assert_allclose(pred.threshold_VAE_mean3std, threshold, atol=1e-15, rtol=0)
    manifest = pd.read_csv(fold / 'split_manifest.csv')
    test = manifest[manifest.partition == 'test'].set_index('ID').loc[wanted]
    np.testing.assert_array_equal(test.feature_group.to_numpy(), pred.feature_group.to_numpy())
    np.testing.assert_array_equal(test.Ransomware.to_numpy(), pred.Ransomware.to_numpy())
    return (raw, pre, models, weights, vae, threshold, selected)

def check_result(a, b, label, exact_predictions=True):
    checks = {}
    for name in ['DT', 'RF', 'SVM', 'VAE', 'Ensemble_F1']:
        lhs, rhs = (a['scores'][name], b['scores'][name])
        np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07, err_msg=f'{label}: {name}')
        checks[name] = float(np.max(np.abs(lhs - rhs)))
    for name in ['DT', 'RF', 'SVM', 'VAE_mean3std', 'Ensemble_F1', 'FullFusion_mean3std']:
        if exact_predictions:
            np.testing.assert_array_equal(a['predictions'][name], b['predictions'][name], err_msg=f'{label}: {name}')
    return {'score_max_abs_difference': checks, 'all_binary_predictions_identical': True, 'score_tolerance_rtol': 1e-06, 'score_tolerance_atol': 1e-07}

def benchmark(raw, pre, models, weights, vae, threshold, pred, args, out, env):

    def run_branch(name, x):
        if name == 'VAE':
            return core.reconstruction_scores(vae, x)
        return models[name].predict_proba(x)[:, 1]

    def pipeline(x_raw, pool=None):
        x = pre.scaler.transform(x_raw).astype(np.float32)
        if pool is None:
            scores = {name: run_branch(name, x) for name in [*NAMES, 'VAE']}
        else:
            futures = {name: pool.submit(run_branch, name, x) for name in [*NAMES, 'VAE']}
            scores = {name: future.result() for name, future in futures.items()}
        scores['Ensemble_F1'] = np.column_stack([scores[n] for n in NAMES]) @ weights
        binary = {name: scores[name] >= 0.5 for name in NAMES}
        binary['Ensemble_F1'] = scores['Ensemble_F1'] >= 0.5
        binary['VAE_mean3std'] = scores['VAE'] > threshold
        binary['FullFusion_mean3std'] = binary['Ensemble_F1'] | binary['VAE_mean3std']
        return {'scores': scores, 'predictions': binary}
    saved = {'scores': {n: pred['score_' + n].to_numpy() for n in [*NAMES, 'VAE', 'Ensemble_F1']}, 'predictions': {n: pred['pred_' + n].to_numpy(dtype=bool) for n in [*NAMES, 'VAE_mean3std', 'Ensemble_F1', 'FullFusion_mean3std']}}
    full = pipeline(raw)
    validation = {'saved_full_test': check_result(full, saved, 'full-test inference versus saved predictions'), 'batch_comparisons': {}}
    batches = sorted(set([n for n in args.batch_sizes if 1 <= n <= len(raw)] + [len(raw)]))
    samples, rows = ([], [])
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix='fusion_branch') as pool:
        barrier = threading.Barrier(5)
        [pool.submit(lambda: (barrier.wait(), threading.get_ident())[1]) for _ in range(4)]
        barrier.wait()
        assert len(set(env['persistent_pool_worker_thread_ids'])) == 4
        for n in batches:
            x = raw[:n]
            checks = check_result(pipeline(x), pipeline(x, pool), f'sequential versus parallel batch {n}')
            checks['versus_saved_rows'] = check_result(pipeline(x), {'scores': {k: v[:n] for k, v in saved['scores'].items()}, 'predictions': {k: v[:n] for k, v in saved['predictions'].items()}}, f'batch {n} versus saved rows')
            validation['batch_comparisons'][str(n)] = checks
            for _ in range(args.warmups):
                pipeline(x)
                pipeline(x, pool)
            durations = {'sequential': [], 'parallel_4_threads': []}
            rss = {'sequential': [], 'parallel_4_threads': []}
            for rep in range(args.repetitions):
                order = ['sequential', 'parallel_4_threads'] if rep % 2 == 0 else ['parallel_4_threads', 'sequential']
                for position, mode in enumerate(order):
                    begin = time.perf_counter()
                    result = pipeline(x, None if mode == 'sequential' else pool)
                    elapsed = time.perf_counter() - begin
                    resident = PROCESS.memory_info().rss
                    check_result(result, {'scores': {k: v[:n] for k, v in saved['scores'].items()}, 'predictions': {k: v[:n] for k, v in saved['predictions'].items()}}, f'{mode} batch {n} repetition {rep}')
                    durations[mode].append(elapsed)
                    rss[mode].append(resident)
                    samples.append({'batch_size': n, 'repetition': rep + 1, 'position_in_pair': position + 1, 'mode': mode, 'elapsed_seconds': elapsed, 'total_batch_ms': elapsed * 1000, 'process_rss_bytes_after_call': resident})
            med_s = float(np.median(durations['sequential']))
            med_p = float(np.median(durations['parallel_4_threads']))
            speedup = med_s / med_p
            for mode in durations:
                median = float(np.median(durations[mode]))
                p95 = float(np.percentile(durations[mode], 95))
                rows.append({'batch_size': n, 'mode': mode, 'branch_workers': 1 if mode == 'sequential' else 4, 'warmup_repetitions': args.warmups, 'timed_repetitions': args.repetitions, 'median_total_batch_ms': median * 1000, 'p95_total_batch_ms': p95 * 1000, 'median_ms_per_sample': median * 1000 / n, 'p95_ms_per_sample': p95 * 1000 / n, 'median_throughput_samples_per_second': n / median, 'p95_latency_equivalent_throughput_samples_per_second': n / p95, 'speedup_sequential_over_parallel': speedup, 'parallel_latency_change_percent': (med_p / med_s - 1) * 100, 'median_process_rss_bytes': float(np.median(rss[mode])), 'maximum_sampled_process_rss_bytes': max(rss[mode])})
            print(f'batch={n}: sequential={med_s * 1000:.6f} ms, parallel={med_p * 1000:.6f} ms, speedup={speedup:.4f}x', flush=True)
    pd.DataFrame(samples).to_csv(out / 'timings_raw.csv', index=False, float_format='%.17g')
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'benchmark.csv', index=False, float_format='%.17g')
    dump(out / 'validation.json', validation)
    return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=Path, default=BASE / 'results/fold_artifacts/random_s42_k50_mixed')
    parser.add_argument('--data-csv', type=Path, default=BASE / 'data/riss/RansomwareData.csv')
    parser.add_argument('--out', type=Path, default=BASE / 'results_parallel')
    parser.add_argument('--stats', type=Path, default=BASE / 'paired_stats.json')
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 16, 64, 256])
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--repetitions', type=int, default=30)
    parser.add_argument('--bootstrap-resamples', type=int, default=5000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261208)
    parser.add_argument('--paired-only', action='store_true')
    args = parser.parse_args()
    assert args.warmups >= 0 and args.repetitions > 0 and (args.bootstrap_resamples > 0)
    args.out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(args.fold / 'predictions.csv', float_precision='round_trip')
    stats = paired_analysis(pred, args.fold, args.stats, args.out, args.bootstrap_resamples, args.bootstrap_seed)
    if args.paired_only:
        print(json.dumps({'accuracy_difference': stats['accuracy_difference'], 'accuracy_difference_ci': stats['accuracy_difference_95_percentile_ci'].tolist(), 'f1_difference': stats['f1_difference']}, indent=2))
        return
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    env = {}
    with threadpool_limits(limits=1):
        raw, pre, models, weights, vae, threshold, selected = load_inputs(args.fold, args.data_csv, pred)
        benchmark(raw, pre, models, weights, vae, threshold, pred, args, args.out, env)
    print(f'Wrote {args.out} and {args.stats}', flush=True)
if __name__ == '__main__':
    main()
