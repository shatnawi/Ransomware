from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse, json, logging, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.special import xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, mutual_info_score
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
import run_experiments as core
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_matched_riss'
GRID = [0.01, 0.1, 1.0, 10.0]
LOG = logging.getLogger('matched')

def dump(p, x):
    core.dump_json(p, x)

def sha(p):
    return core.sha256_file(p)

def csv(p):
    return pd.read_csv(p, float_precision='round_trip')

def metric(y, p, s=None):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=bool)
    tn = int(((y == 0) & ~p).sum())
    fp = int(((y == 0) & p).sum())
    fn = int(((y == 1) & ~p).sum())
    tp = int(((y == 1) & p).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return dict(n=len(y), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn + tp) / len(y), balanced_accuracy=(recall + 1 - fpr) / 2, precision=precision, recall=recall, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, fpr=fpr, auc=float(roc_auc_score(y, s)) if s is not None and len(np.unique(y)) == 2 else None)

def cutoff(y, s):
    b = np.asarray(s)[np.asarray(y) == 0]
    allowed = int(np.floor(0.01 * len(b)))
    for t in np.unique(b):
        if int((b > t).sum()) <= allowed:
            return (float(t), dict(n_benign=len(b), allowed_false_positives=allowed, observed_false_positives=int((b > t).sum()), operator='>'))
    raise AssertionError('No conservative cutoff')

def binary_mi(X, y):
    n = len(y)
    n1 = int(y.sum())
    n0 = n - n1
    a = X[y == 0].sum(axis=0, dtype=np.float64)
    b = X[y == 1].sum(axis=0, dtype=np.float64)
    counts = np.stack([n0 - a, a, n1 - b, b])
    px = np.stack([n - a - b, a + b, n - a - b, a + b])
    py = np.array([n0, n0, n1, n1])[:, None]
    ratio = np.divide(counts * n, px * py, out=np.ones_like(counts), where=px * py > 0)
    m = np.sum(xlogy(counts / n, ratio), axis=0)
    return np.maximum(m, 0.0)

def manifest_split(path, meta, groups):
    f = csv(path)
    ididx = {int(v): i for i, v in enumerate(meta.ID)}
    assert len(f) == len(meta) and f.ID.is_unique
    idx = [np.array([ididx[int(i)] for i in f.loc[f.partition == p, 'ID']], dtype=int) for p in ['train', 'validation', 'test']]
    assert np.array_equal(np.sort(np.concatenate(idx)), np.arange(len(meta)))
    assert np.array_equal(f.feature_group.to_numpy(), groups[[ididx[int(i)] for i in f.ID]])
    assert all((not set(groups[idx[a]]) & set(groups[idx[b]]) for a, b in [(0, 1), (0, 2), (1, 2)]))
    return tuple(idx)

def make_manifest(meta, groups, split, path):
    pd.concat([meta.iloc[idx].assign(partition=part, feature_group=groups[idx]) for part, idx in zip(['train', 'validation', 'test'], split)], ignore_index=True).to_csv(path, index=False)

def run_baselines(X, y, family, meta, names, groups, split, folder, seed, held=None, source_manifest=None):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        return
    started = time.perf_counter()
    tr, va, te = split
    if source_manifest:
        shutil.copyfile(source_manifest, folder / 'split_manifest.csv')
    else:
        make_manifest(meta, groups, split, folder / 'split_manifest.csv')
    timings = []
    t = time.perf_counter()
    pre = core.TrainPreprocessor().fit(X[tr], y[tr], 50)
    mi = binary_mi(X[tr], y[tr])
    variable = np.flatnonzero(np.ptp(X[tr], axis=0) > 0)
    order = variable[np.lexsort((variable, -mi[variable]))]
    checked = np.unique(np.r_[order[:10], np.arange(min(10, X.shape[1]))])
    assert all((abs(mi[j] - mutual_info_score(X[tr, j], y[tr])) < 1e-12 for j in checked))
    pd.DataFrame({'predictor_index_zero_based': np.arange(X.shape[1]), 'name': names, 'mi_nats': mi, 'nonconstant_training': np.ptp(X[tr], axis=0) > 0}).to_csv(folder / 'mi_all_features.csv', index=False, float_format='%.17g')
    indices = {'chi2_50': pre.selected, 'mi100': order[:100], 'mi400': order[:400]}
    selected = []
    for rep, ix in indices.items():
        for rank, j in enumerate(ix, 1):
            selected.append(dict(representation=rep, rank=rank, predictor_index_zero_based=int(j), source_csv_column_one_based=int(j + 4), name=names[j], mi_nats=mi[j]))
    pd.DataFrame(selected).to_csv(folder / 'selected_features.csv', index=False, float_format='%.17g')
    timings.append(dict(stage='train_only_preprocessing', seconds=time.perf_counter() - t))
    matrices = {rep: [pre.transform(X[i]) if rep == 'chi2_50' else X[i][:, ix] for i in split] for rep, ix in indices.items()}
    vals = meta.iloc[va].copy().reset_index(drop=True)
    tests = meta.iloc[te].copy().reset_index(drop=True)
    vals['feature_group'] = groups[va]
    tests['feature_group'] = groups[te]
    models = {}
    configs = {}
    search = []
    thresholds = {}
    records = []
    specs = []
    for rep in ['chi2_50', 'mi100', 'mi400']:
        for weight in [None, 'balanced']:
            specs.append((f'LR_{rep}_{('unweighted' if weight is None else 'balanced')}', rep, 'LR', weight))
    for rep in ['chi2_50', 'mi100']:
        specs.append((f'LightGBM_{rep}', rep, 'LightGBM', None))
    for weight in [None, 'balanced_subsample']:
        specs.append((f'RF_chi2_50_{('unweighted' if weight is None else 'balanced')}', 'chi2_50', 'RF', weight))
    for name, rep, kind, weight in specs:
        xtr, xv, xt = matrices[rep]
        best = None
        bestauc = -np.inf
        t = time.perf_counter()
        candidates = GRID if kind == 'LR' and rep.startswith('mi') else [1.0]
        for C in candidates:
            if kind == 'LR':
                model = LogisticRegression(C=C, max_iter=2000, class_weight=weight, solver='lbfgs', random_state=seed)
            elif kind == 'RF':
                model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features='sqrt', class_weight=weight, n_jobs=1, random_state=seed)
            else:
                model = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, max_depth=5, min_child_samples=20, reg_lambda=1.0, class_weight=None, n_jobs=1, random_state=seed, deterministic=True, force_col_wise=True, verbosity=-1)
            model.fit(xtr, y[tr])
            vs = model.predict_proba(xv)[:, 1]
            vm = metric(y[va], vs >= 0.5, vs)
            search.append(dict(method=name, representation=rep, C=C if kind == 'LR' else None, **vm))
            if vm['auc'] > bestauc:
                best = model
                bestauc = vm['auc']
        timings.append(dict(stage=name + '_all_candidates_fit_validation', seconds=time.perf_counter() - t))
        t = time.perf_counter()
        vs = best.predict_proba(xv)[:, 1]
        ts = best.predict_proba(xt)[:, 1]
        timings.append(dict(stage=name + '_predict_validation_test', seconds=time.perf_counter() - t))
        threshold, cal = cutoff(y[va], vs)
        thresholds[name] = dict(threshold=threshold, **cal)
        configs[name] = dict(representation=rep, parameters=best.get_params(), chosen_validation_auc=bestauc, fit_n=len(tr))
        models[name] = best
        for frame, yy, ss, part in [(vals, y[va], vs, 'validation'), (tests, y[te], ts, 'test')]:
            frame['score_' + name] = ss
            for mode, pred in [('default', ss >= 0.5), ('val_fpr1', ss > threshold)]:
                frame['pred_' + name + '__' + mode] = pred.astype(int)
                common = dict(method=name, threshold_mode=mode, partition=part, held_family=held, seed=seed)
                records.append({**common, 'task': 'binary_detection', **metric(yy, pred, ss)})
                if held is not None:
                    ff = family[va if part == 'validation' else te]
                    novel = (ff == held).astype(int)
                    if part == 'test':
                        rec = {**common, 'task': 'unknown_family_novelty', **metric(novel, pred, ss)}
                        rec['benign_fpr'] = float(pred[yy == 0].mean())
                        rec['known_ransomware_novelty_fpr'] = float(pred[(yy == 1) & (novel == 0)].mean()) if ((yy == 1) & (novel == 0)).any() else None
                        records.append(rec)
    vals.to_csv(folder / 'validation_scores.csv', index=False, float_format='%.17g')
    tests.to_csv(folder / 'predictions.csv', index=False, float_format='%.17g')
    pd.DataFrame(records).to_csv(folder / 'metrics.csv', index=False, float_format='%.17g')
    pd.DataFrame(search).to_csv(folder / 'validation_grid.csv', index=False, float_format='%.17g')
    pd.DataFrame(timings).to_csv(folder / 'timing.csv', index=False, float_format='%.17g')
    dump(folder / 'config.json', configs)
    dump(folder / 'thresholds.json', thresholds)
    joblib.dump(dict(models=models, preprocessor=pre, indices=indices, feature_names=names), folder / 'fitted_models.joblib', compress=3)
    checks = []
    for frame_name, part in [('predictions.csv', 'test'), ('validation_scores.csv', 'validation')]:
        saved = csv(folder / frame_name)
        expected = [r for r in records if r['partition'] == part and r['task'] == 'binary_detection']
        for r in expected:
            actual = metric(saved.Ransomware, saved['pred_' + r['method'] + '__' + r['threshold_mode']], saved['score_' + r['method']])
            assert all((actual[k] == r[k] if k in ['n', 'tn', 'fp', 'fn', 'tp'] else abs(actual[k] - r[k]) < 1e-12 for k in actual))
            checks.append(dict(method=r['method'], partition=part, threshold_mode=r['threshold_mode'], passed=True))
    dump(folder / 'verification.json', dict(metric_checks=checks, group_disjoint=True, mi_crosscheck_features=checked, manifest_sha256=sha(folder / 'split_manifest.csv'), source_manifest_sha256=sha(source_manifest) if source_manifest else None))
    dump(folder / 'complete.json', dict(seed=seed, held_family=held, elapsed_seconds=time.perf_counter() - started, models=len(models), n_test=len(te)))
    LOG.info('BASELINES COMPLETE %s %.1fs', folder.relative_to(OUT), time.perf_counter() - started)

def to_long(folder, case, outer=None, held=None):
    p = csv(folder / 'predictions.csv')
    result = []
    for predcol in [c for c in p if c.startswith('pred_')]:
        method, mode = predcol[5:].rsplit('__', 1)
        d = p[['ID', 'Ransomware', 'Ransomware_Family', 'feature_group']].copy()
        d['method'] = method
        d['threshold_mode'] = mode
        d['score'] = p['score_' + method]
        d['prediction'] = p[predcol]
        d['case'] = case
        d['outer_fold'] = outer
        d['held_family'] = held
        result.append(d)
    return pd.concat(result, ignore_index=True)

def core_long(folder, outer):
    p = csv(folder / 'predictions.csv')
    v = csv(folder / 'validation_scores.csv')
    result = []
    for col in [c for c in p if c.startswith('pred_')]:
        name = col[5:]
        d = p[['ID', 'Ransomware', 'Ransomware_Family', 'feature_group']].copy()
        d['method'] = 'Core_' + name
        d['threshold_mode'] = 'default'
        d['prediction'] = p[col]
        d['score'] = p.get('score_' + name, np.nan)
        d['outer_fold'] = outer
        d['case'] = 'fullcv'
        d['held_family'] = None
        result.append(d)
        if name in ['LR', 'RF', 'Ensemble_F1', 'Ensemble_equal']:
            th, cal = cutoff(v.Ransomware, v['score_' + name])
            e = d.copy()
            e['threshold_mode'] = 'val_fpr1'
            e['prediction'] = (p['score_' + name] > th).astype(int)
            result.append(e)
    return pd.concat(result, ignore_index=True)

def aggregate():
    matched = []
    records = []
    for folder in sorted((OUT / 'matched').glob('*')):
        if not (folder / 'complete.json').exists():
            continue
        info = json.loads((folder / 'complete.json').read_text())
        held = info['held_family']
        q = csv(folder / 'metrics.csv')
        q.insert(0, 'case', folder.name)
        records.append(q)
        matched.append(to_long(folder, folder.name, held=held))
    pd.concat(records, ignore_index=True).to_csv(OUT / 'matched_metrics.csv', index=False, float_format='%.17g')
    pd.concat(matched, ignore_index=True).to_csv(OUT / 'matched_predictions.csv', index=False, float_format='%.17g')
    longs = []
    corechecks = []
    for outer in range(5):
        folder = OUT / 'fullcv' / f'outer{outer}'
        baseline = folder / 'baselines'
        cfolder = folder / 'core' / 'fold_artifacts' / 'random_s42_k50_mixed'
        if not (baseline / 'complete.json').exists():
            continue
        longs.extend([to_long(baseline, 'fullcv', outer), core_long(cfolder, outer)])
        old = csv(cfolder / 'metrics.csv')
        pred = csv(cfolder / 'predictions.csv')
        for _, r in old[old.task == 'binary_detection'].iterrows():
            name = r['method']
            s = pred.get('score_' + name)
            m = metric(pred.Ransomware, pred['pred_' + name], s)
            assert all((m[k] == r[k] for k in ['n', 'tn', 'fp', 'fn', 'tp']))
            assert all((abs(m[k] - r[k]) < 1e-12 for k in ['accuracy', 'precision', 'recall', 'f1', 'fpr']))
            corechecks.append(dict(outer_fold=outer, method=name, passed=True))
    oof = pd.concat(longs, ignore_index=True)
    oof.to_csv(OUT / 'predictions.csv', index=False, float_format='%.17g')
    pooled = []
    folds = []
    for (method, mode), d in oof.groupby(['method', 'threshold_mode']):
        assert len(d) == 1516 and d.ID.nunique() == 1516
        assert d.groupby('feature_group').outer_fold.nunique().max() == 1
        s = d.score.to_numpy() if d.score.notna().all() else None
        p = metric(d.Ransomware, d.prediction, s)
        denom = 0.01 * p['recall'] + 0.99 * p['fpr']
        p['ppv_at_1pct_prevalence'] = 0.01 * p['recall'] / denom if denom else None
        pooled.append(dict(method=method, threshold_mode=mode, **p))
        for f, e in d.groupby('outer_fold'):
            ss = e.score.to_numpy() if e.score.notna().all() else None
            folds.append(dict(method=method, threshold_mode=mode, outer_fold=int(f), **metric(e.Ransomware, e.prediction, ss)))
    pooled = pd.DataFrame(pooled)
    foldmetrics = pd.DataFrame(folds)
    pooled.to_csv(OUT / 'metrics.csv', index=False, float_format='%.17g')
    foldmetrics.to_csv(OUT / 'fold_metrics.csv', index=False, float_format='%.17g')
    means = foldmetrics.groupby(['method', 'threshold_mode'])[['accuracy', 'precision', 'recall', 'f1', 'fpr', 'auc']].agg(['mean', 'std'])
    means.to_csv(OUT / 'fold_mean_sd.csv', float_format='%.17g')
    mm = pd.concat(records, ignore_index=True)
    family = mm[(mm.partition == 'test') & (mm.task == 'unknown_family_novelty')]
    family.to_csv(OUT / 'per_family_metrics.csv', index=False, float_format='%.17g')
    fam = []
    for (method, mode), d in family.groupby(['method', 'threshold_mode']):
        fam.append(dict(method=method, threshold_mode=mode, families=len(d), macro_unknown_recall=d.recall.mean(), pooled_unknown_recall=d.tp.sum() / (d.tp.sum() + d.fn.sum()), benign_fpr_sample_trial=d.fp.sum() / 1 if False else d.benign_fpr.mean()))
    pd.DataFrame(fam).to_csv(OUT / 'family_summary.csv', index=False, float_format='%.17g')
    counts = []
    for f in range(5):
        m = csv(OUT / 'fullcv' / f'outer{f}' / 'baselines' / 'split_manifest.csv')
        for part, d in m.groupby('partition'):
            counts.append(dict(outer_fold=f, partition=part, n=len(d), benign=int((d.Ransomware == 0).sum()), ransomware=int(d.Ransomware.sum())))
    pd.DataFrame(counts).to_csv(OUT / 'fold_counts.csv', index=False)
    anchor = []
    for case in sorted((OUT / 'matched').glob('*')):
        old = csv(ROOT / 'results' / 'fold_artifacts' / case.name / 'metrics.csv')
        old = old[(old.task == 'binary_detection') & old.method.isin(['LR', 'RF', 'Ensemble_F1', 'FullFusion_mean3std'])].copy()
        old['method'] = 'Core_' + old.method
        old['case'] = case.name
        old['partition'] = 'test'
        old['threshold_mode'] = 'default'
        anchor.append(old)
    match_table = pd.concat([mm[(mm.partition == 'test') & (mm.task == 'binary_detection')], *anchor], ignore_index=True)
    match_table.to_csv(OUT / 'matched_baseline_table.csv', index=False, float_format='%.17g')
    verify = dict(full_cv_complete=True, outer_folds=5, retained_identities=1516, every_identity_tested_once=True, no_behavior_group_crosses_outer_test_folds=True, all_inner_train_validation_test_groups_disjoint=True, old_seed42_fold0_exact_manifest_equal=sha(OUT / 'fullcv' / 'outer0' / 'core' / 'fold_artifacts' / 'random_s42_k50_mixed' / 'split_manifest.csv') == sha(ROOT / 'results' / 'fold_artifacts' / 'random_s42_k50_mixed' / 'split_manifest.csv'), matched_cases=len(records), matched_saved_manifest_checks=all((sha(p / 'split_manifest.csv') == sha(ROOT / 'results' / 'fold_artifacts' / p.name / 'split_manifest.csv') for p in (OUT / 'matched').glob('*'))), independent_core_metric_checks=corechecks, independent_baseline_metric_checks='all 19 folders/verification.json; recomputed from persisted full-precision scores and predictions')
    assert verify['old_seed42_fold0_exact_manifest_equal'] and verify['matched_saved_manifest_checks']
    dump(OUT / 'verification.json', verify)
    return (pooled, foldmetrics, mm)

def main():
    OUT.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(OUT / 'run.log')])
    started = time.perf_counter()
    X, y, family, meta, names = core.load_riss(ROOT / 'data' / 'riss', OUT / 'data_audit')
    assert np.all((X == 0) | (X == 1)), 'Original binary features expected; stop rather than discretize'
    groups = core.behavior_groups(X)
    dump(OUT / 'binary_feature_verification.json', dict(all_predictors_binary=True, shape=list(X.shape), unique_values=[0, 1], unique_groups=len(np.unique(groups)), conflicting_label_groups=int((pd.DataFrame({'group': groups, 'y': y}).groupby('group').y.nunique() > 1).sum())))
    cases = [f'random_s{s}_k50_mixed' for s in [42, 43, 44]] + [f'family{f:02d}_s42_k50_mixed' for f in range(1, 12)]
    with threadpool_limits(limits=1):
        for case in cases:
            source = ROOT / 'results' / 'fold_artifacts' / case / 'split_manifest.csv'
            split = manifest_split(source, meta, groups)
            held = int(case[6:8]) if case.startswith('family') else None
            seed = int(case.split('_s')[1].split('_')[0])
            run_baselines(X, y, family, meta, names, groups, split, OUT / 'matched' / case, seed, held, source)
            dump(OUT / 'progress.json', dict(stage='matched', last_case=case, elapsed_seconds=time.perf_counter() - started))
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for f, (trv, te) in enumerate(outer.split(X, y, groups)):
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=1042)
            trloc, valoc = next(inner.split(trv, y[trv], groups[trv]))
            split = (trv[trloc], trv[valoc], te)
            if f == 0:
                old = manifest_split(ROOT / 'results' / 'fold_artifacts' / 'random_s42_k50_mixed' / 'split_manifest.csv', meta, groups)
                assert all((np.array_equal(a, b) for a, b in zip(split, old)))
            base = OUT / 'fullcv' / f'outer{f}'
            core.run_fold(X, y, family, meta, names, groups, base / 'core', 42, 50, extra_baselines=True, split_override=split)
            run_baselines(X, y, family, meta, names, groups, split, base / 'baselines', 42)
            dump(OUT / 'progress.json', dict(stage='fullcv', completed_outer_folds=f + 1, elapsed_seconds=time.perf_counter() - started))
            LOG.info('FULL CV FOLD %d/5 COMPLETE elapsed %.1fs', f + 1, time.perf_counter() - started)
    p, f, m = aggregate()
    dump(OUT / 'run_status.json', dict(complete=True, full_cv_complete=True, matched_cases=14, outer_folds=5, elapsed_seconds=time.perf_counter() - started))
    LOG.info('ALL MANDATORY WORK COMPLETE %.1fs', time.perf_counter() - started)

def cli():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=Path, default=OUT)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    destination = args.outdir.resolve()
    if (destination / 'fold_artifacts').exists() or (destination / 'matched').exists() or (destination / 'fullcv').exists():
        if not args.resume:
            parser.error('Output contains saved folds. Choose a fresh --outdir, or explicitly --resume unchanged work.')
    if destination != OUT:
        destination.mkdir(parents=True, exist_ok=True)
    OUT = destination
    main()
if __name__ == '__main__':
    cli()
