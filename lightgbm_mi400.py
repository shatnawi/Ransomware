from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / 'results_lightgbm400'
METHOD = 'LightGBM_mi400'
PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=15, max_depth=5, min_child_samples=20, reg_lambda=1.0, class_weight=None, n_jobs=1, deterministic=True, force_col_wise=True, verbosity=-1)
LOG = logging.getLogger('lightgbm_mi400')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def dump(path, obj):

    def convert(value):
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, 'tolist'):
            return value.tolist()
        if hasattr(value, 'item'):
            return value.item()
        raise TypeError(type(value).__name__)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False) + '\n')
    tmp.replace(path)

def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')

def save_csv(frame, path):
    frame.to_csv(path, index=False, float_format='%.17g')

def case_specs():
    result = []
    for fold in range(5):
        result.append(dict(case=f'outer{fold}', scope='fullcv', outer_fold=fold, held_family=None, seed=42, baseline=ROOT / 'results_matched_riss' / 'fullcv' / f'outer{fold}' / 'baselines'))
    for seed in (42, 43, 44):
        name = f'random_s{seed}_k50_mixed'
        result.append(dict(case=name, scope='matched', outer_fold=None, held_family=None, seed=seed, baseline=ROOT / 'results_matched_riss' / 'matched' / name))
    for held in range(1, 12):
        name = f'family{held:02d}_s42_k50_mixed'
        result.append(dict(case=name, scope='matched', outer_fold=None, held_family=held, seed=42, baseline=ROOT / 'results_matched_riss' / 'matched' / name))
    for spec in result:
        spec['source_manifest'] = spec['baseline'] / 'split_manifest.csv'
        spec['source_selected_features'] = spec['baseline'] / 'selected_features.csv'
        if spec['scope'] == 'matched':
            spec['original_manifest'] = ROOT / 'results' / 'fold_artifacts' / spec['case'] / 'split_manifest.csv'
    return result

def metric(y, pred, score):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=bool)
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tp = int(((y == 1) & pred).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(n=len(y), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn + tp) / len(y), balanced_accuracy=(recall + 1 - fpr) / 2, precision=tp / (tp + fp) if tp + fp else 0.0, recall=recall, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, fpr=fpr, auc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None)

def independent_check(y, pred, score, recorded):
    actual = dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)), recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)), auc=float(roc_auc_score(y, score)))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    actual.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n=len(y), fpr=float(fp / (fp + tn)))
    assert all((abs(actual[k] - recorded[k]) < 1e-12 for k in actual)), (actual, recorded)

def preflight(spec, X, y, family, meta, names, groups):
    folder = OUT / spec['scope'] / spec['case']
    folder.mkdir(parents=True)
    source = spec['source_manifest']
    split = inherited.manifest_split(source, meta, groups)
    if spec['scope'] == 'matched':
        assert sha(source) == sha(spec['original_manifest'])
    shutil.copyfile(source, folder / 'split_manifest.csv')
    frame = read_csv(source)
    ididx = {int(value): i for i, value in enumerate(meta.ID)}
    expected = meta.iloc[[ididx[int(value)] for value in frame.ID]].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[meta.columns].reset_index(drop=True), expected, check_dtype=False)
    group_sets = [set(groups[ix]) for ix in split]
    assert not any((group_sets[a] & group_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))))
    if spec['held_family'] is not None:
        assert all((not np.any(family[ix] == spec['held_family']) for ix in split[:2]))
        assert int(np.sum(family[split[2]] == spec['held_family'])) == int(np.sum(family == spec['held_family']))
    tr = split[0]
    started = time.perf_counter()
    mi = inherited.binary_mi(X[tr], y[tr])
    variable = np.flatnonzero(np.ptp(X[tr], axis=0) > 0)
    order = variable[np.lexsort((variable, -mi[variable]))]
    selected = order[:400]
    assert len(selected) == 400
    old = read_csv(spec['source_selected_features'])
    old = old[old.representation == 'mi400'].sort_values('rank')
    assert np.array_equal(selected, old.predictor_index_zero_based.to_numpy())
    assert list(np.asarray(names)[selected]) == old.name.to_list()
    assert np.allclose(mi[selected], old.mi_nats.to_numpy(), rtol=0, atol=1e-15)
    checked = np.unique(np.r_[selected, np.arange(min(10, X.shape[1]))])
    assert all((abs(mi[j] - mutual_info_score(X[tr, j], y[tr])) < 1e-12 for j in checked))
    selected_frame = pd.DataFrame(dict(representation='mi400', rank=np.arange(1, 401), predictor_index_zero_based=selected, source_csv_column_one_based=selected + 4, name=np.asarray(names)[selected], mi_nats=mi[selected]))
    save_csv(selected_frame, folder / 'selected_features.csv')
    expected_params = LGBMClassifier(**PARAMS, random_state=spec['seed']).get_params()
    inherited_params = json.loads((spec['baseline'] / 'config.json').read_text())['LightGBM_mi100']['parameters']
    assert expected_params == inherited_params, 'Inherited settings must match exactly except representation'
    check = dict(case=spec['case'], scope=spec['scope'], seed=spec['seed'], held_family=spec['held_family'], manifest_sha256=sha(folder / 'split_manifest.csv'), source_manifest_sha256=sha(source), exact_saved_manifest_bytes=True, all_metadata_equal=True, group_disjoint=True, partition_counts={part: dict(n=len(ix), benign=int((y[ix] == 0).sum()), ransomware=int(y[ix].sum()), groups=len(set(groups[ix]))) for part, ix in zip(('train', 'validation', 'test'), split)}, selected_features_equal_existing_LR_MI400=True, selected_raw_feature_indices=selected, selected_features_sha256=sha(folder / 'selected_features.csv'), source_selected_features_sha256=sha(spec['source_selected_features']), all_mi_scores_float64_sha256=hashlib.sha256(mi.tobytes()).hexdigest(), mi_crosschecked_features=len(checked), inherited_parameters_identical=True, ranking_seconds=time.perf_counter() - started, verified_at=now())
    dump(folder / 'prefit_verification.json', check)
    return dict(spec=spec, folder=folder, split=split, selected=selected, prefit=check)

def fit_case(work, X, y, family, meta, groups):
    spec = work['spec']
    folder = work['folder']
    tr, va, te = work['split']
    ix = work['selected']
    began = now()
    started = time.perf_counter()
    timings = []
    model = LGBMClassifier(**PARAMS, random_state=spec['seed'])
    t = time.perf_counter()
    model.fit(X[tr][:, ix], y[tr])
    timings.append(dict(stage='single_training_fit', seconds=time.perf_counter() - t))
    t = time.perf_counter()
    vs = model.predict_proba(X[va][:, ix])[:, 1]
    ts = model.predict_proba(X[te][:, ix])[:, 1]
    timings.append(dict(stage='validation_test_prediction', seconds=time.perf_counter() - t))
    threshold, cal = inherited.cutoff(y[va], vs)
    benign = vs[y[va] == 0]
    allowed = int(np.floor(0.01 * len(benign)))
    assert int(np.sum(benign > threshold)) <= allowed
    assert all((int(np.sum(benign > candidate)) > allowed for candidate in np.unique(benign) if candidate < threshold))
    dump(folder / 'thresholds.json', {METHOD: dict(default_threshold=0.5, default_operator='>=', threshold=threshold, **cal, selection='benign validation only; lowest admissible unique score')})
    dump(folder / 'config.json', {METHOD: dict(representation='mi400', parameters=model.get_params(), fit_n=len(tr), validation_used_for_fitting=False, hyperparameter_search=False, test_used_for_selection=False, fitted_at=began, actual_boosting_iterations=model.n_estimators_)})
    rows = []
    frames = {}
    for part, indices, scores in (('validation', va, vs), ('test', te, ts)):
        frame = meta.iloc[indices].reset_index(drop=True).copy()
        frame['feature_group'] = groups[indices]
        frame['score_' + METHOD] = scores
        for mode, pred in (('default', scores >= 0.5), ('val_fpr1', scores > threshold)):
            frame['pred_' + METHOD + '__' + mode] = pred.astype(int)
            common = dict(case=spec['case'], scope=spec['scope'], outer_fold=spec['outer_fold'], method=METHOD, threshold_mode=mode, partition=part, held_family=spec['held_family'], seed=spec['seed'])
            rows.append(dict(**common, task='binary_detection', **metric(y[indices], pred, scores)))
            if spec['held_family'] is not None and part == 'test':
                novel = (family[indices] == spec['held_family']).astype(int)
                known = (y[indices] == 1) & (novel == 0)
                good = y[indices] == 0
                rows.append(dict(**common, task='unknown_family_novelty', **metric(novel, pred, scores), benign_n=int(good.sum()), benign_fp=int(pred[good].sum()), benign_fpr=float(pred[good].mean()), known_ransomware_n=int(known.sum()), known_ransomware_novelty_fp=int(pred[known].sum()), known_ransomware_novelty_fpr=float(pred[known].mean()) if known.any() else None))
        filename = 'validation_scores.csv' if part == 'validation' else 'predictions.csv'
        save_csv(frame, folder / filename)
        frames[part] = read_csv(folder / filename)
    save_csv(pd.DataFrame(rows), folder / 'metrics.csv')
    save_csv(pd.DataFrame(timings), folder / 'timing.csv')
    checks = []
    saved_metrics = read_csv(folder / 'metrics.csv')
    for _, row in saved_metrics[saved_metrics.task == 'binary_detection'].iterrows():
        frame = frames[row.partition]
        independent_check(frame.Ransomware, frame['pred_' + METHOD + '__' + row.threshold_mode], frame['score_' + METHOD], row)
        if row.threshold_mode == 'val_fpr1':
            assert np.array_equal(frame['pred_' + METHOD + '__val_fpr1'], (frame['score_' + METHOD] > threshold).astype(int))
        checks.append(dict(partition=row.partition, threshold_mode=row.threshold_mode, passed=True))
    dump(folder / 'verification.json', dict(independent_saved_metric_checks=checks, empirical_fpr_ties_and_minimal_cutoff_checked=True, manifest_unchanged=sha(folder / 'split_manifest.csv') == sha(spec['source_manifest'])))
    elapsed = time.perf_counter() - started
    dump(folder / 'complete.json', dict(complete=True, case=spec['case'], scope=spec['scope'], fit_count=1, started_at=began, completed_at=now(), elapsed_seconds=elapsed, seed=spec['seed'], held_family=spec['held_family']))
    LOG.info('FIT COMPLETE %s/%s %.3fs', spec['scope'], spec['case'], elapsed)
    return (rows, dict(case=spec['case'], scope=spec['scope'], seed=spec['seed'], ranking_seconds=work['prefit']['ranking_seconds'], fit_seconds=timings[0]['seconds'], prediction_seconds=timings[1]['seconds'], elapsed_fit_and_output_seconds=elapsed))

def aggregate(works, records):
    full = pd.DataFrame(records)
    save_csv(full, OUT / 'case_metrics.csv')
    save_csv(full[full.scope == 'matched'], OUT / 'matched_metrics.csv')
    frames = []
    matches = []
    counts = []
    for work in works:
        s = work['spec']
        frame = read_csv(work['folder'] / 'predictions.csv')
        frame['case'] = s['case']
        frame['outer_fold'] = s['outer_fold']
        frame['held_family'] = s['held_family']
        frame['seed'] = s['seed']
        (frames if s['scope'] == 'fullcv' else matches).append(frame)
        for partition, values in work['prefit']['partition_counts'].items():
            counts.append(dict(case=s['case'], scope=s['scope'], outer_fold=s['outer_fold'], partition=partition, **values))
    oof = pd.concat(frames, ignore_index=True)
    assert len(oof) == 1516 and oof.ID.nunique() == 1516
    assert oof.groupby('feature_group').outer_fold.nunique().max() == 1
    assert set(oof.ID) == set(read_csv(OUT / 'data_audit' / 'retained_metadata.csv').ID)
    save_csv(oof, OUT / 'predictions.csv')
    save_csv(pd.concat(matches, ignore_index=True), OUT / 'matched_predictions.csv')
    save_csv(pd.DataFrame(counts), OUT / 'partition_counts.csv')
    pooled = []
    folds = []
    long = []
    for mode in ('default', 'val_fpr1'):
        pred = 'pred_' + METHOD + '__' + mode
        scores = oof['score_' + METHOD]
        m = metric(oof.Ransomware, oof[pred], scores)
        independent_check(oof.Ransomware, oof[pred], scores, m)
        den = 0.01 * m['recall'] + 0.99 * m['fpr']
        pooled.append(dict(method=METHOD, threshold_mode=mode, aggregation='pooled_oof', ppv_at_1pct_prevalence=0.01 * m['recall'] / den if den else None, **m))
        for fold, frame in oof.groupby('outer_fold'):
            folds.append(dict(method=METHOD, threshold_mode=mode, outer_fold=int(fold), **metric(frame.Ransomware, frame[pred], frame['score_' + METHOD])))
        temp = oof[['ID', 'Ransomware', 'Ransomware_Family', 'feature_group', 'outer_fold', 'case']].copy()
        temp['method'] = METHOD
        temp['threshold_mode'] = mode
        temp['score'] = scores
        temp['prediction'] = oof[pred]
        long.append(temp)
    pooled = pd.DataFrame(pooled)
    fold = pd.DataFrame(folds)
    save_csv(pooled, OUT / 'metrics.csv')
    dump(OUT / 'metrics.json', pooled.to_dict('records'))
    save_csv(fold, OUT / 'fold_metrics.csv')
    save_csv(pd.concat(long, ignore_index=True), OUT / 'oof_predictions_long.csv')
    measure = ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'fpr', 'auc']
    means = []
    for mode, d in fold.groupby('threshold_mode'):
        entry = dict(method=METHOD, threshold_mode=mode, folds=len(d), sd_ddof=1)
        for col in measure:
            entry[col + '_mean'] = float(d[col].mean())
            entry[col + '_sd'] = float(d[col].std(ddof=1))
        means.append(entry)
    save_csv(pd.DataFrame(means), OUT / 'fold_mean_sd.csv')
    fam = full[(full.partition == 'test') & (full.task == 'unknown_family_novelty')].copy()
    save_csv(fam, OUT / 'per_family_metrics.csv')
    summary = []
    family_predictions = pd.concat([read_csv(w['folder'] / 'predictions.csv').assign(case=w['spec']['case']) for w in works if w['spec']['held_family'] is not None], ignore_index=True)
    good_trials = family_predictions[family_predictions.Ransomware == 0]
    for mode, d in fam.groupby('threshold_mode'):
        assert len(d) == 11 and int((d.tp + d.fn).sum()) == 582
        summary.append(dict(method=METHOD, threshold_mode=mode, families=len(d), held_family_sample_trials=int((d.tp + d.fn).sum()), macro_unknown_recall=float(d.recall.mean()), pooled_unknown_recall=float(d.tp.sum() / (d.tp + d.fn).sum()), macro_benign_fpr=float(d.benign_fpr.mean()), pooled_benign_fpr_sample_trials=float(d.benign_fp.sum() / d.benign_n.sum()), repeated_benign_negative_trials=int(d.benign_n.sum()), benign_false_positive_trials=int(d.benign_fp.sum()), unique_benign_identities_in_family_trials=int(good_trials.ID.nunique()), macro_known_ransomware_novelty_fpr=float(d.known_ransomware_novelty_fpr.mean()), pooled_known_ransomware_novelty_fpr_sample_trials=float(d.known_ransomware_novelty_fp.sum() / d.known_ransomware_n.sum()), repeated_known_ransomware_negative_trials=int(d.known_ransomware_n.sum())))
    save_csv(pd.DataFrame(summary), OUT / 'family_summary.csv')
    first = read_csv(OUT / 'fullcv' / 'outer0' / 'predictions.csv')
    duplicate = read_csv(OUT / 'matched' / 'random_s42_k50_mixed' / 'predictions.csv')
    assert np.array_equal(first.ID, duplicate.ID)
    assert np.array_equal(first['score_' + METHOD], duplicate['score_' + METHOD])
    dump(OUT / 'verification.json', dict(complete=True, fits=19, fullcv_folds=5, matched_cases=14, pooled_oof_identities=1516, every_retained_identity_tested_once=True, no_behavior_group_crosses_outer_test_folds=True, all_inner_partitions_group_disjoint=True, all_19_selected_feature_orders_equal_existing_LR_MI400=True, all_saved_manifest_bytes_equal=True, outer0_matches_original_seed42_manifest=sha(OUT / 'fullcv' / 'outer0' / 'split_manifest.csv') == sha(ROOT / 'results' / 'fold_artifacts' / 'random_s42_k50_mixed' / 'split_manifest.csv'), duplicate_seed42_fits_exact_score_equality=True, independent_metric_recomputation=True))
    return (pooled, pd.DataFrame(means), pd.DataFrame(summary))

def markdown_table(frame, cols):
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for _, row in frame.iterrows():
        lines.append('| ' + ' | '.join((format(row[col], '.10g') if isinstance(row[col], float) else str(row[col]) for col in cols)) + ' |')
    return '\n'.join(lines)

def run():
    global np, pd, LGBMClassifier, inherited, roc_auc_score, mutual_info_score
    global accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    import pandas as pd
    import matched_riss as inherited
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score, mutual_info_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(OUT / 'run.log')])
    specs = case_specs()
    dump(OUT / 'progress.json', dict(stage='protocol_frozen', fits_completed=0, at=now()))
    X, y, family, meta, names = inherited.core.load_riss(ROOT / 'data' / 'riss', OUT / 'data_audit')
    assert np.all((X == 0) | (X == 1)), 'Abort rather than discretize'
    groups = inherited.core.behavior_groups(X)
    dump(OUT / 'binary_feature_verification.json', dict(all_predictors_binary=True, shape=list(X.shape), groups=len(np.unique(groups)), conflicting_label_groups=int((pd.DataFrame(dict(group=groups, y=y)).groupby('group').y.nunique() > 1).sum())))
    works = []
    records = []
    runtimes = []
    with threadpool_limits(limits=1):
        for index, spec in enumerate(specs, 1):
            works.append(preflight(spec, X, y, family, meta, names, groups))
            dump(OUT / 'progress.json', dict(stage='preflight', cases_verified=index, fits_completed=0, last_case=spec['case'], at=now(), elapsed_seconds=time.perf_counter() - started))
            LOG.info('PREFLIGHT %d/19 %s/%s', index, spec['scope'], spec['case'])
        dump(OUT / 'preflight_complete.json', dict(all_cases_verified_before_first_fit=True, cases=19, at=now()))
        for index, work in enumerate(works, 1):
            rows, runtime = fit_case(work, X, y, family, meta, groups)
            records.extend(rows)
            runtimes.append(runtime)
            save_csv(pd.DataFrame(runtimes), OUT / 'runtime.csv')
            dump(OUT / 'progress.json', dict(stage='fits', fits_completed=index, last_case=work['spec']['case'], at=now(), elapsed_seconds=time.perf_counter() - started))
    pooled, means, fam = aggregate(works, records)
    elapsed = time.perf_counter() - started
    status = dict(complete=True, fits=19, fullcv_folds=5, matched_cases=14, pooled_oof_n=1516, all_existing_protected_artifacts_unchanged=True, elapsed_seconds=elapsed, completed_at=now())
    dump(OUT / 'run_status.json', status)
    dump(OUT / 'progress.json', dict(stage='complete', **status))
    print(pooled.to_csv(index=False, float_format='%.17g'))
    print(fam.to_csv(index=False, float_format='%.17g'))

def cli():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    OUT = args.outdir.expanduser().resolve()
    forbidden = [ROOT / 'data'] + [p for p in ROOT.glob('results*') if p.is_dir() and p.resolve() != OUT]
    if OUT == ROOT or OUT in ROOT.parents or any((OUT == p.resolve() or p.resolve() in OUT.parents for p in forbidden)):
        parser.error('Refusing source/data/existing-results output path. Choose a fresh directory.')
    if OUT.exists() and (not OUT.is_dir() or any(OUT.iterdir())):
        parser.error('Output is nonempty. Refusing overwrite. Choose a fresh --outdir.')
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        run()
    except Exception as exc:
        dump(OUT / 'failure.json', dict(at=now(), type=type(exc).__name__, error=str(exc)))
        raise
if __name__ == '__main__':
    cli()
