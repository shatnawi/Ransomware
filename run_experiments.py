from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import chi2
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, balanced_accuracy_score
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
LOG = logging.getLogger('reference_experiments')
FAMILIES = {0: 'Goodware', 1: 'Critroni', 2: 'CryptLocker', 3: 'CryptoWall', 4: 'KOLLAH', 5: 'Kovter', 6: 'Locker', 7: 'MATSNU', 8: 'PGPCODER', 9: 'Reveton', 10: 'TeslaCrypt', 11: 'Trojan-Ransom'}
PROCESS = psutil.Process()

def dump_json(path, obj):

    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False) + '\n')

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

def load_riss(data_dir, outdir):
    d, out = (Path(data_dir), Path(outdir))
    out.mkdir(parents=True, exist_ok=True)
    LOG.info('Loading safe feature CSV: %s', d / 'RansomwareData.csv')
    data = pd.read_csv(d / 'RansomwareData.csv', header=None, dtype=np.float32)
    assert data.shape == (1524, 30970), data.shape
    ids = pd.read_csv(d / 'IDS.txt', sep=';')
    assert ids.ID.is_unique and data[0].is_unique
    ids = ids.set_index('ID').loc[data[0].astype(int)].reset_index()
    assert np.array_equal(ids.ID.to_numpy(), data[0].to_numpy())
    assert np.array_equal(ids.Ransomware.to_numpy(), data[1].to_numpy())
    assert np.array_equal(ids.Ransomware_Family.to_numpy(), data[2].to_numpy())
    ordered = ids.sort_values('ID', kind='stable')
    seen_sha, seen_md5, retained, discard = ({}, {}, [], [])
    for row in ordered.to_dict('records'):
        duplicate_of = seen_sha.get(row['SHA1'], seen_md5.get(row['MD5']))
        if duplicate_of is not None:
            row['duplicate_of_ID'] = duplicate_of
            discard.append(row)
        else:
            retained.append(row['ID'])
            seen_sha[row['SHA1']] = row['ID']
            seen_md5[row['MD5']] = row['ID']
    discarded = pd.DataFrame(discard)
    assert len(discarded) == 8 and (discarded.Ransomware == 0).all()
    discarded.to_csv(out / 'discarded_duplicate_ids.csv', index=False)
    keep = ids.ID.isin(retained).to_numpy()
    meta = ids.loc[keep].reset_index(drop=True)
    X = np.ascontiguousarray(data.loc[keep, data.columns[3:]].to_numpy(dtype=np.float32))
    y = meta.Ransomware.to_numpy(dtype=int)
    family = meta.Ransomware_Family.to_numpy(dtype=int)
    assert len(meta) == 1516 and y.sum() == 582 and ((y == 0).sum() == 934)
    assert np.isfinite(X).all() and X.min() >= 0
    assert np.array_equal(y, (family > 0).astype(int))
    names = []
    for expected, line in enumerate((d / 'VariableNames.txt').read_text().splitlines(), 1):
        index, name = line.split(';', 1)
        assert int(index) == expected
        names.append(name)
    assert len(names) == data.shape[1]
    meta.to_csv(out / 'retained_metadata.csv', index=False)
    del data
    LOG.info('Verified %d retained rows: benign=%d ransomware=%d predictors=%d', len(y), (y == 0).sum(), y.sum(), X.shape[1])
    return (X, y, family, meta, names[3:])

def behavior_groups(X):
    return np.array([hashlib.sha256(memoryview(np.ascontiguousarray(row))).hexdigest() for row in X])

def make_split(y, family, groups, seed, held_family=None):
    all_idx = np.arange(len(y))
    if held_family is None:
        candidate = all_idx
        forced_test = np.array([], dtype=int)
    else:
        unknown_groups = np.unique(groups[family == held_family])
        forced_mask = np.isin(groups, unknown_groups)
        forced_test = all_idx[forced_mask]
        candidate = all_idx[~forced_mask]
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trv_local, te_local = next(sg.split(candidate, y[candidate], groups[candidate]))
    trv = candidate[trv_local]
    test = np.sort(np.r_[candidate[te_local], forced_test])
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1000)
    tr_local, va_local = next(inner.split(trv, y[trv], groups[trv]))
    train, val = (trv[tr_local], trv[va_local])
    assert not set(groups[train]) & set(groups[val])
    assert not set(groups[train]) & set(groups[test])
    assert not set(groups[val]) & set(groups[test])
    assert len(np.unique(np.r_[train, val, test])) == len(y)
    if held_family is not None:
        assert not (family[train] == held_family).any()
        assert not (family[val] == held_family).any()
    return (train, val, test)

class TrainPreprocessor:

    def fit(self, X, y, k):
        self.variable = np.flatnonzero(np.ptp(X, axis=0) > 0)
        scores, pvals = chi2(X[:, self.variable], y)
        scores = np.nan_to_num(scores, nan=0.0, posinf=np.finfo(float).max)
        order = np.lexsort((self.variable, -scores))[:min(k, len(scores))]
        self.selected = self.variable[order]
        self.scores, self.pvalues = (scores[order], pvals[order])
        self.scaler = MinMaxScaler(clip=False).fit(X[:, self.selected])
        return self

    def transform(self, X):
        return self.scaler.transform(X[:, self.selected]).astype(np.float32)

class ReconstructionNet(nn.Module):

    def __init__(self, k, vae=True):
        super().__init__()
        self.vae = vae
        self.encoder = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mu = nn.Linear(32, 32)
        self.logvar = nn.Linear(32, 32) if vae else None
        self.decoder = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, k), nn.Sigmoid())

    def forward(self, x, stochastic=False):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h) if self.vae else torch.zeros_like(mu)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.vae and stochastic else mu
        return (self.decoder(z), mu, logvar)

def reconstruction_loss(model, x, stochastic):
    recon, mu, logvar = model(x, stochastic=stochastic)
    mse = ((recon - x) ** 2).mean()
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
    return mse + (0.001 * kl if model.vae else 0.0)

def train_reconstruction(Xtr, Xval, seed, vae=True):
    set_seed(seed)
    model = ReconstructionNet(Xtr.shape[1], vae=vae)
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    xt, xv = (torch.from_numpy(Xtr), torch.from_numpy(Xval))
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, patience, history = (float('inf'), None, 0, [])
    for epoch in range(1, 81):
        model.train()
        permutation = torch.randperm(len(xt), generator=generator)
        train_sum = 0.0
        for batch in permutation.split(64):
            optim.zero_grad(set_to_none=True)
            loss = reconstruction_loss(model, xt[batch], stochastic=vae)
            loss.backward()
            optim.step()
            train_sum += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            torch.manual_seed(seed + 9999)
            val_loss = float(reconstruction_loss(model, xv, stochastic=vae))
        history.append({'epoch': epoch, 'train_loss': train_sum / len(xt), 'validation_loss': val_loss})
        if val_loss < best_loss - 1e-05:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch == 1 or epoch % 20 == 0:
            LOG.info('%s epoch=%d train=%.6g val=%.6g', 'VAE' if vae else 'AE', epoch, history[-1]['train_loss'], val_loss)
        if patience >= 10:
            break
    model.load_state_dict(best_state)
    model.eval()
    return (model, history)

def reconstruction_scores(model, X):
    with torch.no_grad():
        xt = torch.from_numpy(X)
        recon, _, _ = model(xt, stochastic=False)
        return ((recon - xt) ** 2).mean(dim=1).numpy().astype(float)

def metric_record(y, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'n': len(y), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp), 'accuracy': accuracy_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0), 'f1': f1_score(y, pred, zero_division=0), 'fpr': float(fp / (fp + tn)) if fp + tn else None, 'auc': float(roc_auc_score(y, score)) if score is not None and len(np.unique(y)) == 2 else None}

def wilson(success, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = success / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(center - half), float(center + half)]

def run_fold(X, y, family, metadata, feature_names, groups, outdir, seed, k, held_family=None, extra_baselines=True, population='mixed', cache=True, split_override=None):
    tag = f'{('random' if held_family is None else 'family%02d' % held_family)}_s{seed}_k{k}_{population}'
    folder = Path(outdir) / 'fold_artifacts' / tag
    if cache and (folder / 'complete.json').exists():
        LOG.info('Reusing completed fold %s', tag)
        return json.loads((folder / 'complete.json').read_text())
    folder.mkdir(parents=True, exist_ok=True)
    LOG.info('START %s', tag)
    set_seed(seed)
    started = time.perf_counter()
    if split_override is None:
        train, val, test = make_split(y, family, groups, seed, held_family)
    else:
        supplied = split_override(y, family, groups, seed, held_family) if callable(split_override) else split_override
        train, val, test = [np.asarray(idx, dtype=int) for idx in supplied]
        joined = np.r_[train, val, test]
        assert len(joined) == len(y) and np.array_equal(np.sort(joined), np.arange(len(y)))
        assert not set(groups[train]) & set(groups[val])
        assert not set(groups[train]) & set(groups[test])
        assert not set(groups[val]) & set(groups[test])
        if held_family is not None:
            assert not (family[train] == held_family).any() and (not (family[val] == held_family).any())
    parts = {'train': train, 'validation': val, 'test': test}
    manifest = pd.concat([metadata.iloc[idx].assign(partition=name, feature_group=groups[idx]) for name, idx in parts.items()], ignore_index=True)
    manifest.to_csv(folder / 'split_manifest.csv', index=False)
    split_counts = {part: {'n': len(idx), 'benign': int((y[idx] == 0).sum()), 'ransomware': int(y[idx].sum()), 'unknown_family': int((family[idx] == held_family).sum()) if held_family else 0} for part, idx in parts.items()}
    records, runtimes = ([], [])

    def timing(stage, seconds, batch_size=None):
        runtimes.append({'fold': tag, 'stage': stage, 'seconds': seconds, 'batch_size': batch_size, 'process_rss_bytes': PROCESS.memory_info().rss})
    t = time.perf_counter()
    pre = TrainPreprocessor().fit(X[train], y[train], k)
    timing('preprocessing_fit', time.perf_counter() - t, len(train))
    t = time.perf_counter()
    xtr, xv, xt = [pre.transform(X[idx]) for idx in [train, val, test]]
    timing('preprocessing_transform_all_splits', time.perf_counter() - t, len(y))
    selected = pd.DataFrame({'rank': np.arange(1, len(pre.selected) + 1), 'predictor_index_zero_based': pre.selected, 'source_csv_column_one_based': pre.selected + 4, 'name': [feature_names[i] for i in pre.selected], 'chi2': pre.scores, 'p_value': pre.pvalues})
    selected.to_csv(folder / 'selected_features.csv', index=False)
    val_scores, test_scores, models = ({}, {}, {})
    model_configs = {'DT': DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, class_weight='balanced', random_state=seed), 'RF': RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features='sqrt', class_weight='balanced_subsample', n_jobs=1, random_state=seed), 'SVM': SVC(C=1, gamma='scale', kernel='rbf', probability=True, class_weight='balanced', random_state=seed), 'LR': LogisticRegression(C=1, max_iter=2000, class_weight='balanced', random_state=seed)}
    for name, model in model_configs.items():
        t = time.perf_counter()
        model.fit(xtr, y[train])
        timing(name + '_train', time.perf_counter() - t, len(train))
        t = time.perf_counter()
        val_scores[name] = model.predict_proba(xv)[:, 1]
        test_scores[name] = model.predict_proba(xt)[:, 1]
        timing(name + '_predict_val_test', time.perf_counter() - t, len(val) + len(test))
        models[name] = model
    classifier_names = list(models)
    names = ['DT', 'RF', 'SVM']
    weights = np.array([f1_score(y[val], val_scores[name] >= 0.5, zero_division=0) for name in names])
    weights = weights / weights.sum() if weights.sum() else np.repeat(1 / len(names), len(names))
    for scores in [val_scores, test_scores]:
        matrix = np.column_stack([scores[name] for name in names])
        scores['Ensemble_equal'] = matrix.mean(axis=1)
        scores['Ensemble_F1'] = matrix @ weights
    mask_train = np.ones(len(train), dtype=bool) if population == 'mixed' else y[train] == int(population == 'ransomware')
    mask_val = np.ones(len(val), dtype=bool) if population == 'mixed' else y[val] == int(population == 'ransomware')
    reconstruction_models, histories = ({}, {})
    thresholds = {}
    for name, vae in [('VAE', True)] + ([('AE', False)] if extra_baselines else []):
        t = time.perf_counter()
        model, history = train_reconstruction(xtr[mask_train], xv[mask_val], seed, vae)
        timing(name + '_train', time.perf_counter() - t, int(mask_train.sum()))
        t = time.perf_counter()
        val_scores[name] = reconstruction_scores(model, xv)
        test_scores[name] = reconstruction_scores(model, xt)
        timing(name + '_predict_val_test', time.perf_counter() - t, len(val) + len(test))
        calibration = val_scores[name][mask_val]
        thresholds[name + '_mean3std'] = float(calibration.mean() + 3 * calibration.std(ddof=1))
        thresholds[name + '_q95'] = float(np.quantile(calibration, 0.95))
        reconstruction_models[name] = model
        histories[name] = history
    if extra_baselines:
        model = IsolationForest(n_estimators=200, contamination='auto', n_jobs=1, random_state=seed)
        t = time.perf_counter()
        model.fit(xtr)
        timing('IF_train', time.perf_counter() - t, len(train))
        t = time.perf_counter()
        val_scores['IF'] = -model.score_samples(xv)
        test_scores['IF'] = -model.score_samples(xt)
        timing('IF_predict_val_test', time.perf_counter() - t, len(val) + len(test))
        thresholds['IF_q95'] = float(np.quantile(val_scores['IF'], 0.95))
        models['IF'] = model
    t = time.perf_counter()
    batch = pre.transform(X[test])
    transform_elapsed = time.perf_counter() - t
    t = time.perf_counter()
    batch_scores = {name: model.predict_proba(batch)[:, 1] for name, model in models.items() if name != 'IF'}
    for name, model in reconstruction_models.items():
        batch_scores[name] = reconstruction_scores(model, batch)
    if 'IF' in models:
        batch_scores['IF'] = -models['IF'].score_samples(batch)
    bp = np.column_stack([batch_scores[name] for name in names]) @ weights
    _ = (bp >= 0.5) | (batch_scores['VAE'] > thresholds['VAE_mean3std'])
    model_elapsed = time.perf_counter() - t
    timing('batch_models_only', model_elapsed, len(test))
    timing('batch_transform_plus_all_branches', transform_elapsed + model_elapsed, len(test))
    predictions, score_for_auc = ({}, {})
    for name in classifier_names + ['Ensemble_equal', 'Ensemble_F1']:
        predictions[name] = test_scores[name] >= 0.5
        score_for_auc[name] = test_scores[name]
    for method, threshold in thresholds.items():
        base = method.split('_')[0]
        predictions[method] = test_scores[base] > threshold
        score_for_auc[method] = test_scores[base]
    ensemble_pred = predictions['Ensemble_F1']
    for suffix in ['mean3std', 'q95']:
        predictions['FullFusion_' + suffix] = ensemble_pred | predictions['VAE_' + suffix]
        score_for_auc['FullFusion_' + suffix] = None
    for name, pred in predictions.items():
        common = {'fold': tag, 'seed': seed, 'k': k, 'held_family': held_family, 'held_family_name': FAMILIES.get(held_family, str(held_family)) if held_family else None, 'population': population, 'method': name}
        records.append({**common, 'task': 'binary_detection', **metric_record(y[test], pred, score_for_auc[name])})
        if held_family is not None:
            novelty = (family[test] == held_family).astype(int)
            rec = {**common, 'task': 'unknown_family_novelty', **metric_record(novelty, pred, score_for_auc[name])}
            for label, mask in [('benign_fpr', y[test] == 0), ('known_ransomware_novelty_fpr', (y[test] == 1) & (novelty == 0))]:
                rec[label] = float(pred[mask].mean()) if mask.any() else None
            low, high = wilson(int(pred[novelty == 1].sum()), int(novelty.sum()))
            rec['unknown_recall_wilson_low'], rec['unknown_recall_wilson_high'] = (low, high)
            records.append(rec)
    scored = metadata.iloc[test].copy().reset_index(drop=True)
    scored['feature_group'] = groups[test]
    scored['unknown_family'] = family[test] == held_family if held_family is not None else False
    for name, value in test_scores.items():
        scored['score_' + name] = value
    for name, value in predictions.items():
        scored['pred_' + name] = value.astype(int)
    for name, value in thresholds.items():
        scored['threshold_' + name] = value
    scored['workflow_label'] = np.where(ensemble_pred, 'malicious', np.where(predictions['VAE_mean3std'], 'suspicious', 'routine'))
    scored.to_csv(folder / 'predictions.csv', index=False, float_format='%.17g')
    validation = metadata.iloc[val].copy().reset_index(drop=True)
    for name, value in val_scores.items():
        validation['score_' + name] = value
    validation['threshold_calibration_member'] = mask_val
    validation.to_csv(folder / 'validation_scores.csv', index=False, float_format='%.17g')
    overlap = {'fold': tag, 'seed': seed, 'k': k, 'held_family': held_family, 'population': population, 'ensemble_fn': int(((y[test] == 1) & ~ensemble_pred).sum()), 'vae_rescued_malware': int(((y[test] == 1) & ~ensemble_pred & predictions['VAE_mean3std']).sum()), 'vae_added_false_alarms': int(((y[test] == 0) & ~ensemble_pred & predictions['VAE_mean3std']).sum()), 'ensemble_false_alarms': int(((y[test] == 0) & ensemble_pred).sum()), 'both_missed_malware': int(((y[test] == 1) & ~predictions['FullFusion_mean3std']).sum())}
    details = {'fold': tag, 'seed': seed, 'k': k, 'held_family': held_family, 'population': population, 'partitions': split_counts, 'actual_selected_features': len(pre.selected), 'nonconstant_train_features': len(pre.variable), 'ensemble_weights': dict(zip(names, weights)), 'thresholds': thresholds, 'neural_epochs': {name: len(h) for name, h in histories.items()}, 'reconstruction_training_n': int(mask_train.sum()), 'threshold_calibration_n': int(mask_val.sum()), 'extra_baselines': extra_baselines, 'elapsed_seconds': time.perf_counter() - started}
    timing('fold_total', details['elapsed_seconds'], len(test))
    dump_json(folder / 'details.json', details)
    dump_json(folder / 'training_history.json', histories)
    pd.DataFrame(records).to_csv(folder / 'metrics.csv', index=False, float_format='%.17g')
    pd.DataFrame(runtimes).to_csv(folder / 'runtime.csv', index=False, float_format='%.17g')
    if seed == 42 and held_family is None and (k == 50) and (population == 'mixed'):
        import joblib
        joblib.dump({'preprocessor': pre, 'models': models, 'weights': weights, 'ensemble_names': names, 'thresholds': thresholds, 'feature_names': feature_names}, folder / 'fitted_models.joblib')
        for name, model in reconstruction_models.items():
            torch.save({'state_dict': model.state_dict(), 'k': len(pre.selected), 'vae': model.vae}, folder / (name + '.pt'))
    summary = {'details': details, 'metrics': records, 'runtime': runtimes, 'overlap': overlap}
    dump_json(folder / 'complete.json', summary)
    LOG.info('DONE %s %.2fs partitions=%s fusion_F1=%.4f', tag, details['elapsed_seconds'], {p: c['n'] for p, c in split_counts.items()}, next((r['f1'] for r in records if r['method'] == 'FullFusion_mean3std' and r['task'] == 'binary_detection')))
    return summary

def aggregate_results(outdir):
    out = Path(outdir)
    summaries = [json.loads(p.read_text()) for p in sorted((out / 'fold_artifacts').glob('*/complete.json'))]
    if not summaries:
        return
    metrics = pd.DataFrame([r for s in summaries for r in s['metrics']])
    metrics.to_csv(out / 'metrics.csv', index=False, float_format='%.17g')
    dump_json(out / 'metrics.json', [r for s in summaries for r in s['metrics']])
    pd.DataFrame([r for s in summaries for r in s['runtime']]).to_csv(out / 'runtime.csv', index=False, float_format='%.17g')
    pd.DataFrame([s['overlap'] for s in summaries]).to_csv(out / 'case_error_overlap.csv', index=False)
    folds = []
    for s in summaries:
        d = s['details']
        for part, counts in d['partitions'].items():
            folds.append({**{key: d[key] for key in ['fold', 'seed', 'k', 'held_family', 'population']}, 'partition': part, **counts})
    pd.DataFrame(folds).to_csv(out / 'folds.csv', index=False)
    for filename in ['predictions.csv', 'selected_features.csv']:
        frames = []
        for s in summaries:
            fold = s['details']['fold']
            frame = pd.read_csv(out / 'fold_artifacts' / fold / filename)
            frame.insert(0, 'fold', fold)
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(out / filename, index=False, float_format='%.17g')
    family = metrics[(metrics.task == 'unknown_family_novelty') & (metrics.population == 'mixed')]
    if len(family):
        rows = []
        for (seed, method), df in family.groupby(['seed', 'method']):
            tp, fn = (df.tp.sum(), df.fn.sum())
            rows.append({'seed': seed, 'method': method, 'families': len(df), 'unknown_sample_trials': int(tp + fn), 'unknown_detected': int(tp), 'macro_unknown_sensitivity': df.recall.mean(), 'pooled_unknown_sensitivity': tp / (tp + fn)})
        pd.DataFrame(rows).to_csv(out / 'family_summary.csv', index=False, float_format='%.17g')
        family.to_csv(out / 'per_family_metrics.csv', index=False, float_format='%.17g')
    random_primary = metrics[metrics.held_family.isna() & (metrics.k == 50) & (metrics.population == 'mixed') & (metrics.task == 'binary_detection')]
    random_primary.groupby('method')[['accuracy', 'precision', 'recall', 'f1', 'auc', 'fpr']].agg(['mean', 'std']).to_csv(out / 'random_seed_summary.csv')

def run_dataset(X, y, family, metadata, feature_names, outdir, seeds=(42, 43, 44), feature_counts=(50, 10, 15, 25), family_holdout=True, family_seeds=None, population_ablation=True, budget_minutes=12, split_override=None):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'run.log')], force=True)
    started = time.perf_counter()
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    family = np.asarray(family, dtype=int)
    assert X.ndim == 2 and len(X) == len(y) == len(family) == len(metadata)
    assert len(feature_names) == X.shape[1] and np.isfinite(X).all() and (X.min() >= 0)
    assert set(np.unique(y)) == {0, 1}
    metadata = metadata.copy().reset_index(drop=True)
    if 'ID' not in metadata:
        metadata['ID'] = np.arange(len(y))
    assert metadata.ID.is_unique
    metadata['Ransomware'] = y
    metadata['Ransomware_Family'] = family
    metadata.to_csv(out / 'retained_metadata.csv', index=False)
    groups = behavior_groups(X)
    group_df = pd.DataFrame({'group': groups, 'label': y})
    conflicting = int((group_df.groupby('group').label.nunique() > 1).sum())
    dump_json(out / 'behavior_group_summary.json', {'samples': len(y), 'unique_groups': len(np.unique(groups)), 'duplicate_vector_rows': len(y) - len(np.unique(groups)), 'conflicting_label_groups': conflicting})
    config = {'seeds': list(seeds), 'feature_counts': list(feature_counts), 'family_holdout': family_holdout, 'family_seeds_requested': family_seeds, 'population_ablation': population_ablation, 'budget_minutes': budget_minutes, 'shape': list(X.shape), 'primary_k': 50, 'ensemble_constituents': ['DT', 'RF', 'SVM'], 'LR_role': 'separate baseline only', 'external_split_override': split_override is not None, 'random_outer_folds': 5, 'inner_folds': 4, 'inner_seed_offset': 1000, 'reconstruction': {'hidden': [64, 32], 'latent': 32, 'decoder_hidden': [32, 64], 'beta': 0.001, 'batch_size': 64, 'max_epochs': 80, 'patience': 10, 'min_delta': 1e-05, 'lr': 0.001}}
    dump_json(out / 'config.json', config)
    skipped = []

    def execute(seed, k=50, held=None, extra=True, population='mixed'):
        result = run_fold(X, y, family, metadata, feature_names, groups, out, seed, k, held, extra, population, split_override=split_override)
        aggregate_results(out)
        return result
    primary_seed = list(seeds)[0]
    execute(primary_seed)
    family_ids = sorted((int(f) for f in np.unique(family[y == 1]) if f != 0))
    completed_family_seeds = []
    if family_holdout:
        for held in family_ids:
            execute(primary_seed, held=held)
        completed_family_seeds.append(primary_seed)
    for seed in list(seeds)[1:]:
        execute(seed)
    requested_family_seeds = list(family_seeds) if family_seeds is not None else list(seeds)[1:]
    if family_holdout:
        for seed in requested_family_seeds:
            if seed == primary_seed:
                continue
            if time.perf_counter() - started > min(8, budget_minutes - 2) * 60:
                skipped.append(f'additional family panel seed {seed}: optional runtime cutoff')
                continue
            for held in family_ids:
                if time.perf_counter() - started > (budget_minutes - 1) * 60:
                    skipped.append(f'family {held} seed {seed}: optional runtime cutoff')
                    continue
                execute(seed, held=held)
            completed_family_seeds.append(seed)
    for k in feature_counts:
        if k == 50:
            continue
        if time.perf_counter() - started > budget_minutes * 60:
            skipped.append(f'feature count {k}: optional runtime cutoff')
            continue
        execute(primary_seed, k=k, extra=False)
    if population_ablation:
        for population in ['benign', 'ransomware']:
            if time.perf_counter() - started > budget_minutes * 60:
                skipped.append(f'population {population}: optional runtime cutoff')
                continue
            execute(primary_seed, extra=False, population=population)
    aggregate_results(out)
    status = {'complete': True, 'elapsed_seconds': time.perf_counter() - started, 'primary_seeds': list(seeds), 'family_seeds_started': completed_family_seeds, 'skipped_optional_trials': skipped, 'completed_folds': len(list((out / 'fold_artifacts').glob('*/complete.json')))}
    dump_json(out / 'run_status.json', status)
    LOG.info('ALL COMPLETE %.1fs folds=%d skipped=%s', status['elapsed_seconds'], status['completed_folds'], skipped)
    return pd.read_csv(out / 'metrics.csv')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default=str(Path(__file__).parent / 'data' / 'riss'))
    p.add_argument('--outdir', default=str(Path(__file__).parent / 'results'))
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--feature-counts', nargs='+', type=int, default=[50, 10, 15, 25])
    p.add_argument('--no-family-holdout', action='store_true')
    p.add_argument('--family-seeds', nargs='*', type=int, default=None)
    p.add_argument('--no-population-ablation', action='store_true')
    p.add_argument('--budget-minutes', type=float, default=12)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    X, y, family, metadata, names = load_riss(args.data_dir, args.outdir)
    run_dataset(X, y, family, metadata, names, args.outdir, args.seeds, args.feature_counts, not args.no_family_holdout, args.family_seeds, not args.no_population_ablation, args.budget_minutes)
if __name__ == '__main__':
    main()
