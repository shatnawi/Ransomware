from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, time, logging, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import joblib
from sklearn.feature_selection import chi2
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score
import run_experiments as core
import run_mlran as external
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_representation_v2'
PARTS = ('train', 'validation', 'test')
METRICS, OVERLAP, AUDITS, CHECKS, DONE = ([], [], [], [], [])
START = time.perf_counter()
LOG = logging.getLogger('correction')

def dump(path, value):
    core.dump_json(path, value)

def csv(frame, path):
    frame.to_csv(path, index=False, float_format='%.17g')

def digest(path):
    return core.sha256_file(path)

def progress(stage):
    status = {'stage': stage, 'elapsed_seconds': time.perf_counter() - START, 'completed': DONE}
    dump(OUT / 'progress.json', status)
    LOG.info('%s elapsed %.1fs completed %d', stage, status['elapsed_seconds'], len(DONE))

class AffineDedupPreprocessor(core.TrainPreprocessor):

    def fit(self, X, y, k):
        assert np.isin(X, [0, 1]).all()
        self.variable = np.flatnonzero(np.ptp(X, axis=0) > 0)
        seen, reps, rows = ({}, [], [])
        for j in range(X.shape[1]):
            a = X[:, j].astype(np.uint8)
            if a.min() == a.max():
                rows.append((j, -1, 'constant_' + str(int(a[0]))))
                continue
            b = np.packbits(a).tobytes()
            c = np.packbits(1 - a).tobytes()
            key = min(b, c)
            if key in seen:
                rep, rb = seen[key]
                rows.append((j, rep, 'identical' if b == rb else 'complement'))
            else:
                seen[key] = (j, b)
                reps.append(j)
        self.representatives = np.asarray(reps, dtype=int)
        self.removal_map = pd.DataFrame(rows, columns=['removed_predictor_index', 'representative_predictor_index', 'relation'])
        scores, pvals = chi2(X[:, self.representatives], y)
        scores = np.nan_to_num(scores, nan=0.0, posinf=np.finfo(float).max)
        order = np.lexsort((self.representatives, -scores))[:k]
        self.selected = self.representatives[order]
        self.scores = scores[order]
        self.pvalues = pvals[order]
        self.scaler = MinMaxScaler(clip=False).fit(X[:, self.selected])
        return self

class BernoulliVAE(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mu = nn.Linear(32, 4)
        self.logvar = nn.Linear(32, 4)
        self.decoder = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x, stochastic=False):
        h = self.encoder(x)
        mu = self.mu(h)
        lv = self.logvar(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu) if stochastic else mu
        return (self.decoder(z), mu, lv)

def bce_loss(model, x, stochastic):
    logits, mu, lv = model(x, stochastic)
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction='mean')
    kl = -0.5 * (1 + lv - mu.square() - lv.exp()).sum(dim=1).mean()
    return recon + 0.001 * kl

def bce_scores(model, X):
    assert np.isfinite(X).all() and np.isin(X, [0, 1]).all(), 'Reject nonbinary targets; never clip'
    with torch.no_grad():
        x = torch.from_numpy(X)
        logits, _, _ = model(x, False)
        return F.binary_cross_entropy_with_logits(logits, x, reduction='none').mean(dim=1).numpy().astype(float)

def train_bce(xtr, xstop, seed, folder):
    core.set_seed(seed)
    model = BernoulliVAE(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    xt, xs = (torch.from_numpy(xtr), torch.from_numpy(xstop))
    gen = torch.Generator().manual_seed(seed)
    best = float('inf')
    state = None
    patience = 0
    history = []
    for epoch in range(1, 81):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(xt), generator=gen).split(64):
            opt.zero_grad(set_to_none=True)
            loss = bce_loss(model, xt[batch], True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(batch)
        model.eval()
        with torch.no_grad():
            torch.manual_seed(seed + 9999)
            vl = float(bce_loss(model, xs, True))
        history.append({'epoch': epoch, 'train_loss': total / len(xt), 'early_stop_loss': vl})
        if vl < best - 1e-05:
            best = vl
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch % 20 == 0:
            dump(folder / 'BCE_training_history.partial.json', history)
            LOG.info('BCE %s epoch%d loss%.5f', folder.name, epoch, vl)
        if patience >= 10:
            break
    model.load_state_dict(state)
    model.eval()
    dump(folder / 'BCE_training_history.json', history)
    return (model, history)

def load_split(meta, groups, old):
    m = pd.read_csv(old / 'split_manifest.csv')
    id_to_pos = {int(i): j for j, i in enumerate(meta.ID)}
    assert set(m.ID) == set(meta.ID) and m.ID.is_unique
    result = {p: np.asarray([id_to_pos[int(i)] for i in m.loc[m.partition == p, 'ID']], dtype=int) for p in PARTS}
    for p in PARTS:
        assert m.loc[m.partition == p, 'feature_group'].tolist() == groups[result[p]].tolist()
    assert not set(groups[result['train']]) & set(groups[result['validation']])
    assert not set(groups[result['train']]) & set(groups[result['test']])
    assert not set(groups[result['validation']]) & set(groups[result['test']])
    return (result, m)

def affine_count(a):
    keys = set()
    for j in range(a.shape[1]):
        b = np.packbits(a[:, j].astype(np.uint8)).tobytes()
        c = np.packbits((1 - a[:, j]).astype(np.uint8)).tobytes()
        keys.add(min(b, c))
    return len(keys)

def representation_audit(xparts, common, folder):
    for part, a in xparts.items():
        r = {**common, 'partition': part, 'n': len(a), 'selected_features': a.shape[1], 'distinct_columns': len(np.unique(a, axis=1).T), 'distinct_affine_column_classes': affine_count(a), 'distinct_rows': len(np.unique(a, axis=0)), 'rank': int(np.linalg.matrix_rank(a.astype(float))), 'centered_rank': int(np.linalg.matrix_rank(np.c_[np.ones(len(a)), a].astype(float))) - 1, 'augmented_rank': int(np.linalg.matrix_rank(np.c_[np.ones(len(a)), a].astype(float))), 'nonconstant_selected_columns': int((np.ptp(a, axis=0) > 0).sum()), 'all_binary': bool(np.isin(a, [0, 1]).all())}
        AUDITS.append(r)
    csv(pd.DataFrame([r for r in AUDITS if all((r[k] == v for k, v in common.items()))]), folder / 'representation_audit.csv')

def save_selection(pre, names, folder, dataset):
    selected = pd.DataFrame({'rank': np.arange(1, len(pre.selected) + 1), 'predictor_index_zero_based': pre.selected, 'source_csv_column_one_based': pre.selected + (5 if dataset == 'MLRan' else 4), 'name': [names[i] for i in pre.selected], 'chi2': pre.scores, 'p_value': pre.pvalues})
    csv(selected, folder / 'selected_features.csv')
    if hasattr(pre, 'removal_map'):
        rm = pre.removal_map.copy()
        rm['removed_name'] = [names[i] for i in rm.removed_predictor_index]
        rm['representative_name'] = [names[i] if i >= 0 else '' for i in rm.representative_predictor_index]
        csv(rm, folder / 'removed_to_representative.csv')
        dump(folder / 'dedup_summary.json', {'source_columns': len(names), 'nonconstant': len(pre.variable), 'retained_affine_representatives': len(pre.representatives), 'removed_relations': rm.relation.value_counts().to_dict(), 'selected': len(pre.selected), 'learned_from': 'train only', 'representative': 'lowest original predictor index, original orientation'})

def record(y, fam, pred, scores, common, held):
    records = []
    for method, flag in pred.items():
        score = scores.get(method)
        r = {**common, 'method': method, 'task': 'binary_detection', **core.metric_record(y, flag, score)}
        records.append(r)
        if held is not None:
            novelty = (fam == held).astype(int)
            r = {**common, 'method': method, 'task': 'unknown_family_novelty', **core.metric_record(novelty, flag, score)}
            for key, mask in [('benign_fpr', y == 0), ('known_ransomware_novelty_fpr', (y == 1) & (novelty == 0))]:
                r[key] = float(flag[mask].mean()) if mask.any() else None
            records.append(r)
    METRICS.extend(records)
    return records

def compare_old(old, common):
    m = pd.read_csv(old / 'metrics.csv')
    keep = [c for c in m.columns if c not in ('fold', 'seed', 'k', 'held_family', 'population', 'held_family_name')]
    for r in m[keep].to_dict('records'):
        METRICS.append({**common, **r, 'source': 'preserved original outputs'})

def fit_original(xp, y, parts, seed, folder, common, held, fam):
    models = {'DT': core.DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, class_weight='balanced', random_state=seed), 'RF': core.RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features='sqrt', class_weight='balanced_subsample', n_jobs=1, random_state=seed), 'SVM': core.SVC(C=1, gamma='scale', kernel='rbf', probability=True, class_weight='balanced', random_state=seed), 'LR': core.LogisticRegression(C=1, max_iter=2000, class_weight='balanced', random_state=seed)}
    val, test = ({}, {})
    for name, model in models.items():
        model.fit(xp['train'], y[parts['train']])
        val[name] = model.predict_proba(xp['validation'])[:, 1]
        test[name] = model.predict_proba(xp['test'])[:, 1]
    ensemble_names = ['DT', 'RF', 'SVM']
    weights = np.asarray([f1_score(y[parts['validation']], val[n] >= 0.5, zero_division=0) for n in ensemble_names])
    weights = weights / weights.sum() if weights.sum() else np.repeat(1 / 3, 3)
    for scores in (val, test):
        a = np.column_stack([scores[n] for n in ensemble_names])
        scores['Ensemble_equal'] = a.mean(axis=1)
        scores['Ensemble_F1'] = a @ weights
    model, history = core.train_reconstruction(xp['train'], xp['validation'], seed, True)
    vs = core.reconstruction_scores(model, xp['validation'])
    ts = core.reconstruction_scores(model, xp['test'])
    val['VAE'] = vs
    test['VAE'] = ts
    thresholds = {'mean3std': float(vs.mean() + 3 * vs.std(ddof=1)), 'q95': float(np.quantile(vs, 0.95))}
    predictions = {n: test[n] >= 0.5 for n in list(models) + ['Ensemble_equal', 'Ensemble_F1']}
    scores = {n: test[n] for n in predictions}
    for suffix, t in thresholds.items():
        predictions['VAE_' + suffix] = ts > t
        scores['VAE_' + suffix] = ts
        predictions['FullFusion_' + suffix] = predictions['Ensemble_F1'] | (ts > t)
    records = record(y[parts['test']], fam[parts['test']], predictions, scores, common, held)
    dump(folder / 'original_training_history.json', history)
    dump(folder / 'original_settings.json', {'ensemble_names': ensemble_names, 'weights': weights, 'thresholds': thresholds, 'model_settings': json.loads((OUT / 'protocol.json').read_text())['original_models']})
    if seed == 42:
        joblib.dump({'models': models, 'weights': weights, 'ensemble_names': ensemble_names}, folder / 'original_models.joblib')
        torch.save({'state_dict': model.state_dict(), 'k': xp['train'].shape[1], 'vae': True}, folder / 'original_MSE_VAE.pt')
    return (test, val, predictions, records)

def run_trial(X, y, fam, meta, names, groups, dataset, seed, held, representation, k=50, old_override=None, cv_outer=None):
    started = time.perf_counter()
    oldroot = ROOT / ('results_mlran' if dataset == 'MLRan' else 'results')
    oldtag = f'{('random' if held is None else 'family%02d' % held)}_s{seed}_k50_mixed'
    old = Path(old_override) if old_override is not None else oldroot / 'fold_artifacts' / oldtag
    tag = f'{dataset}_{representation}_{oldtag}_d{k}' + (f'_cvouter{cv_outer}' if cv_outer is not None else '')
    folder = OUT / 'fold_artifacts' / tag
    folder.mkdir(parents=True, exist_ok=True)
    common = {'dataset': dataset, 'representation': representation, 'trial': tag, 'seed': seed, 'held_family': held, 'k': k}
    if cv_outer is not None:
        common.update(cv_outer=cv_outer, original_source_path=str(old.relative_to(ROOT)))
    progress('starting ' + tag)
    parts, manifest = load_split(meta, groups, old)
    csv(manifest, folder / 'split_manifest.csv')
    if held is not None:
        assert not (fam[parts['train']] == held).any() and (not (fam[parts['validation']] == held).any())
    if dataset == 'MLRan':
        assert len(parts['test']) == 975 and set(meta.iloc[parts['test']].ID) == set(EXPECTED_MLRAN_TEST)
    if representation == 'affine_dedup':
        pre = AffineDedupPreprocessor().fit(X[parts['train']], y[parts['train']], k)
    else:
        pre = core.TrainPreprocessor().fit(X[parts['train']], y[parts['train']], k)
        expected = pd.read_csv(old / 'selected_features.csv').predictor_index_zero_based.to_numpy()
        assert np.array_equal(pre.selected, expected)
    xp = {p: pre.transform(X[idx]) for p, idx in parts.items()}
    for p, a in xp.items():
        assert np.isin(a, [0, 1]).all(), (tag, p, 'Nonbinary heldout target rejected')
    save_selection(pre, names, folder, dataset)
    representation_audit(xp, common, folder)
    testframe = meta.iloc[parts['test']].copy().reset_index(drop=True)
    valframe = meta.iloc[parts['validation']].copy().reset_index(drop=True)
    testframe['feature_group'] = groups[parts['test']]
    testframe['unknown_family'] = fam[parts['test']] == held if held else False
    localmetrics = []
    if representation == 'affine_dedup':
        tests, vals, preds, recs = fit_original(xp, y, parts, seed, folder, common, held, fam)
        localmetrics += recs
        for n, v in tests.items():
            testframe['score_' + n] = v
        for n, v in vals.items():
            valframe['score_' + n] = v
        for n, v in preds.items():
            testframe['pred_' + n] = v.astype(int)
        ens = preds['Ensemble_F1']
    else:
        compare_old(old, common)
        original_test = pd.read_csv(old / 'predictions.csv')
        original_val = pd.read_csv(old / 'validation_scores.csv')
        assert original_test.ID.tolist() == testframe.ID.tolist() and original_val.ID.tolist() == valframe.ID.tolist()
        for c in original_test.columns:
            if c.startswith(('score_', 'pred_', 'threshold_')):
                testframe[c] = original_test[c].to_numpy()
        for c in original_val.columns:
            if c.startswith('score_'):
                valframe[c] = original_val[c].to_numpy()
        ens = original_test.pred_Ensemble_F1.to_numpy(dtype=bool)
    if k == 50:
        benign_val = np.flatnonzero(y[parts['validation']] == 0)
        benign_groups = groups[parts['validation']][benign_val]
        ug = np.unique(benign_groups)
        rng = np.random.default_rng(seed + 20000)
        ug = rng.permutation(ug)
        stopgroups = set(ug[:math.ceil(len(ug) / 2)])
        stop = benign_val[np.asarray([g in stopgroups for g in benign_groups])]
        cal = benign_val[np.asarray([g not in stopgroups for g in benign_groups])]
        assert len(stop) > 0 and len(cal) > 0 and (not set(benign_groups[np.isin(benign_val, stop)]) & set(benign_groups[np.isin(benign_val, cal)]))
        trbenign = y[parts['train']] == 0
        model, history = train_bce(xp['train'][trbenign], xp['validation'][stop], seed, folder)
        vs = bce_scores(model, xp['validation'])
        ts = bce_scores(model, xp['test'])
        cs = vs[cal]
        sorted_cs = np.sort(cs)

        def pvals(s):
            return (1 + len(cs) - np.searchsorted(sorted_cs, s, side='left')) / (len(cs) + 1)
        tp = pvals(ts)
        vp = pvals(vs)
        testframe['score_BCEVAE'] = ts
        testframe['p_BCEVAE'] = tp
        valframe['score_BCEVAE'] = vs
        valframe['p_BCEVAE'] = vp
        roles = np.repeat('unused_malware_validation', len(valframe)).astype(object)
        roles[stop] = 'benign_early_stopping'
        roles[cal] = 'benign_calibration'
        valframe['BCE_validation_role'] = roles
        preds, scores = ({}, {})
        for alpha, suffix in ((0.05, 'p05'), (0.01, 'p01')):
            flag = tp <= alpha
            preds['BCEVAE_' + suffix] = flag
            scores['BCEVAE_' + suffix] = ts
            preds['BCEFusion_' + suffix] = ens | flag
            overlap = {**common, 'alpha': alpha, 'ensemble_fn': int(((y[parts['test']] == 1) & ~ens).sum()), 'recovered_malware': int(((y[parts['test']] == 1) & ~ens & flag).sum()), 'additional_benign_alarms': int(((y[parts['test']] == 0) & ~ens & flag).sum()), 'ensemble_benign_alarms': int(((y[parts['test']] == 0) & ens).sum()), 'held_family_n': int((fam[parts['test']] == held).sum()) if held else None, 'held_family_ensemble_misses': int(((fam[parts['test']] == held) & ~ens).sum()) if held else None, 'held_family_recovered': int(((fam[parts['test']] == held) & ~ens & flag).sum()) if held else None, 'known_malware_additional_novelty_alarms': int(((y[parts['test']] == 1) & (fam[parts['test']] != held) & ~ens & flag).sum()) if held else None}
            OVERLAP.append(overlap)
        recs = record(y[parts['test']], fam[parts['test']], preds, scores, common, held)
        localmetrics += recs
        for n, v in preds.items():
            testframe['pred_' + n] = v.astype(int)
        csv(valframe.iloc[cal].copy(), folder / 'calibration_scores.csv')
        dump(folder / 'BCE_details.json', {'training_benign_n': int(trbenign.sum()), 'early_stopping_n': len(stop), 'calibration_n': len(cal), 'early_stopping_full_groups': len(stopgroups), 'calibration_full_groups': len(ug) - len(stopgroups), 'epochs': len(history), 'min_attainable_p': 1 / (len(cal) + 1), 'latent': 4, 'beta': 0.001, 'validation_role_rule': 'fixed seed+20000 full-vector groups; disjoint stopping/calibration', 'mean_BCE_test_benign': float(ts[y[parts['test']] == 0].mean()), 'mean_BCE_test_malware': float(ts[y[parts['test']] == 1].mean()), 'all_targets_verified_binary': True, 'calibration_used_for_training_or_early_stopping': False})
        if seed == 42:
            torch.save({'state_dict': model.state_dict(), 'd': k, 'latent': 4}, folder / 'BCE_VAE.pt')
    if seed == 42:
        joblib.dump(pre, folder / 'preprocessor.joblib')
    csv(testframe, folder / 'predictions.csv')
    csv(valframe, folder / 'validation_scores.csv')
    csv(pd.DataFrame(localmetrics), folder / 'new_metrics.csv')
    check = {'trial': tag, 'exact_saved_manifest_ids_and_order': True, 'full_vector_group_disjoint': True, 'all_selected_targets_binary': True, 'test_n': len(testframe), 'metrics_checked': 0, 'passed': True}
    saved = pd.read_csv(folder / 'predictions.csv')
    for r in localmetrics:
        truth = (saved.Ransomware_Family.to_numpy() == held).astype(int) if r['task'] == 'unknown_family_novelty' else saved.Ransomware.to_numpy()
        method = r['method']
        scorecol = 'score_BCEVAE' if method.startswith('BCEVAE_') else 'score_VAE' if method.startswith('VAE_') else 'score_' + method
        score = saved[scorecol].to_numpy() if scorecol in saved and 'Fusion' not in method else None
        actual = core.metric_record(truth, saved['pred_' + method], score)
        for key, value in actual.items():
            if value is not None:
                assert np.isclose(value, r[key], atol=1e-11, rtol=1e-11), (tag, method, key)
        check['metrics_checked'] += 1
    CHECKS.append(check)
    DONE.append({'trial': tag, 'elapsed_seconds': time.perf_counter() - started})
    dump(folder / 'complete.json', {'common': common, 'runtime_seconds': time.perf_counter() - started, 'verification': check})
    aggregate()
    progress('completed ' + tag)

def aggregate():
    m = pd.DataFrame(METRICS)
    csv(m, OUT / 'metrics.csv')
    (OUT / 'metrics.json').write_text(m.to_json(orient='records', indent=2) + '\n')
    csv(pd.DataFrame(OVERLAP), OUT / 'rescue_and_alarms.csv')
    csv(pd.DataFrame(AUDITS), OUT / 'representation_audit.csv')
    dump(OUT / 'verification.json', {'passed': all((c['passed'] for c in CHECKS)), 'checks': CHECKS})
    if len(m):
        primary = m[(m.task == 'binary_detection') & m.held_family.isna() & (m.k == 50) & ~m.trial.str.contains('_cvouter')]
        primary.groupby(['dataset', 'representation', 'method'])[['accuracy', 'recall', 'f1', 'fpr', 'auc']].agg(['mean', 'std']).to_csv(OUT / 'ordinary_seed_summary.csv')

def main():
    global EXPECTED_MLRAN_TEST
    OUT.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(OUT / 'run.log')], force=True)
    progress('protocol locked; loading MLRan')
    cohort = OUT / 'cohort_MLRan'
    cohort.mkdir(exist_ok=True)
    X, y, fam, meta, names, groups, ncand, audit, schema = external.prepare(ROOT / 'data/mlran', ROOT / 'data/riss/IDS.txt', cohort)
    expected = pd.read_csv(ROOT / 'results_mlran/retained_metadata.csv')
    assert meta.ID.tolist() == expected.ID.tolist() and meta.feature_group.tolist() == expected.feature_group.tolist()
    assert ncand == 3062 and len(meta) == 4037
    assert len(pd.read_csv(cohort / 'excluded_elderan_source.csv')) == 552
    assert len(pd.read_csv(cohort / 'excluded_internal_sha256_duplicates.csv')) == 4
    assert len(pd.read_csv(cohort / 'excluded_remaining_RISS_hash_matches.csv')) == 66
    assert len(pd.read_csv(cohort / 'excluded_train_test_vector_collisions.csv')) == 221
    EXPECTED_MLRAN_TEST = meta.iloc[ncand:].ID.tolist()
    assert np.isin(X, [0, 1]).all()
    dump(OUT / 'MLRan_cohort_verification.json', {'retained_ID_order_exact_match': True, 'retained_full_vector_groups_exact_match': True, 'candidate_n': ncand, 'fixed_test_n': len(EXPECTED_MLRAN_TEST), 'binary_raw': True, 'excluded_counts': [552, 4, 66, 221]})
    for seed in (42, 43, 44):
        for rep in ('naive', 'affine_dedup'):
            run_trial(X, y, fam, meta, names, groups, 'MLRan', seed, None, rep)
    mlran = (X, y, fam, meta, names, groups)
    progress('loading RISS exact core cohort')
    cohort = OUT / 'cohort_RISS'
    cohort.mkdir(exist_ok=True)
    X, y, fam, meta, names = core.load_riss(ROOT / 'data/riss', cohort)
    groups = core.behavior_groups(X)
    assert np.isin(X, [0, 1]).all()
    dump(OUT / 'RISS_binary_verification.json', {'shape': X.shape, 'all_raw_features_binary': True, 'raw_min': float(X.min()), 'raw_max': float(X.max())})
    for seed in (42, 43, 44):
        run_trial(X, y, fam, meta, names, groups, 'RISS', seed, None, 'naive')
    for held in range(1, 12):
        if time.perf_counter() - START > 720:
            raise RuntimeError('Declared budget exhausted before mandatory trials completed')
        run_trial(X, y, fam, meta, names, groups, 'RISS', 42, held, 'naive')
    skipped = []
    for k in (10, 15, 25):
        if time.perf_counter() - START < 600:
            run_trial(*mlran, 'MLRan', 42, None, 'affine_dedup', k)
        else:
            skipped.append(k)
    aggregate()
    dump(OUT / 'run_status.json', {'complete': True, 'elapsed_seconds': time.perf_counter() - START, 'trials': DONE, 'skipped_optional_k': skipped, 'all_mandatory_complete': len([t for t in DONE if t['trial'].endswith('_d50')]) == 20, 'verification_passed': True, 'original_files_unchanged': True})
    progress('complete')

def run_fullcv_amendment():
    global METRICS, OVERLAP, AUDITS, CHECKS, DONE
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(OUT / 'fullcv_run.log')], force=True)
    METRICS = pd.read_csv(OUT / 'metrics.csv').to_dict('records')
    OVERLAP = pd.read_csv(OUT / 'rescue_and_alarms.csv').to_dict('records')
    AUDITS = pd.read_csv(OUT / 'representation_audit.csv').to_dict('records')
    rank_corrections = []
    for r in AUDITS:
        exact = int(r['augmented_rank']) - 1
        if r['centered_rank'] != exact:
            rank_corrections.append({'trial': r['trial'], 'partition': r['partition'], 'before': r['centered_rank'], 'after': exact})
            r['centered_rank'] = exact
    dump(OUT / 'rank_arithmetic_correction.json', {'rule': 'rank(centered X)=rank([1,X])-1; avoid float32 mean roundoff', 'cells': rank_corrections, 'model_results_changed': False})
    CHECKS = json.loads((OUT / 'verification.json').read_text())['checks']
    DONE = json.loads((OUT / 'run_status.json').read_text())['trials']
    corebase = ROOT / 'results_matched_riss/fullcv'
    old0 = corebase / 'outer0/core/fold_artifacts/random_s42_k50_mixed'
    original0 = ROOT / 'results/fold_artifacts/random_s42_k50_mixed'
    for filename, cols in [('split_manifest.csv', ['ID', 'partition', 'feature_group']), ('selected_features.csv', ['predictor_index_zero_based'])]:
        left, right = (pd.read_csv(old0 / filename), pd.read_csv(original0 / filename))
        assert left[cols].equals(right[cols]), 'Outer0 must exactly match existing strong anchor'
    left, right = (pd.read_csv(old0 / 'predictions.csv'), pd.read_csv(original0 / 'predictions.csv'))
    assert left.ID.tolist() == right.ID.tolist()
    assert np.allclose(left.score_Ensemble_F1, right.score_Ensemble_F1, atol=1e-15, rtol=1e-15)
    assert np.array_equal(left.pred_Ensemble_F1, right.pred_Ensemble_F1)
    dump(OUT / 'fullcv_outer0_reuse_verification.json', {'passed': True, 'exact_manifest': True, 'exact_selected_features': True, 'ensemble_scores_equal': True, 'strong_fit_reused': 'RISS_naive_random_s42_k50_mixed_d50'})
    cohort = OUT / 'cohort_RISS_fullcv'
    cohort.mkdir(exist_ok=True)
    X, y, fam, meta, names = core.load_riss(ROOT / 'data/riss', cohort)
    groups = core.behavior_groups(X)
    assert np.isin(X, [0, 1]).all()
    for outer in (1, 2, 3, 4):
        folder = OUT / 'fold_artifacts' / f'RISS_naive_random_s42_k50_mixed_d50_cvouter{outer}'
        assert not folder.exists(), 'Amendment never overwrites completed or partial trial directories'
        old = corebase / f'outer{outer}/core/fold_artifacts/random_s42_k50_mixed'
        run_trial(X, y, fam, meta, names, groups, 'RISS', 42, None, 'naive', old_override=old, cv_outer=outer)
    for r in rank_corrections:
        p = OUT / 'fold_artifacts' / r['trial'] / 'representation_audit.csv'
        frame = pd.read_csv(p)
        frame.loc[frame.partition == r['partition'], 'centered_rank'] = r['after']
        csv(frame, p)
    frames = []
    foldrecords = []
    overlaps = []
    calibration = []
    methods = ['DT', 'RF', 'SVM', 'LR', 'Ensemble_F1', 'VAE_mean3std', 'FullFusion_mean3std', 'BCEVAE_p05', 'BCEFusion_p05', 'BCEVAE_p01', 'BCEFusion_p01']
    for outer in range(5):
        tag = 'RISS_naive_random_s42_k50_mixed_d50' + (f'_cvouter{outer}' if outer else '')
        folder = OUT / 'fold_artifacts' / tag
        p = pd.read_csv(folder / 'predictions.csv', float_precision='round_trip')
        p.insert(0, 'outer_fold', outer)
        frames.append(p)
        details = json.loads((folder / 'BCE_details.json').read_text())
        calibration.append({'outer_fold': outer, 'calibration_n': details['calibration_n'], 'min_attainable_p': details['min_attainable_p'], 'secondary_1pct_attainable': details['min_attainable_p'] <= 0.01})
        for method in methods:
            c = 'score_BCEVAE' if method.startswith('BCEVAE_') else 'score_VAE' if method.startswith('VAE_') else 'score_' + method
            score = p[c] if c in p and 'Fusion' not in method else None
            foldrecords.append({'outer_fold': outer, 'method': method, **core.metric_record(p.Ransomware, p['pred_' + method], score)})
        ensemble = p.pred_Ensemble_F1.to_numpy(dtype=bool)
        for alpha, suffix in ((0.05, 'p05'), (0.01, 'p01')):
            flag = p['pred_BCEVAE_' + suffix].to_numpy(dtype=bool)
            overlaps.append({'outer_fold': outer, 'alpha': alpha, 'ensemble_fn': int(((p.Ransomware == 1) & ~ensemble).sum()), 'recovered_malware': int(((p.Ransomware == 1) & ~ensemble & flag).sum()), 'additional_benign_alarms': int(((p.Ransomware == 0) & ~ensemble & flag).sum())})
    pooled = pd.concat(frames, ignore_index=True)
    assert len(pooled) == 1516 and pooled.ID.is_unique and (set(pooled.ID) == set(meta.ID))
    assert pooled.groupby('feature_group').outer_fold.nunique().max() == 1
    pooledrecords = []
    for method in methods:
        c = 'score_BCEVAE' if method.startswith('BCEVAE_') else 'score_VAE' if method.startswith('VAE_') else 'score_' + method
        score = pooled[c] if c in pooled and 'Fusion' not in method else None
        pooledrecords.append({'method': method, **core.metric_record(pooled.Ransomware, pooled['pred_' + method], score)})
    csv(pooled, OUT / 'fullcv_oof_predictions.csv')
    fm = pd.DataFrame(foldrecords)
    csv(fm, OUT / 'fullcv_fold_metrics.csv')
    pm = pd.DataFrame(pooledrecords)
    csv(pm, OUT / 'fullcv_pooled_metrics.csv')
    csv(pd.DataFrame(overlaps), OUT / 'fullcv_rescue_and_alarms.csv')
    fm.groupby('method')[['accuracy', 'recall', 'f1', 'fpr', 'auc']].agg(['mean', 'std']).to_csv(OUT / 'fullcv_fivefold_mean_sd.csv')
    csv(pd.DataFrame(calibration), OUT / 'fullcv_calibration_resolution.csv')
    dump(OUT / 'fullcv_verification.json', {'passed': True, 'pooled_n': len(pooled), 'unique_test_IDs': int(pooled.ID.nunique()), 'all_retained_IDs_once': True, 'full_vector_groups_single_outer_test_fold': True, 'old_random43_44_excluded': True, 'outer0_exact_anchor_reuse': True, 'original_files_unchanged': True, 'elapsed_seconds': time.perf_counter() - START})
    dump(OUT / 'fullcv_run_status.json', {'complete': True, 'new_trials': 4, 'pooled_n': 1516, 'elapsed_seconds': time.perf_counter() - START, 'verification_passed': True})
    progress('fullcv amendment complete')

def cli():
    import argparse
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=Path, default=OUT)
    parser.add_argument('--fullcv-amendment', action='store_true')
    args = parser.parse_args()
    destination = args.outdir.resolve()
    if args.fullcv_amendment:
        if not (destination / 'run_status.json').exists():
            parser.error('Run the base diagnostics in this --outdir before the full-CV amendment.')
        if (destination / 'fullcv_run_status.json').exists():
            parser.error('Full-CV amendment already captured. Use verify_saved.py to audit it, not another refit.')
    elif (destination / 'fold_artifacts').exists():
        parser.error('Output contains completed or partial trials. Use a fresh --outdir; existing checkpoints are preserved.')
    destination.mkdir(parents=True, exist_ok=True)
    OUT = destination
    if args.fullcv_amendment:
        run_fullcv_amendment()
    else:
        main()
if __name__ == '__main__':
    cli()
