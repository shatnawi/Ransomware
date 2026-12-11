from __future__ import annotations
import argparse
import hashlib
import logging
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_experiments as core
ROOT = Path(__file__).resolve().parent
TOKEN = 'test-personal-files'
TAG = 'random_s42_k50_mixed'
METHODS = ['DT', 'RF', 'SVM', 'LR', 'Ensemble_F1', 'VAE_mean3std', 'FullFusion_mean3std']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=Path, default=ROOT / 'results_path_sensitivity')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/riss')
    parser.add_argument('--reference', type=Path, default=ROOT / 'results_matched_riss/fullcv')
    args = parser.parse_args()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'run.log')])
    X, y, family, metadata, feature_names = core.load_riss(args.data_dir, out / 'data_audit')
    groups = core.behavior_groups(X)
    removed = np.array([TOKEN in str(n).lower() for n in feature_names], dtype=bool)
    assert removed.any(), 'Named file-tree token does not occur in source names.'
    keep = np.flatnonzero(~removed)
    pd.DataFrame({'predictor_index_zero_based': np.flatnonzero(removed), 'source_csv_column_one_based': np.flatnonzero(removed) + 4, 'name': np.array(feature_names, dtype=object)[removed]}).to_csv(out / 'removed_features.csv', index=False)
    Xm = np.ascontiguousarray(X[:, keep])
    masked_names = [feature_names[i] for i in keep]
    id_to_index = {int(v): i for i, v in enumerate(metadata.ID)}
    pooled = []
    fold_metrics = []
    checks = []
    selected_counts = []
    for fold in range(5):
        ref = args.reference / f'outer{fold}' / 'core/fold_artifacts' / TAG
        manifest = pd.read_csv(ref / 'split_manifest.csv')
        split = tuple((np.array([id_to_index[int(v)] for v in manifest.loc[manifest.partition == p, 'ID']], dtype=int) for p in ['train', 'validation', 'test']))
        directory = out / f'outer{fold}'
        with threadpool_limits(limits=1):
            core.run_fold(Xm, y, family, metadata, masked_names, groups, directory, 42, 50, extra_baselines=False, cache=True, split_override=split)
        target = directory / 'fold_artifacts' / TAG
        saved_manifest = pd.read_csv(target / 'split_manifest.csv')
        assert manifest.equals(saved_manifest), f'Manifest mismatch outer{fold}'
        selected_path = target / 'selected_features.csv'
        selected = pd.read_csv(selected_path)
        if 'masked_predictor_index_zero_based' not in selected:
            selected = selected.rename(columns={'predictor_index_zero_based': 'masked_predictor_index_zero_based'})
            selected['predictor_index_zero_based'] = keep[selected.masked_predictor_index_zero_based.to_numpy(dtype=int)]
            selected['source_csv_column_one_based'] = selected.predictor_index_zero_based + 4
            selected.to_csv(selected_path, index=False, float_format='%.17g')
        assert not selected.name.str.lower().str.contains(TOKEN, regex=False).any()
        before_selected = pd.read_csv(ref / 'selected_features.csv')
        selected_counts.append({'outer_fold': fold, 'removed_from_raw': int(removed.sum()), 'flagged_in_original_top50': int(before_selected.name.str.lower().str.contains(TOKEN, regex=False).sum()), 'flagged_in_masked_top50': 0})
        masked = pd.read_csv(target / 'predictions.csv')
        baseline = pd.read_csv(ref / 'predictions.csv')
        assert np.array_equal(masked.ID, baseline.ID)
        for kind, frame in [('unmasked', baseline), ('masked', masked)]:
            for method in METHODS:
                record = core.metric_record(frame.Ransomware, frame['pred_' + method], frame['score_' + method] if 'score_' + method in frame else frame['score_VAE'] if method == 'VAE_mean3std' else None)
                fold_metrics.append({'outer_fold': fold, 'representation': kind, 'method': method, **record})
                score = frame['score_' + method] if 'score_' + method in frame else frame['score_VAE'] if method == 'VAE_mean3std' else np.full(len(frame), np.nan)
                pooled.append(pd.DataFrame({'outer_fold': fold, 'representation': kind, 'method': method, 'ID': frame.ID, 'feature_group': frame.feature_group, 'Ransomware': frame.Ransomware, 'pred': frame['pred_' + method], 'score': score}))
        checks.append({'outer_fold': fold, 'manifest_identical': True, 'test_ids_identical': True, 'selected_named_tree_features': 0})
        core.dump_json(out / 'progress.json', {'completed_outer_folds': fold + 1, 'total_outer_folds': 5})
        logging.info('Targeted mask outer%d complete', fold)
    predictions = pd.concat(pooled, ignore_index=True)
    predictions.to_csv(out / 'predictions.csv', index=False, float_format='%.17g')
    pd.DataFrame(fold_metrics).to_csv(out / 'fold_metrics.csv', index=False, float_format='%.17g')
    summary = []
    for (kind, method), frame in predictions.groupby(['representation', 'method'], sort=False):
        assert len(frame) == len(y) and frame.ID.nunique() == len(y)
        score = frame.score.to_numpy() if frame.score.notna().all() else None
        summary.append({'representation': kind, 'method': method, **core.metric_record(frame.Ransomware, frame.pred, score)})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'metrics.csv', index=False, float_format='%.17g')
    pd.DataFrame(selected_counts).to_csv(out / 'selected_feature_summary.csv', index=False)
    core.dump_json(out / 'verification.json', {'passed': True, 'checks': checks, 'raw_columns_removed': int(removed.sum()), 'identities_per_method': len(y), 'original_groups': len(np.unique(groups))})
    print(summary.to_string(index=False))
if __name__ == '__main__':
    main()
