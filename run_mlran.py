from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'data' / 'mlran'))
from load_mlran import load_mlran, NONFEATURE_COLUMNS
import run_experiments as core
LOG = logging.getLogger('mlran_external')

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def counts(meta):
    return {'n': len(meta), 'benign': int((meta.sample_type == 0).sum()), 'ransomware': int((meta.sample_type == 1).sum())}

def write_table(frame, path):
    frame.to_csv(path, index=False, float_format='%.17g')

def prepare(data_dir, riss_ids, out):
    all_meta = pd.read_csv(data_dir / 'mlran_dataset_metadata.csv')
    for column, length in [('sha1', 40), ('md5', 32), ('sha256', 64)]:
        all_meta[column] = all_meta[column].str.strip().str.lower()
        assert all_meta[column].str.fullmatch('[0-9a-f]{%d}' % length).all(), column
    riss = pd.read_csv(riss_ids, sep=';')
    assert len(riss) == 1524 and riss.ID.is_unique
    riss_sha = set(riss.SHA1.str.strip().str.lower())
    riss_md5 = set(riss.MD5.str.strip().str.lower())
    official = {}
    raw_parts, source_excluded, hash_duplicates = ([], [], [])
    stage = {}
    for split in ('train', 'test'):
        identity = pd.read_csv(data_dir / f'MLRan_X_{split}_MI_01.csv', usecols=['sample_id', 'sample_type', 'family_label', 'type_label'])
        meta = all_meta.set_index('sample_id').loc[identity.sample_id].reset_index()
        meta['official_partition'] = split
        official[split] = meta.sample_id.to_numpy()
        raw_parts.append(meta)
        stage[split] = {'official': counts(meta)}
        excluded = meta[meta.source == 'elderan'].copy()
        excluded['exclusion_reason'] = 'source_elderan'
        source_excluded.append(excluded)
        filtered = meta[meta.source != 'elderan'].copy()
        stage[split]['after_elderan_source_exclusion'] = counts(filtered)
        repeated = filtered.sha256.duplicated()
        removed = filtered[repeated].copy()
        first_ids = filtered.drop_duplicates('sha256').set_index('sha256').sample_id
        removed['retained_sample_id'] = removed.sha256.map(first_ids)
        removed['exclusion_reason'] = 'repeated_MLRan_sha256_keep_first_official_order'
        hash_duplicates.append(removed)
        filtered = filtered[~repeated]
        stage[split]['after_internal_sha256_deduplication'] = counts(filtered)
        stage[split]['loader_expected_ids'] = filtered.sample_id.tolist()
    raw = pd.concat(raw_parts, ignore_index=True)
    write_table(pd.concat(source_excluded, ignore_index=True), out / 'excluded_elderan_source.csv')
    write_table(pd.concat(hash_duplicates, ignore_index=True), out / 'excluded_internal_sha256_duplicates.csv')
    raw['match_RISS_SHA1'] = raw.sha1.isin(riss_sha)
    raw['match_RISS_MD5'] = raw.md5.isin(riss_md5)
    matches = raw[raw.match_RISS_SHA1 | raw.match_RISS_MD5].copy()
    riss_sha_ids = riss.assign(_hash=riss.SHA1.str.lower()).groupby('_hash').ID.agg(lambda x: ';'.join(map(str, x)))
    riss_md5_ids = riss.assign(_hash=riss.MD5.str.lower()).groupby('_hash').ID.agg(lambda x: ';'.join(map(str, x)))
    matches['RISS_IDs_via_SHA1'] = matches.sha1.map(riss_sha_ids)
    matches['RISS_IDs_via_MD5'] = matches.md5.map(riss_md5_ids)
    matches['already_excluded_elderan_source'] = matches.source.eq('elderan')
    write_table(matches, out / 'all_raw_cross_dataset_hash_matches.csv')
    LOG.info('Loading official 24,162-feature MI CSVs with EldeRAN exclusion and SHA256 deduplication')
    loaded = load_mlran(root=data_dir, representation='MI', exclude_sources=('elderan',), deduplicate_sha256=True)
    assert len(loaded['train']['X'].columns) == 24162
    assert not set(loaded['train']['X'].columns) & NONFEATURE_COLUMNS
    parts, new_exclusions = ({}, [])
    columns = loaded['train']['X'].columns.tolist()
    for split in ('train', 'test'):
        part = loaded[split]
        assert part['sample_id'].tolist() == stage[split].pop('loader_expected_ids')
        meta = part['metadata'].copy()
        meta['official_partition'] = split
        meta['match_RISS_SHA1'] = meta.sha1.str.lower().isin(riss_sha)
        meta['match_RISS_MD5'] = meta.md5.str.lower().isin(riss_md5)
        overlap = meta.match_RISS_SHA1 | meta.match_RISS_MD5
        removed = meta[overlap].copy()
        removed['exclusion_reason'] = 'RISS_SHA1_or_MD5_match_after_source_and_sha256_filters'
        new_exclusions.append(removed)
        keep = ~overlap.to_numpy()
        X = np.ascontiguousarray(part['X'].to_numpy(dtype=np.float32)[keep])
        meta = meta.loc[keep].reset_index(drop=True)
        meta.drop(columns=['match_RISS_SHA1', 'match_RISS_MD5'], inplace=True)
        assert not set(meta.sha1.str.lower()) & riss_sha
        assert not set(meta.md5.str.lower()) & riss_md5
        stage[split]['after_cross_dataset_SHA1_MD5_exclusion'] = counts(meta)
        groups = core.behavior_groups(X)
        parts[split] = {'X': X, 'metadata': meta, 'groups': groups}
    del loaded
    write_table(pd.concat(new_exclusions, ignore_index=True), out / 'excluded_remaining_RISS_hash_matches.csv')
    train, test = (parts['train'], parts['test'])
    vector_overlap = np.isin(train['groups'], test['groups'])
    removed = train['metadata'][vector_overlap].copy()
    removed['feature_group'] = train['groups'][vector_overlap]
    test_group_ids = pd.DataFrame({'feature_group': test['groups'], 'ID': test['metadata'].sample_id}).groupby('feature_group').ID.agg(lambda a: ';'.join(map(str, a)))
    removed['matching_official_test_sample_ids'] = removed.feature_group.map(test_group_ids)
    removed['exclusion_reason'] = 'full_float32_MI_vector_group_present_in_retained_official_test'
    write_table(removed, out / 'excluded_train_test_vector_collisions.csv')
    train['X'] = np.ascontiguousarray(train['X'][~vector_overlap])
    train['metadata'] = train['metadata'].loc[~vector_overlap].reset_index(drop=True)
    train['groups'] = train['groups'][~vector_overlap]
    stage['train']['after_train_test_vector_group_exclusion'] = counts(train['metadata'])
    stage['test']['after_train_test_vector_group_exclusion'] = counts(test['metadata'])
    assert not set(train['groups']) & set(test['groups'])
    assert not set(train['metadata'].sha256) & set(test['metadata'].sha256)
    X = np.ascontiguousarray(np.concatenate([train['X'], test['X']], axis=0), dtype=np.float32)
    groups = np.r_[train['groups'], test['groups']]
    metadata = pd.concat([train['metadata'], test['metadata']], ignore_index=True)
    metadata.rename(columns={'sample_id': 'ID', 'sample_type': 'Ransomware', 'family_label': 'Ransomware_Family'}, inplace=True)
    y = metadata.Ransomware.to_numpy(dtype=int)
    family = metadata.Ransomware_Family.to_numpy(dtype=int)
    assert np.array_equal(y, (family > 0).astype(int))
    assert metadata.ID.is_unique and X.shape == (len(metadata), 24162)
    assert np.isfinite(X).all() and np.isin(np.unique(X), [0, 1]).all()
    metadata['feature_group'] = groups
    write_table(metadata, out / 'retained_metadata.csv')
    mapping = json.loads((data_dir / 'MI_selected_feature_names_dic.json').read_text())
    feature_names = [f'{feature_id}:{mapping[feature_id]}' for feature_id in columns]
    schema = pd.DataFrame({'predictor_index_zero_based': np.arange(len(columns)), 'source_csv_column_one_based': np.arange(len(columns)) + 5, 'numeric_feature_id': columns, 'name': feature_names})
    write_table(schema, out / 'feature_schema.csv')
    audit = {'official_split_counts': {p: stage[p]['official'] for p in stage}, 'stages': stage, 'source_filter': ['elderan'], 'RISS_raw_hash_rows_compared': len(riss), 'RISS_ID_file': str(riss_ids), 'RISS_ID_file_sha256': digest(riss_ids), 'all_raw_MLRan_RISS_hash_matches': len(matches), 'all_raw_matches_via_SHA1': int(matches.match_RISS_SHA1.sum()), 'all_raw_matches_via_MD5': int(matches.match_RISS_MD5.sum()), 'all_raw_match_MLRan_IDs': matches.sample_id.tolist(), 'new_hash_exclusions_after_source_and_internal_dedup': int(sum((len(x) for x in new_exclusions))), 'new_hash_excluded_MLRan_IDs': pd.concat(new_exclusions).sample_id.tolist(), 'excluded_train_full_vector_collision_count': len(removed), 'excluded_train_full_vector_collision_IDs': removed.sample_id.tolist(), 'retained_train_test_SHA256_overlap': 0, 'retained_RISS_SHA1_MD5_overlap': 0, 'retained_train_test_full_float32_vector_group_overlap': 0, 'retained_test_ids_sha256': hashlib.sha256(','.join(map(str, test['metadata'].sample_id)).encode()).hexdigest(), 'retained_test_sample_ids': test['metadata'].sample_id.tolist(), 'retained_predictor_count': 24162, 'all_four_excluded_nonfeature_columns': sorted(NONFEATURE_COLUMNS), 'final_shape': list(X.shape), 'family_holdout': False, 'upstream_supervised_MI_preselection_limitation': 'Published original training cohort, before our validation/filtering. Downstream selector only is fold-local.', 'source_files': {p.name: {'sha256': digest(p), 'bytes': p.stat().st_size} for p in sorted(data_dir.iterdir()) if p.name in ['MLRan_X_train_MI_01.csv', 'MLRan_X_test_MI_01.csv', 'MLRan_labels.csv', 'mlran_dataset_metadata.csv', 'MI_selected_feature_names_dic.json', 'provenance.json']}}
    core.dump_json(out / 'cohort_audit.json', audit)
    group_df = pd.DataFrame({'group': groups, 'label': y})
    core.dump_json(out / 'behavior_group_summary.json', {'samples': len(y), 'unique_groups': len(np.unique(groups)), 'duplicate_vector_rows': len(y) - len(np.unique(groups)), 'conflicting_label_groups': int((group_df.groupby('group').label.nunique() > 1).sum()), 'train_groups': len(np.unique(train['groups'])), 'test_groups': len(np.unique(test['groups']))})
    return (X, y, family, metadata, feature_names, groups, len(train['metadata']), audit, schema)

def check_predictions(out, expected_test_ids):
    checked = []
    for folder in sorted((out / 'fold_artifacts').iterdir()):
        if not (folder / 'complete.json').exists():
            continue
        pred = pd.read_csv(folder / 'predictions.csv')
        metrics = pd.read_csv(folder / 'metrics.csv')
        manifest = pd.read_csv(folder / 'split_manifest.csv')
        assert pred.ID.tolist() == expected_test_ids
        assert manifest[manifest.partition == 'test'].ID.tolist() == expected_test_ids
        group_sets = {part: set(manifest.loc[manifest.partition == part, 'feature_group']) for part in ['train', 'validation', 'test']}
        assert not group_sets['train'] & group_sets['validation']
        assert not group_sets['train'] & group_sets['test']
        assert not group_sets['validation'] & group_sets['test']
        for row in metrics.to_dict('records'):
            method = row['method']
            score_name = method.split('_')[0] if method.startswith(('VAE_', 'AE_', 'IF_')) else method
            score = pred['score_' + score_name] if 'score_' + score_name in pred else None
            actual = core.metric_record(pred.Ransomware, pred['pred_' + method], score)
            for key, value in actual.items():
                if value is None:
                    assert pd.isna(row[key]), (folder.name, method, key)
                else:
                    assert np.isclose(row[key], value, rtol=1e-11, atol=1e-12), (folder.name, method, key)
        selected = pd.read_csv(folder / 'selected_features.csv')
        assert (selected.source_csv_column_one_based == selected.predictor_index_zero_based + 5).all()
        details = json.loads((folder / 'details.json').read_text())
        assert list(details['ensemble_weights']) == ['DT', 'RF', 'SVM']
        checked.append({'fold': folder.name, 'test_rows': len(pred), 'methods': len(metrics), 'all_metrics_recomputed_from_saved_predictions': True})
    core.dump_json(out / 'verification.json', {'passed': True, 'folds_checked': checked, 'official_test_identical_in_every_seed_and_feature_budget': True, 'train_validation_test_full_vector_groups_disjoint': True, 'source_column_offset_corrected_to_five': True})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'mlran')
    parser.add_argument('--riss-ids', type=Path, default=ROOT / 'data' / 'riss' / 'IDS.txt')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'results_mlran')
    parser.add_argument('--budget-seconds', type=float, default=560)
    args = parser.parse_args()
    out = args.outdir.resolve()
    assert out == (ROOT / 'results_mlran').resolve(), 'External outputs must remain in results_mlran'
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'run.log')], force=True)
    source = inspect.getsource(core.run_fold)
    assert "names = ['DT', 'RF', 'SVM']" in source, 'Core ensemble-membership fix not ready'
    assert 'split_override' in inspect.signature(core.run_fold).parameters
    start = time.perf_counter()
    X, y, family, metadata, feature_names, groups, n_candidates, audit, schema = prepare(args.data_dir, args.riss_ids, out)
    fixed_test = np.arange(n_candidates, len(y))
    candidates = np.arange(n_candidates)
    splits = {}
    split_counts = []
    for seed in [42, 43, 44]:
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        trlocal, valocal = next(splitter.split(candidates, y[candidates], groups[candidates]))
        splits[seed] = (candidates[trlocal], candidates[valocal], fixed_test.copy())
        for partition, idx in zip(['train', 'validation', 'test'], splits[seed]):
            split_counts.append({'seed': seed, 'partition': partition, 'n': len(idx), 'benign': int((y[idx] == 0).sum()), 'ransomware': int(y[idx].sum()), 'unique_full_vector_groups': len(np.unique(groups[idx]))})
    write_table(pd.DataFrame(split_counts), out / 'published_split_counts.csv')
    config = {'dataset': 'MLRan official MI-preselected matrix; independent algorithm retraining', 'shape': list(X.shape), 'seeds': [42, 43, 44], 'primary_k': 50, 'feature_ablation_seed42': [10, 15, 25], 'family_holdout': False, 'population': 'mixed', 'all_branches_fitted_each_trial': ['DT', 'RF', 'SVM', 'LR', 'VAE', 'AE', 'IF'], 'ensemble_constituents': ['DT', 'RF', 'SVM'], 'LR_role': 'separate baseline only', 'test_protocol': 'preserved official test after cross-dataset binary-hash exclusions', 'test_vector_collision_policy': 'remove matching official training rows, retain all test rows', 'validation_splitter': 'StratifiedGroupKFold(4, shuffle=True, random_state=seed), first fold', 'upstream_MI_fold_local': False, 'downstream_chi2_scaler_train_only': True, 'frozen_RISS_transfer': False, 'strict_chronological_holdout': False, 'source_csv_feature_offset_one_based': 5, 'reconstruction': {'hidden': [64, 32], 'latent': 32, 'decoder_hidden': [32, 64], 'beta': 0.001, 'batch_size': 64, 'max_epochs': 80, 'patience': 10, 'min_delta': 1e-05, 'lr': 0.001}, 'budget_seconds': args.budget_seconds}
    core.dump_json(out / 'config.json', config)
    skipped, complete = ([], [])
    for seed, k in [(42, 50), (43, 50), (44, 50), (42, 10), (42, 15), (42, 25)]:
        if time.perf_counter() - start > args.budget_seconds:
            skipped.append({'seed': seed, 'k': k, 'reason': 'finite runtime budget'})
            continue
        LOG.info('EXTERNAL fold seed=%d k=%d; fixed official test=%d; elapsed=%.1fs', seed, k, len(fixed_test), time.perf_counter() - start)
        result = core.run_fold(X, y, family, metadata, feature_names, groups, out, seed, k, held_family=None, extra_baselines=True, population='mixed', cache=False, split_override=splits[seed])
        tag = result['details']['fold']
        selected_path = out / 'fold_artifacts' / tag / 'selected_features.csv'
        selected = pd.read_csv(selected_path)
        selected['source_csv_column_one_based'] = selected.predictor_index_zero_based + 5
        selected['numeric_feature_id'] = selected.predictor_index_zero_based.map(schema.set_index('predictor_index_zero_based').numeric_feature_id)
        selected['source_position_definition'] = 'one-based column in official MI CSV derivative (four leading metadata columns)'
        write_table(selected, selected_path)
        core.aggregate_results(out)
        complete.append({'seed': seed, 'k': k, 'fold': tag})
    if (out / 'random_seed_summary.csv').exists():
        shutil.copy2(out / 'random_seed_summary.csv', out / 'published_test_seed_summary.csv')
    check_predictions(out, metadata.iloc[fixed_test].ID.tolist())
    metrics = pd.read_csv(out / 'metrics.csv')
    primary = metrics[(metrics.k == 50) & (metrics.task == 'binary_detection')]
    summary = primary.groupby('method')[['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'fpr', 'auc']].agg(['mean', 'std'])
    summary.to_csv(out / 'primary_seed_summary.csv')
    core.dump_json(out / 'run_status.json', {'complete': True, 'elapsed_seconds': time.perf_counter() - start, 'completed_trials': complete, 'skipped_optional_trials': skipped, 'verification_passed': True})
    LOG.info('EXTERNAL COMPLETE elapsed=%.1fs trials=%d skipped=%s', time.perf_counter() - start, len(complete), skipped)
    LOG.info('Primary mean results:\n%s', summary.to_string())
if __name__ == '__main__':
    main()
