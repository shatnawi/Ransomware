from pathlib import Path
import json
import numpy as np
import pandas as pd
NONFEATURE_COLUMNS = {'sample_id', 'sample_type', 'family_label', 'type_label'}

def load_mlran(root=None, representation='MI', exclude_sources=(), deduplicate_sha256=False):
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    representation = representation.upper()
    suffix, mapping_file = {'MI': ('MI_01', 'MI_selected_feature_names_dic.json'), 'RFE': ('RFE', 'RFE_selected_feature_names_dic.json')}[representation]
    mapping = json.loads((root / mapping_file).read_text())
    labels = pd.read_csv(root / 'MLRan_labels.csv').set_index('sample_id')
    metadata = pd.read_csv(root / 'mlran_dataset_metadata.csv').set_index('sample_id')
    if not labels.index.is_unique or not metadata.index.is_unique:
        raise ValueError('Nonunique sample_id in label/metadata files')
    if set(labels.index) != set(metadata.index):
        raise ValueError('Label and metadata sample sets differ')
    if not labels.equals(metadata.loc[labels.index, labels.columns]):
        raise ValueError('Labels disagree with metadata')
    result = {'feature_names': mapping}
    expected_features = None
    for split in ('train', 'test'):
        path = root / f'MLRan_X_{split}_{suffix}.csv'
        header = pd.read_csv(path, nrows=0).columns.tolist()
        features = [c for c in header if c not in NONFEATURE_COLUMNS]
        if set(features) != set(mapping):
            raise ValueError(f'Unexpected feature schema: {path.name}')
        if expected_features is not None and features != expected_features:
            raise ValueError('Train and test feature order differs')
        expected_features = features
        dtype = {c: 'int64' if c == 'sample_id' else 'uint8' for c in header}
        frame = pd.read_csv(path, dtype=dtype)
        if not frame.sample_id.is_unique:
            raise ValueError(f'Nonunique sample_id in {path.name}')
        ids = frame.sample_id.to_numpy(copy=True)
        aligned_labels = labels.loc[ids]
        for col in ('sample_type', 'family_label', 'type_label'):
            if col in frame and (not np.array_equal(frame[col], aligned_labels[col])):
                raise ValueError(f'Embedded label mismatch: {path.name}:{col}')
        aligned_meta = metadata.loc[ids].copy()
        keep = ~aligned_meta.source.isin(exclude_sources)
        if deduplicate_sha256:
            remaining = aligned_meta.loc[keep]
            keep.loc[remaining.index] &= ~remaining.sha256.duplicated()
        positions = np.flatnonzero(keep.to_numpy())
        X = frame.iloc[positions][features].copy()
        X.index = pd.RangeIndex(len(X))
        if X.isna().any().any() or (X.to_numpy() > 1).any():
            raise ValueError('Behavioral features must be complete binary values')
        ids = ids[positions]
        result[split] = {'X': X, 'y': labels.loc[ids, 'sample_type'].to_numpy(dtype=np.uint8), 'sample_id': ids, 'metadata': metadata.loc[ids].reset_index()}
    a, b = (result['train'], result['test'])
    if set(a['sample_id']) & set(b['sample_id']):
        raise ValueError('Sample IDs cross train/test')
    if set(a['metadata'].sha256) & set(b['metadata'].sha256):
        raise ValueError('Sample SHA-256 hashes cross train/test')
    return result
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--representation', choices=['MI', 'RFE'], default='RFE')
    parser.add_argument('--exclude-elderan', action='store_true')
    parser.add_argument('--deduplicate-sha256', action='store_true')
    args = parser.parse_args()
    dataset = load_mlran(representation=args.representation, exclude_sources=('elderan',) if args.exclude_elderan else (), deduplicate_sha256=args.deduplicate_sha256)
    for split in ('train', 'test'):
        part = dataset[split]
        print(split, part['X'].shape, {int(k): int(v) for k, v in zip(*np.unique(part['y'], return_counts=True))})
