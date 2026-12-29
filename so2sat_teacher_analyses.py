#!/usr/bin/env python3
"""Run the original mSo2Sat analyses for a new TerraMind teacher."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys


ARCHIVED_CHARACTERIZATION = Path('/home/irion/pangaea-archive/siena12/pangaea-bench/characterize_pangaea_features.py')


def validate_manifest(path, size):
    data = json.loads(path.read_text())
    indices = data['indices']
    if (not isinstance(indices, list) or len(indices) != size
            or data['target_size'] != size
            or any(type(index) is not int or index < 0 for index in indices)
            or len(set(indices)) != size):
        raise ValueError(f'invalid selection manifest: {path}')


def selection(checkpoint, run_root):
    paths = [run_root / 'silhouette-selection' / 'mso2sat' / 'terramind',
             run_root / 'softlabel-kmeans-selection' / 'mso2sat' / 'terramind',
             *(run_root / 'selections50' / method / 'mso2sat' / 'terramind' for method in ('cs', 'sp'))]
    for path in paths:
        if path.exists():
            raise FileExistsError(f'refusing existing selection result directory: {path}')

    import select_silhouette_subsets as shared
    import select_softlabel_kmeans_prototypes as sp
    import run_cs_sp_50pct_siena09 as old50

    shared.SPECS['mso2sat'][2]['terramind'] = str(checkpoint)
    shared.fix_seed(234)
    shared.run('mso2sat', 'terramind', run_root / 'silhouette-selection', batch=4, workers=4, block=128, smoke=False)
    shared.fix_seed(234)
    sp.run('mso2sat', 'terramind', run_root / 'softlabel-kmeans-selection', batch=4, workers=4, temperature=8, smoke=False)
    old50.RUNS = run_root
    shared.fix_seed(234)
    ids, id_type = old50.source('mso2sat')
    for method in ('cs', 'sp'):
        old50.select(method, 'mso2sat', 'terramind', ids, id_type, run_root / 'selections50')

    for path, size in zip((paths[0] / 'top10.json', paths[1] / 'prototype10.json',
                           paths[2] / 'selected_indices.json', paths[3] / 'selected_indices.json'),
                          (1904, 1904, 9497, 9497)):
        validate_manifest(path, size)


def representation(checkpoint, run_root):
    output = run_root / 'representation'
    result_dir = output / 'mso2sat' / 'terramind-large-after'
    if result_dir.exists():
        raise FileExistsError(f'refusing existing representation result directory: {result_dir}')
    name = 'characterize_pangaea_features'
    spec = importlib.util.spec_from_file_location(name, ARCHIVED_CHARACTERIZATION)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.CKPTS['terramind-large']['mso2sat'] = Path(checkpoint)
    module.fix_seed(234)
    module.run('mso2sat', 'teacher', 'terramind-large', 'after', output, batch=4, workers=4, block=128)
    metrics_path = result_dir / 'metrics.json'
    metrics = json.loads(metrics_path.read_text())
    knn = metrics['test']['knn_train_bank']['top1_accuracy']
    silhouette = metrics['test']['cosine_silhouette']
    if (not isinstance(knn, (int, float)) or not math.isfinite(knn) or not 0 <= knn <= 1
            or not isinstance(silhouette, (int, float)) or not math.isfinite(silhouette)):
        raise ValueError(f'invalid representation metrics: {metrics_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', choices=('selection', 'representation'))
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('run_root', type=Path)
    args = parser.parse_args()
    if args.analysis == 'selection':
        selection(args.checkpoint, args.run_root)
    else:
        representation(args.checkpoint, args.run_root)


if __name__ == '__main__':
    main()
