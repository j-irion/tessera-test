import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import so2sat_teacher_analyses as analyses


def write_manifest(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'indices': list(range(size)), 'target_size': size}))


class TeacherAnalysesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / 'teacher.pth'

    def test_manifest_validation(self):
        path = self.root / 'manifest.json'
        write_manifest(path, 3)
        analyses.validate_manifest(path, 3)
        for data in ({'indices': [0, 1, 1], 'target_size': 3},
                     {'indices': [0, 1], 'target_size': 3},
                     {'indices': [0, 1, 2], 'target_size': 2},
                     {'indices': [0, 1, '2'], 'target_size': 3},
                     {'indices': [], 'target_size': 0}):
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                analyses.validate_manifest(path, 3)

    def test_selection_calls_and_manifests(self):
        calls = []
        shared = types.ModuleType('select_silhouette_subsets')
        shared.SPECS = {'mso2sat': ('dataset', None, {'terramind': 'old'})}
        shared.fix_seed = lambda seed: calls.append(('seed', seed))
        def shared_run(*args, **kwargs):
            calls.append(('cs10', args, kwargs, shared.SPECS['mso2sat'][2]['terramind']))
            write_manifest(args[2] / 'mso2sat/terramind/top10.json', 1904)
        shared.run = shared_run
        sp = types.ModuleType('select_softlabel_kmeans_prototypes')
        def sp_run(*args, **kwargs):
            calls.append(('sp10', args, kwargs))
            write_manifest(args[2] / 'mso2sat/terramind/prototype10.json', 1904)
        sp.run = sp_run
        old50 = types.ModuleType('run_cs_sp_50pct_siena09')
        def source(dataset):
            calls.append(('source', dataset, old50.RUNS))
            return [42], 'indices'
        old50.source = source
        def select(*args):
            calls.append(('select', args))
            write_manifest(args[5] / args[0] / 'mso2sat/terramind/selected_indices.json', 9497)
        old50.select = select
        modules = {m.__name__: m for m in (shared, sp, old50)}
        with patch.dict(sys.modules, modules):
            analyses.selection(self.checkpoint, self.root)
        self.assertEqual(calls, [
            ('seed', 234),
            ('cs10', ('mso2sat', 'terramind', self.root / 'silhouette-selection'), {'batch': 4, 'workers': 4, 'block': 128, 'smoke': False}, str(self.checkpoint)),
            ('seed', 234),
            ('sp10', ('mso2sat', 'terramind', self.root / 'softlabel-kmeans-selection'), {'batch': 4, 'workers': 4, 'temperature': 8, 'smoke': False}),
            ('seed', 234), ('source', 'mso2sat', self.root),
            *[('select', (method, 'mso2sat', 'terramind', [42], 'indices', self.root / 'selections50')) for method in ('cs', 'sp')],
        ])

    def test_selection_refuses_each_existing_result_before_import(self):
        for path in ('silhouette-selection/mso2sat/terramind', 'softlabel-kmeans-selection/mso2sat/terramind',
                     'selections50/cs/mso2sat/terramind', 'selections50/sp/mso2sat/terramind'):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / path).mkdir(parents=True)
                with self.assertRaises(FileExistsError):
                    analyses.selection(self.checkpoint, root)

    def test_representation_calls_and_metrics(self):
        module = types.SimpleNamespace(CKPTS={'terramind-large': {'mso2sat': 'old'}}, fix_seed=Mock())
        def run(*args, **kwargs):
            self.assertEqual(module.CKPTS['terramind-large']['mso2sat'], self.checkpoint)
            self.assertEqual(args, ('mso2sat', 'teacher', 'terramind-large', 'after', self.root / 'representation'))
            self.assertEqual(kwargs, {'batch': 4, 'workers': 4, 'block': 128})
            path = args[4] / 'mso2sat/terramind-large-after/metrics.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'test': {'knn_train_bank': {'top1_accuracy': 0.75}, 'cosine_silhouette': -0.1}}))
        module.run = Mock(side_effect=run)
        spec = types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=Mock()))
        with patch.object(analyses.importlib.util, 'spec_from_file_location', return_value=spec) as locate, \
             patch.object(analyses.importlib.util, 'module_from_spec', return_value=module), \
             patch.dict(sys.modules):
            analyses.representation(self.checkpoint, self.root)
        locate.assert_called_once_with('characterize_pangaea_features', analyses.ARCHIVED_CHARACTERIZATION)
        module.fix_seed.assert_called_once_with(234)
        module.run.assert_called_once()
        with self.assertRaises(FileExistsError):
            analyses.representation(self.checkpoint, self.root)

    def test_representation_rejects_invalid_metrics(self):
        for knn, silhouette in ((float('nan'), 0.1), (1.1, 0.1), (0.5, float('inf'))):
            with self.subTest(knn=knn, silhouette=silhouette), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                module = types.SimpleNamespace(CKPTS={'terramind-large': {}}, fix_seed=Mock())
                def run(*args, **kwargs):
                    path = args[4] / 'mso2sat/terramind-large-after/metrics.json'
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps({'test': {'knn_train_bank': {'top1_accuracy': knn}, 'cosine_silhouette': silhouette}}))
                module.run = run
                spec = types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=Mock()))
                with patch.object(analyses.importlib.util, 'spec_from_file_location', return_value=spec), \
                     patch.object(analyses.importlib.util, 'module_from_spec', return_value=module), \
                     patch.dict(sys.modules), self.assertRaises(ValueError):
                    analyses.representation(self.checkpoint, root)


if __name__ == '__main__':
    unittest.main()
