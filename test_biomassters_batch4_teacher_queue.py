import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('run_biomassters_teachers.sh')


class Batch4TeacherQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.project = self.home / 'tessera-test'
        self.pangaea = self.home / 'pangaea-bench'
        (self.pangaea / '.venv/bin').mkdir(parents=True)
        (self.pangaea / '.venv/bin/python').symlink_to(sys.executable)
        (self.pangaea / '.venv/bin/activate').write_text('')
        (self.pangaea / 'env.sh').write_text('')
        for name in ('TerraMind_v1_large.pt', 'B13_vitl16_mae_ep99.pth', 'DOFA_ViT_large_e100.pth'):
            path = self.pangaea / 'pretrained_models' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for name in ('resnet50_a1.safetensors', 'convnext_xlarge.safetensors'):
            path = self.project / 'data/pretrained_cnn_01' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.bin = self.home / 'bin'
        self.bin.mkdir()
        for name in ('python', 'torchrun'):
            path = self.bin / name
            path.write_text('#!/bin/bash\nprintf "%s\\n" "$0 $*" >> "$CALLS"\n')
            path.chmod(0o755)
        self.calls = self.home / 'calls'
        self.env = dict(os.environ, HOME=str(self.home), PATH=f'{self.bin}:{os.environ["PATH"]}', CALLS=str(self.calls))

    def prepare(self, relative):
        data = self.project / 'data' / relative
        data.mkdir(parents=True, exist_ok=True)
        (data / 'ready.json').write_text(json.dumps({'statistics': {'mean': [2]*11, 'std': [3]*11}}))
        for split in ('train', 'val', 'test'):
            (data / f'{split}_Data_list.csv').write_text('header\n')
        return data

    def run_script(self, *args):
        return subprocess.run(['bash', str(SCRIPT), *map(str, args)], env=self.env, text=True, capture_output=True)

    def test_all_requested_variants(self):
        variants = [('terramind', 'one_month', s, data, s != 'original') for s, data in [
            ('original', 'biomassters_paper_01'), ('full', 'biomassters_paper_01'),
            ('random10', 'biomassters_random10_teacher_train_01'), ('median90', 'biomassters_median90_train_01')]]
        variants += [('terramind', 'three_month', s, f'biomassters_3month_01/{s}', True) for s in ('full', 'random10', 'median90')]
        variants += [('terramind', mode, f'random10_{i:02}', f'biomassters_terramind_folds_01/{mode}/random10_{i:02}', True)
                     for mode in ('one_month', 'three_month') for i in range(2, 11)]
        variants += [(model, 'year', 'full', 'biomassters_year_seasons_01/teacher', True)
                     for model in ('terramind', 'ssl4eo', 'dofa', 'resnet50', 'convnext_xl')]
        self.assertEqual(len(variants), 30)
        for n, (model, mode, subset, relative, regularized) in enumerate(variants):
            with self.subTest(model=model, mode=mode, subset=subset):
                data = self.prepare(relative)
                root = self.home / f'run{n}'
                self.calls.unlink(missing_ok=True)
                result = self.run_script('--batch4', model, mode, subset, root)
                self.assertEqual(result.returncode, 0, result.stderr)
                smoke, train = self.calls.read_text().splitlines()
                self.assertIn(f'{model} --real --data {data}', smoke)
                self.assertIn('--batch-size 4', smoke)
                self.assertEqual('--year' in smoke, mode == 'year')
                self.assertEqual('--three-month' in smoke, mode == 'three_month')
                self.assertIn(f'dataset.root_path={data}', train)
                self.assertIn('dataset.data_mean.optical=[2,2,2,2,2,2,2,2,2,2,2]', train)
                self.assertIn('dataset.data_std.optical=[3,3,3,3,3,3,3,3,3,3,3]', train)
                self.assertIn('batch_size=4', train)
                self.assertIn('optimizer.lr=1e-5', train)
                self.assertEqual('EarlyStoppingRegTrainer' in train, regularized)
                self.assertTrue((root / model / 'launcher.log').is_file())

    def test_invalid_and_existing_roots_fail_closed(self):
        self.prepare('biomassters_paper_01')
        root = self.home / 'existing'
        root.mkdir()
        for args in [('--batch4', 'terramind', 'one_month', 'full', root),
                     ('--batch4', 'ssl4eo', 'one_month', 'full', self.home / 'new'),
                     ('--batch4', 'terramind', 'year', 'random10', self.home / 'new'),
                     ('--batch4', 'terramind', 'one_month', 'full', 'relative')]:
            self.assertNotEqual(self.run_script(*args).returncode, 0)
        self.assertFalse(self.calls.exists())
        self.assertEqual(list(root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
