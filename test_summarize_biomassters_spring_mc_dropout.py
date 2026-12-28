import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_biomassters_spring_mc_dropout as summary


class MCSummaryTest(unittest.TestCase):
    def test_summary_requires_all_models_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'run'; output=source/'summary'; source.mkdir()
            for budget in ('full','random10'):
                folder=source/budget; folder.mkdir()
                for name in summary.MODELS:
                    stats={'pixels': 100, 'deterministic_rmse': 10., 'mc_mean_rmse': 9.9, 'mc_mean_mae': 7.,
                           'mean_dropout_std': 2., 'std_abs_error_pearson_r': .3}
                    obj={'teacher':name, 'training_budget':budget, 'mc_passes':30, 'test_observations':2773, 'std_ddof':1,
                         'overall':{**stats, 'pixels':400}, 'bins':[{'bin':label,**stats} for label in summary.LABELS]}
                    (folder/f'{name}.json').write_text(json.dumps(obj)); (folder/f'{name}.npz').write_bytes(b'present')
            with patch.object(summary,'SOURCE',source),patch.object(summary,'OUTPUT',output):
                summary.main()
                with (output/'mc_dropout_summary.csv').open() as f: self.assertEqual(len(list(csv.DictReader(f))),50)
                for stem in ('01_mean_dropout_std','02_std_error_correlation'):
                    for ext in ('png','pdf'): self.assertTrue((output/f'{stem}.{ext}').is_file())
                with self.assertRaises(FileExistsError): summary.main()
                (source/'full/ssl4eo.npz').unlink()
                with self.assertRaises(FileNotFoundError): summary.load_results()


if __name__ == '__main__': unittest.main()
