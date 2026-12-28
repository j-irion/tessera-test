import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_biomassters_temporal_mc_dropout as summary


class TemporalMCSummaryTest(unittest.TestCase):
    def test_summary_checks_scopes_and_test_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'run'; spring=root/'spring'; output=source/'summary'
            for budget in ('full','random10'):
                scopes=('one_month','spring','annual_march','annual_year') if budget=='full' else ('one_month','spring')
                for scope in scopes:
                    folder=(spring if scope=='spring' else source/scope)/budget; folder.mkdir(parents=True,exist_ok=True)
                    obs=30072 if scope=='annual_year' else 2773; n=obs*256*256
                    for model in summary.MODELS:
                        stats={'pixels':n//4,'deterministic_rmse':10.,'mc_mean_rmse':10.,'mc_mean_mae':7.,
                               'mean_dropout_std':1.,'std_abs_error_pearson_r':-.3}
                        item={'scope':scope,'teacher':model,'training_budget':budget,'mc_passes':30,'std_ddof':1,
                              'test_observations':obs,'overall':{**stats,'pixels':n},
                              'bins':[{'bin':label,**stats} for label in summary.LABELS]}
                        (folder/f'{model}.json').write_text(json.dumps(item))
            with patch.object(summary,'SOURCE',source),patch.object(summary,'SPRING',spring),patch.object(summary,'OUTPUT',output):
                summary.main()
                with (output/'temporal_mc_dropout_summary.csv').open() as f: self.assertEqual(len(list(csv.DictReader(f))),90)
                for budget in ('full','random10'):
                    for stem in ('mean_dropout_std','std_error_correlation'):
                        for ext in ('png','pdf'): self.assertTrue((output/f'{stem}_{budget}.{ext}').is_file())
                with self.assertRaises(FileExistsError): summary.main()
                path=source/'annual_year/full/dofa.json'; obj=json.loads(path.read_text()); obj['test_observations']=2773
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError): summary.load_results()
                summary.main(matched_only=True)
                with (source/'summary_march/temporal_mc_dropout_summary.csv').open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),75)


if __name__ == '__main__': unittest.main()
