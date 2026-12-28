import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import plot_biomassters_student_residuals as plots


class StudentResidualPlotTest(unittest.TestCase):
    def test_plots_and_metadata_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / "source"; output = root / "figures"
            source.mkdir(); (source / "student_bias_summary.csv").write_text("completed\n")
            for budget in ("full", "random10"):
                folder = source / budget; folder.mkdir()
                for model in plots.MODELS:
                    data = {}; bins = []
                    for i in range(4):
                        data[f"truth_{i}"] = np.array([i*100., i*100.+5.])
                        data[f"residual_{i}"] = np.array([-100.*i-1, 2.])
                        bins.append({"sample_size": 2})
                    np.savez(folder / f"{model}.npz", **data)
                    (folder / f"{model}.json").write_text(json.dumps({"scope": "spring", "student": model,
                        "training_budget": budget, "bins": bins}))
            with patch.object(plots, "SOURCE", source), patch.object(plots, "OUTPUT", output), \
                 patch.object(plots.teacher_plots, "OUTPUT", root / "unused"):
                plots.main()
                for kind in ("01_student_panels", "02_biomass_panels"):
                    for budget in ("full", "random10"):
                        for ext in ("png", "pdf"): self.assertTrue((output / f"{kind}_{budget}.{ext}").is_file())
                with self.assertRaises(FileExistsError): plots.main()
                info = source / "full/supervised.json"; data = json.loads(info.read_text()); data["student"] = "dofa"
                info.write_text(json.dumps(data))
                with self.assertRaises(ValueError): plots.load()


if __name__ == "__main__": unittest.main()
