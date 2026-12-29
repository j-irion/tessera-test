import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import plot_learning_curves as plots


class PlotLearningCurvesTest(unittest.TestCase):
    def test_generates_four_figure_pairs_and_refuses_overwrite(self):
        runs = []
        models = {
            ("teacher", "spring"): ("ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"),
            ("teacher", "one_month"): ("ssl4eo", "dofa", "terramind"),
            ("student", "spring"): ("supervised", "ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"),
            ("student", "one_month"): ("supervised", "ssl4eo", "dofa", "terramind"),
        }
        for (kind, period), ms in models.items():
            for budget in ("full", "random10"):
                for m in ms:
                    points = [{"epoch": e, "val_rmse": 100 - e, "train_rmse": 90 - e, "train_loss_mse": (90-e)**2, "lr_logged": 1e-4}
                              for e in range(0 if kind == "teacher" else 1, 51)]
                    runs.append({"kind": kind, "training_period": period, "model": m, "training_budget": budget,
                                 "initial_lr": 1e-4, "best_curve_epoch": 25, "best_val_rmse": 75, "points": points})
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "curves.json"; data.write_text(json.dumps({"runs": runs}))
            out = Path(tmp) / "figs"
            with patch.object(plots, "DATA", data), patch.object(plots, "OUT", out):
                plots.main()
                with self.assertRaises(FileExistsError): plots.main()
            self.assertEqual(len(list(out.glob("*.png"))), 4)
            self.assertEqual(len(list(out.glob("*.pdf"))), 4)


if __name__ == "__main__": unittest.main()
