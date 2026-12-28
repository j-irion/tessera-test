import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import plot_biomassters_residual_alternatives as plots


class ResidualAlternativesTest(unittest.TestCase):
    def test_scales_cover_both_budgets_and_all_whiskers(self):
        groups = []
        for budget, shift in (("full", 0), ("random10", -20)):
            group = []
            for model in ("ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"):
                samples = [(np.array([i, i]), np.array([shift - 100*i, shift + 1])) for i in range(4)]
                group.append((budget, model, {}, samples))
            groups.append(group)
        common, per_bin = plots.axis_limits(groups)
        for i, bounds in enumerate(per_bin):
            self.assertLess(bounds[0], 0); self.assertGreater(bounds[1], 0)
            for group in groups:
                for _, _, _, samples in group:
                    lo, hi = np.quantile(samples[i][1], [.05, .95])
                    self.assertLess(bounds[0], lo); self.assertGreater(bounds[1], hi)
                    self.assertLess(common[0], lo); self.assertGreater(common[1], hi)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "alternatives"
            with patch.object(plots, "OUTPUT", root), patch.object(plots, "load", return_value=groups):
                plots.main()
                for layout in ("01_teacher_panels", "02_biomass_panels", "03_horizontal_panels"):
                    for budget in ("full", "random10"):
                        for ext in ("png", "pdf"):
                            self.assertTrue((root / f"{layout}_{budget}.{ext}").is_file())
                with self.assertRaises(FileExistsError): plots.main()


if __name__ == "__main__": unittest.main()
