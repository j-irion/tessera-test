import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_residual_boxplots as summary


class ResidualBoxplotSummaryTest(unittest.TestCase):
    def test_chosen_figures_and_matching_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with patch.object(summary, "OUT", out):
                summary.main()
                with self.assertRaises(FileExistsError): summary.main()
            tex = (out / "figure_table_sections.tex").read_text()
            self.assertEqual(tex.count(r"\begin{figure}[H]"), 4)
            self.assertEqual(tex.count(r"\begin{table}[H]"), 4)
            stems = ("teacher_residual_panels_full", "teacher_residual_panels_10pct",
                     "student_residual_panels_full", "student_residual_panels_10pct")
            chunks = tex.split(r"\begin{figure}[H]")[1:]
            self.assertEqual(len(chunks), 4)
            for stem, chunk in zip(stems, chunks):
                self.assertIn(f"figures/{stem}.pdf", chunk)
                self.assertLess(chunk.index(f"figures/{stem}.pdf"), chunk.index(r"\begin{table}[H]"))
                self.assertLess(chunk.index(r"\end{figure}"), chunk.index(r"\begin{table}[H]"))
            self.assertEqual(tex.count(r"\multicolumn{5}{@{}l}"), 12)
            with (out / "residual_boxplot_summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 88)
            self.assertIn("11.3 & -17.6 & -72.9 & -172.8", tex)
            self.assertIn("11.4 & -21.6 & -87.1 & -197.2", tex)

    def test_pixel_total(self):
        group = summary.load_group("teacher", "full", "ssl4eo")
        self.assertEqual(sum(r["pixels"] for r in group), 181731328)


if __name__ == "__main__": unittest.main()
