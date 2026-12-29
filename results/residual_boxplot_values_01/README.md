# Spring residual boxplot values used in REPORT.tex

`REPORT.tex` now includes the four chosen alternative figures—teacher and student residual panels for full and random-10% spring training—and places a LaTeX table directly below each figure. Each table reports exact mean residual (all test pixels), median [Q25, Q75] (the box), and [5th, 95th] percentiles (the whiskers) for the four GT biomass ranges. Residual is prediction minus GT in Mg/ha.

- `figure_table_sections.tex`: the generated figure-plus-table LaTeX blocks (also embedded inline in `REPORT.tex` for easy Overleaf copying).
- `residual_boxplot_summary.csv`: all 88 model × budget × GT-bin rows with exact counts, exact mean residual, sample quantiles and exact under/over/equal percentages.
- `teacher_residual_by_gt_bin_wide.csv` and `student_residual_by_gt_bin_wide.csv`: spreadsheet-friendly summaries.

Means and percentages use all March test pixels (181,731,328 total). Quantiles use the same up-to-12,000-pixel samples per bin as the figures, so they are approximate. All numbers were verified against the saved evaluation JSON/NPZ files and archived bias summaries. The four figures are copied into the main `figures/` folder as `teacher_residual_panels_full`, `teacher_residual_panels_10pct`, `student_residual_panels_full` and `student_residual_panels_10pct` (PDF and PNG), with the alternatives folder left intact.
