# Numeric values behind the spring residual boxplots

Residual is prediction minus reference biomass (GT) in Mg/ha; negative means underestimation and positive means overestimation. These are the **spring-trained** teachers and students evaluated on the fixed March test set of 2,773 chips. All five teachers (SSL4EO, DOFA, TerraMind, ResNet-50, ConvNeXt-XL) and the supervised and five KD students are included at full training and the first random-10% budget.

Files:

- `residual_vs_gt_biomass_tables.pdf`: four-page landscape PDF. Pages 1–2 are teachers (full and 10%); pages 3–4 are students (full and 10%). Each page shows exact mean residual across all pixels, median and IQR (the box), and the 5th–95th percentile whisker range.
- `teacher_full_residual_values.png` and the matching `teacher_random10_`, `student_full_`, `student_random10_` PNGs: the same pages as standalone images for easy sharing.
- `residual_boxplot_summary.csv`: long-form table (88 rows: model × budget × GT bin) with exact pixel counts, exact mean residual, sample quantiles (5th, 25th, median, 75th, 95th, IQR), exact under/over/equal percentages and overall RMSE.
- `teacher_residual_by_gt_bin_wide.csv` and `student_residual_by_gt_bin_wide.csv`: spreadsheet-friendly tables with one row per model, training budget and metric.

Exact means and under/over rates use all test pixels in each reference-biomass bin (total 181,731,328 pixels). The quantiles match the boxplots and use up to 12,000 uniformly sampled pixels per GT bin, so they are approximate. All numbers were verified against the saved figure samples and archived summaries.
