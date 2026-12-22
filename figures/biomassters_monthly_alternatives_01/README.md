# Monthly figure alternatives

Each figure is available as PNG and PDF. Options 1 and 2 are in the parent `figures/` directory and included in `REPORT.tex`; options 3 and 4 remain here.

1. `../01_monthly_error_trajectory`: overall pooled teacher RMSE by month, with the middle 50% of per-chip RMSEs.
2. `../02_monthly_biomass_error_matrix`: monthly teacher RMSE by reference-biomass bin; colors show deviation from the same-bin annual pilot RMSE.
3. `03_one_chip_monthly_story`: twelve Sentinel-2 RGB images and their shared biomass map for one randomly selected test chip; labels show that chip's monthly RMSE.
4. `04_monthly_test_data_quality`: file availability and tracker cloud/invalid flags for all 2,773 test chips.

Options 1–3 are exploratory: the annual TerraMind teacher was evaluated on the same 80 test chips, selected with seed 234 from the 539 chips with files for all 12 months. A file can be cloudy or blank. This complete-file sample may not be representative of the full test set, and its RMSE should not be substituted for the full-set seasonal scores. The images are from multiple, unidentified reference years; months from one chip share its biomass map. Option 4 covers the full test split, and its tracker flag includes invalid as well as cloud-flagged pixels. No result establishes the cause of the seasonal RMSE difference.
