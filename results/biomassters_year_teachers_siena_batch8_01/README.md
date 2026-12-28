# Full-year Siena teacher evaluations

These are the completed SSL4EO and DOFA seasonal evaluations from `data/runs/biomassters_year_teachers_siena_batch8_01/evaluation/` on siena09, copied without modification. Both use seed 234, batch size 8, learning rate 1e-5, the same full-year training/validation/test data, and the best validation checkpoint. Annual test inputs are individual monthly images; images from the same chip share a reference map.

The full-year TerraMind baseline is archived separately in `results/biomassters_year_seasons_eval_01/results.json`. The three teachers share the same seasonal test pixel counts and observations; TerraMind used learning rate 1e-4. Seasonal RMSEs are pooled over the available test chip-month pixels, not averaged over per-chip RMSEs.
