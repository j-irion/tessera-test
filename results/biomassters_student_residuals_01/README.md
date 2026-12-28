# Spring student signed residuals

Evaluated the supervised student and the five teacher-only KD students, each trained on the full spring training set (6,531 chips) or the first random 10% subset (653 chips). Each KD student, including a 10% student, uses its model's full-data teacher. All use seed 234 and the fixed March test set of 2,773 chips.

Residual is prediction minus reference biomass in Mg/ha. Negative is underestimation, positive is overestimation, and exact matches are neither. `overall_bias_rates.csv` contains exact all-pixel counts and percentages; `student_bias_summary.csv` contains exact per-reference-biomass-bin rates and mean residuals. The per-model JSON files include counts, approximate sampled quantiles, checkpoints and saved-vs-recomputed RMSE. The boxplot quantiles use up to 12,000 reproducibly sampled pixels per bin and are approximate. Every student's recomputed overall and per-bin RMSE was checked against its earlier saved evaluation.
