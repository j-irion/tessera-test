# Spring residual plot alternatives

Each layout is available as PNG and PDF, separately for full spring training (`full`) and the first random 10% training subset (`random10`). All models are evaluated on the same March test chips; these are not annual teachers.

- `teacher_01`: larger teacher panels, with a common residual axis.
- `teacher_02`: teacher comparisons grouped by GT biomass range.
- `teacher_03`: horizontal teacher panels, with a common residual axis.
- `student_01`: larger supervised and KD student panels, with a common residual axis.
- `student_02`: student comparisons grouped by GT biomass range.

The `02` layouts use different residual-axis scales for different biomass ranges, but the scale for any given range is the same in its full and random-10% versions. The common scales in `01` match across budgets within a teacher or student set, but need not match between the teacher and student figures.

The boxes use reproducibly sampled pixels, so their quantiles are approximate. Residual means prediction minus GT; negative is underestimation. Exact student rates are in `results/biomassters_student_residuals_01/`.
