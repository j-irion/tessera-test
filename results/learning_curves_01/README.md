# Per-epoch learning curves at full and random-10% training

Extracted read-only on `siena09` (CPU only) from all completed one-month and spring (March–May) teacher and student runs at **full** and **random-10%** budgets (36 runs total). All runs use seed 234, 6,531 full-training chips or the first random 10% subset of 653 chips, and the fixed March validation and test splits.

Files:

- `learning_curves.csv` and `learning_curves.json`: per-epoch records with `train_loss_mse`, `train_rmse`, `val_rmse` and `lr_logged`. Every teacher's `best_curve_epoch` is verified to equal the saved `checkpoint__best.pth` epoch; every student's best epoch and `best_val_mse` are verified against `metrics.json`.
- Figures are in `figures/learning_curves_01/` (PNG and PDF), in four sets: `teacher_spring_*`, `student_spring_*`, `teacher_one_month_*` and `student_one_month_*`. Each shows full vs random-10% columns, validation RMSE vs GT (top row) and training RMSE (bottom row). Stars mark the selected best-validation checkpoint; panels autoscale independently.

## What is exact vs approximate

- **Validation RMSE:** exact per completed training epoch for all models (read from `[val]` blocks in teacher `train.log-0`—the final `[test]` block is excluded—or from student `history.json`). Teacher logs round validation RMSE to 0.001 Mg/ha. Teacher epoch 0 is evaluated on the initial pretrained encoder with the fresh head **before any training**; student `history.json` starts at epoch 1 after one training epoch. Note PANGAEA's trainer labels validation blocks with the upcoming loop index; we verified `checkpoint["epoch"]` equals our completed-epochs x-coordinate for every teacher.
- **Student training MSE/RMSE:** exact epoch means over all training batches from `history.json` (`train_rmse = sqrt(train_mse)`). For supervised students the training target is GT biomass; **for KD students it is the teacher's predictions** (teacher-only MSE, α=0), while `val_rmse` is always against GT.
- **Teacher training MSE/RMSE:** PANGAEA does not save an exact epoch-mean training loss, and its printed `MSE (avg)` is a 100-batch window. We used `Loss (avg)` at the **last logged batch of each epoch**, which is a sliding-window mean over the last `L` batches (`L = len(train_loader)`), ending 0–4 batches before the epoch boundary (the log interval is 5 batches). It covers >99.7% of the epoch's batches plus the 0–4 boundary-tail batches of the previous epoch; training was augmented with aligned rotations/reflections.

## Notable curve behavior visible in the data

- At full spring data, ResNet-50 teacher validation RMSE has transient spikes (up to 117.5 at epoch 21) and its ResNet-50 KD student spikes to 198.2 validation RMSE at epoch 29, never returning to its epoch-22 best (50.44) while its training RMSE against teacher predictions falls to ~15 by epoch 50. Best-checkpoint selection protected test metrics from these late-training spikes.
- At 10%, students (trained at LR 1e-4) rapidly reduce training loss (train RMSE ~20–30 for KD by epoch 50) while validation RMSE plateaus near ~52–55, indicating overfitting to the small subset/teacher targets. By contrast, SSL4EO and DOFA teachers trained at LR 1e-5 have training RMSE close to validation RMSE (~62–86) and fail to fit the small training set to low loss within 50 epochs, consistent with slow convergence at lower LR.
