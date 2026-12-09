# BioMassters paper-teacher fine-tuning

## Time-series experiment (stopped)

The time-series queue was stopped at the user's request during its first SSL4EO epoch; its checkpoint, logs and prepared data are preserved. It used all available monthly Sentinel-2 imagery from the original 12-month window, without geographic holdout and without additional augmentation. The same pretrained ViT-L teachers and their respective original m-So2Sat optimizer settings described below are retained. The official BioMassters chip splits are used, including chips without month 06 as long as they have at least one optical image. Sentinel-1 is not used.

The PANGAEA BioMassters loader fills missing months with zeros but does not correctly mark them as missing. `biomassters_temporal.py` explicitly records optical-month availability and uses the same trainable encoder for each available month; output features are averaged with a missing-month mask before a shared UPerNet regression decoder. Mean aggregation is permutation invariant: it uses the set of available observations but does not model month ordering. MSE is used for dense biomass regression, and best checkpoints are selected by validation MSE. Activation checkpointing limits GPU memory but adds computation. This temporal decoder is an adaptation, not the classification head used in the paper.

`prepare_biomassters_timeseries_data.py` extracts all available optical months from the verified archives into a new dataset directory, preserves the existing labels through read-only use of symlinked directories, and computes input mean and standard deviation across all available training images only. `run_biomassters_timeseries_teachers.sh` runs real-data GPU smoke tests, then fine-tunes SSL4EO, DOFA and TerraMind sequentially using their existing teacher-specific learning rates and batch sizes. `run_biomassters_timeseries_pipeline.sh` waits for preparation to complete and stops on failures. All time-series outputs are separate from the stopped run and existing results.

The use of 12 monthly frames requires substantially more compute than the single-month run. Validation and test splits remain the official BioMassters splits; this is not a geographic-transfer experiment.

## One-seed regression KD and random subsets

`run_biomassters_kd_random.sh` runs full-data supervised and teacher-only KD baselines first, then 50% and 10% random-subset students. It uses seed 234 for subset selection, initialization and training; one subset per budget, not the paper's repeated folds. Both subsets are uniformly sampled without replacement from the 6,531 March training chips, are disjoint (3,265 and 653 chips), and are reused across teachers and supervised controls. Validation and test splits remain unchanged. No biomass bins or stratification are used.

The randomly initialized `mobilenetv3_large_075` feature encoder has a small multiscale spatial decoder and 10 Sentinel-2 spectral input bands (excluding cloud probability). This is an adaptation of the paper's classification student, not its original classifier. Both supervised and teacher-only students use pixelwise MSE, no augmentation, 50 epochs, batch size 8, AdamW LR 1e-4/weight decay 0.05, and the paper's 60%/90% iteration-based decays. Student checkpoints are selected by validation MSE and evaluated on the fixed test set. The supervised objective uses reference maps; teacher-only KD uses raw continuous predictions from each full-data **regularized** teacher's best-validation checkpoint. Classification softmax and temperature are not used. No mixed KD objective is run.

`biomassters_kd.py` stores seed-specific manifests, full-training teacher prediction caches, student histories, checkpoints and metrics under `data/runs/biomassters_kd_random_seed234_01/`; it refuses to overwrite an existing run. Cache files are completed before use and checked against the exact training-chip order. Smaller subsets train for the same number of epochs and therefore receive fewer optimizer updates. There is no automatic training resume after interruption; preserve partial outputs and investigate before launching another run.

For full subset replication, `prepare_biomassters_kd_folds.py` reuses the initial `random50` and `random10` manifests, creates the complementary 50% half and nine additional 10% folds, and records the exact ordered chip IDs and checksums in `replication_plan.json`. Within each budget the folds are disjoint and cover all training chips exactly once; folds from the two different budgets necessarily overlap. The original seed 234 and the same full-data teachers are retained. The manifests are also versioned in `manifests/biomassters_random_seed234_01/`. Each subset training command checks its manifest against the saved SHA-256. `run_biomassters_kd_remaining_folds.sh` waits for the initial queue and verifies all twelve baseline runs completed before launching the 40 remaining supervised/KD runs. One training seed is used, not multiple initialization seeds.

To rerun an exact subset without overwriting existing results, choose a **new** run directory, copy the versioned manifests there, and set `BIOMASSTERS_KD_RUN` to that directory. From `~/pangaea-bench`, set `PYTHONPATH=$PWD:$HOME/tessera-test`, then run `.venv/bin/python ~/tessera-test/biomassters_kd.py train supervised random10_02`, for example. For a KD run, first create its full-training teacher cache in that new directory with `biomassters_kd.py cache <teacher>`, then run `biomassters_kd.py train <teacher> random10_02`. The manifest checksum, split membership and teacher-cache ordering are validated before training.

## Median-above-90 teacher experiment

`prepare_biomassters_median90.py` selects training chips whose median reference biomass is strictly above 90 Mg/ha (668 chips), saves the exact IDs and medians, and computes optical normalization statistics using only those chips. It keeps the original 1,640 validation and 2,773 test chips unchanged and stores a separate dataset view in `data/biomassters_median90_train_01/`. The exact split lists, median manifest and statistics are versioned in `manifests/biomassters_median90_train_01/`. The rule uses reference biomass labels from the entire original training pool; it is not a label-free selection method. Validation/test targets are not used to select training chips.

`run_biomassters_teachers.sh --median90` starts SSL4EO, DOFA and TerraMind from their pretrained weights, with the same model-specific settings, augmentation, early stopping and seed 234 as the full-data regularized teacher runs. Outputs are isolated under `data/runs/biomassters_median90_teachers_01/` and existing runs are never overwritten. The subset is 668 chips, not exactly the 653-chip random student subsets; no random-subset teachers have been trained. Normalization uses subset-only statistics, so comparison with the full-data teachers also changes input normalization. Full validation/test distributions remain unchanged.

## Single-month regularization experiment

`run_biomassters_teachers.sh --regularized` starts new SSL4EO, DOFA and TerraMind runs without modifying the completed single-month baselines. All three use random right-angle rotations and reflections applied identically to Sentinel-2 inputs and the biomass map before preprocessing; validation and test inputs are not augmented. All retain their paper-run AdamW weight decay, batch size, learning rate, scheduler and 50-epoch maximum. Each model is validated every epoch and stops after 10 consecutive completed epochs without validation MSE improvement, preserving the best-validation checkpoint. This changes TerraMind's validation interval from five epochs to one; report it as an intentional change. Test scores are for final evaluation, not regularization selection.

## Single-month continuation

`run_biomassters_teachers.sh --resume-ssl /path/to/checkpoint__best.pth` continues the saved SSL4EO run and then starts DOFA and TerraMind sequentially, with outputs in the separate `data/runs/biomassters_singlemonth_continue_01/` directory. PANGAEA saves its best checkpoint before training the labeled epoch but its loader resumes at `epoch + 1`; `adjust_pangaea_resume.py` verifies the optimizer update count and writes a new checkpoint with the corrected epoch boundary, preserving the original and the optimizer/scheduler state. PANGAEA does not save all random-number-generator state, so the resumed training is not bit-for-bit identical to an uninterrupted run.

## Single-month setup

## Scope and provenance

BioMassters is a separate dataset from HyBiomass: Finnish Sentinel-1/Sentinel-2 imagery and dense lidar-calibrated above-ground biomass labels. Do not mix it with `data/prepared/` or previous runs. This setup uses the original full 80/20 train/validation and official test split metadata from the IBM-NASA BioMassters release, restricted to chips with the same available Sentinel-2 month 06; no Sentinel-1 is used. It is not a full multi-temporal BioMassters reproduction.

The paper describes teacher fine-tuning through PANGAEA, but does not state every teacher hyperparameter. These settings are taken from the saved **m-So2Sat teacher configurations** on siena09: TerraMind `so2sat-terramind-large-nested-n19000/.../configs/config.yaml`, DOFA `pangaea-archive/siena01/pangaea-runs/dofa-large-mso2sat/.../configs/config.yaml`, and SSL4EO `pangaea-archive/siena12/pangaea-runs/ssl4eo-vitl-mso2sat/.../configs/config.yaml`. They use pretrained ViT-L/16 weights, full encoder fine-tuning, seed 234, FP32, 50 epochs, AdamW weight decay 0.05, LR decays at 60% and 90%, and resizing/band filtering/mean-std normalization/band padding without augmentation. TerraMind uses batch 8, LR 1e-4 and validation every 5 epochs; DOFA and SSL4EO use batch 4, LR 1e-5 and validation every epoch. These teacher parameters differ from each other and should not be confused with the paper's student protocol.

Classification cannot be replicated literally for biomass: use the same encoder/preprocessing structure with a PANGAEA spatial UPerNet regression decoder and MSE loss; select the checkpoint by validation MSE rather than classification accuracy. Compute mean/std exclusively from the selected training chips (the bundled BioMassters config contains zero standard deviations and is unsuitable for mean/std normalization). Missing input bands are zero-padded by PANGAEA after normalization. The saved source runs' checkpoint-writing frequency differs; this setup keeps the best and final checkpoints without writing a full optimizer checkpoint every epoch, which does not change optimization. Evaluator uses whole-image inference after the paper-style resize. Document these adaptations in any publication.

The PANGAEA BioMassters loader otherwise silently replaces missing monthly imagery with zeros and applies `nan_to_num` to biomass targets. We therefore exclude chips missing the selected S2 month and refuse to train if the prepared targets contain masked or non-finite pixels; do not silently treat missing targets as zero. Check how selected-month coverage and cloud conditions vary before interpreting results. `ready.json` records training-only normalization and split counts.

## Data and execution

`download_biomassters_archives.py` downloads the public IBM-NASA release to the separate `data/biomassters_archive_01/` directory, prints byte/percentage progress via aria2, verifies SHA-256, and preserves prior outputs. The run can be resumed with `--resume`. The release is approximately 200 GB compressed; extraction needs additional disk space. Do not delete the source archives or merged files without an explicit decision.

Once the archive download has finished successfully, run:

```bash
cd ~/tessera-test
.venv-v11/bin/python -u prepare_biomassters_data.py --7zip /path/to/7za
bash run_biomassters_teachers.sh
```

The preparation verifies hashes, retains the official splits, extracts the chosen optical month and targets, validates inputs and labels, and computes training-only statistics. It uses new output directories and refuses to overwrite an existing preparation. It requires 7-Zip with multi-part ZIP support and extracts only the selected Sentinel-2 month; it does not merge or alter the source archives. The official metadata lists 6,531 train, 1,640 validation and 2,773 test chips with that month available; 420 training and 98 validation chips without it are excluded rather than filled with zeros.

The launcher executes SSL4EO, DOFA and TerraMind sequentially, aborts on failure, and refuses to overwrite `data/runs/biomassters_paper_teachers_01/`. Its inputs are preflight-checked; it will not launch without a complete dataset. It runs a full FP32 forward/backward/optimizer smoke test on a real chip for each teacher before starting the training queue. Logs, configs and checkpoints are separate from all previous work. `run_biomassters_pipeline.sh` waits for the verified archive download, then prepares the data and invokes the launcher; any failure stops the queue. The exact original method is not possible for dense regression; the deviations above are intentional, not hidden.

Sources: [BioMassters dataset](https://huggingface.co/datasets/ibm-nasa-geospatial/BioMassters) and [PANGAEA dataset guide](https://github.com/VMarsocci/pangaea-bench/blob/main/DATASET_GUIDE.md).
