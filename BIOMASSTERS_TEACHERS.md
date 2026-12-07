# BioMassters paper-teacher fine-tuning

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
