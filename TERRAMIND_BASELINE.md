# TerraMind biomass pilot

This is a feasibility pilot, not yet a full baseline or a published protocol. It uses frozen TerraMind 1.0 large and public Sentinel-2 L2A imagery. The existing TESSERA, AlphaEarth and EnMAP datasets and model runs are not modified.

## Sentinel-2 preparation

For each HyBiomass patch, use Earth Search `sentinel-2-l2a` observations whose footprint covers the patch in a fixed window from 30 days before to 30 days after its EnMAP acquisition date, inclusive by date. This is retrospective: it can include imagery later than EnMAP and GEDI observations. Record each contributing scene ID and timestamp. SCL classes 4, 5 and 6 are accepted; all other classes, including clouds, shadows, snow and unclassified, are masked. Erode the clear mask by one pixel on the 224x224 processing grid to reduce cloud-edge contamination (the outer patch edge itself is not eroded). SCL is imperfect and clouds just outside the cropped patch are not buffered.

Resample the 12 L2A bands B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11 and B12 to the exact 224x224 grid covering the original 128x128 HyBiomass patch. Apply each STAC band's scale and offset; convert reflectance to x10,000 units. For every band and pixel take the median across all available clear observations in the window. A per-band median need not correspond to a real spectrum, and different pixels may use different dates. Save the clear-observation count per pixel and list of contributing scenes. Missing composite pixels are filled with the published pretraining mean after normalization, and are excluded from GEDI scoring; self-attention can still propagate effects of missing inputs. Track actual valid-label coverage and evaluate all methods on the same valid pixels.

Use the published TerraMind L2A means and standard deviations (IBM TerraMind configuration). Input is resized to 224x224, so the 14x14 transformer token grid covers the whole ~3.84 km patch: tokens are much coarser than HyBiomass's 30 m labels. This differs from native 10 m data and can affect comparison. Do not describe the features as 30 m observations if they are interpolated to the target grid.

References: [IBM TerraMind configuration and normalization](https://github.com/IBM/terramind/blob/main/configs/terramind_v1_base_sen1floods11.yaml), [Sentinel-2 L2A and SCL documentation](https://s2.pages.eopf.copernicus.eu/msi/s2msi/main/PDFS_ADFS/L2/PDFS_S2_MSI_L2.html), [Google Earth Engine cloud masking and compositing example](https://developers.google.com/earth-engine/tutorials/community/sentinel-2-s2cloudless).

## Run the pilot

```
cd ~/tessera-test
bash run_terramind_imagery_pilot.sh
```

This selects one existing HyBiomass patch per region and writes separate files under `data/terramind_composite_pilot/`. It refuses to overwrite a patch and reports per-scene and per-band progress. The earlier single-scene pilot remains in `data/terramind_pilot/`. The sample is too small to estimate global coverage or quality; measure both over a larger representative sample before full extraction. Repeated COG window reads are remote streaming, not complete source-file downloads.

## Single-scene throughput benchmark

`benchmark_terramind_single_scene.py` selects 49 patches deterministically: 3 train, 2 validation and 2 test patches in each region, each from a different source tile. It uses the existing tile-split assignment and retains the sample manifest. With the TerraMind encoder loaded once, it tests at most the three acquisitions nearest the EnMAP date within ±30 days. An acquisition is accepted only when its eroded SCL clear mask and all 12 available bands cover at least 95% of the patch. Otherwise the patch is excluded. It saves imagery dates, masks, label counts, per-patch durations and errors in the new `data/terramind_single_scene_benchmark_01/` directory, refusing to overwrite it.

This is a fixed exploratory rule, not an estimate of globally representative coverage: the sample is region/split-balanced and has only seven patches per region. Clear-scene rejection can disproportionately exclude cloudy regions and seasons. Assess timing and coverage before choosing the full experiment protocol. The single-scene benchmark and median-composite pilot are different preprocessing approaches and must not be mixed silently.

## Full single-scene extraction

`prepare_terramind_parallel.py --workers 8` processes every patch in `data/prepared` into the separate `data/terramind_single_scene_full_01/` directory, using the single-scene benchmark rule above. It maintains one pretrained model per worker, writes patch files atomically, and records prepared patches, patches with no qualifying clear scene, and errors separately in per-worker JSONL files. Errors are retried up to three times, never treated as cloud exclusions. The process refuses to overwrite an existing output directory.

To inspect progress while running, attach with `ssh -t siena09 'tmux attach -t terramind-full'`; detach with Ctrl+B then D. After an interrupted or failed run has completely stopped, restart with the same worker count, output and protocol plus `--resume`. Completed records are retained, and errors are retried. The run is not complete if any worker fails or errors remain. Before model training, inspect regional and split coverage, label counts and date offsets; compare all inputs on the same valid pixels.
