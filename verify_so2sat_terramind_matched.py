#!/usr/bin/env python3
"""Check the annual evaluation and matched classification configuration."""

import json
import math
import sys
from pathlib import Path


def verify_evaluation(result):
    if result.get("model") != "convnext_xl" or result.get("seed") != 234:
        raise ValueError("Annual ConvNeXt evaluation has the wrong model or seed")
    rmse = result.get("overall_pixel_rmse")
    if not isinstance(rmse, (int, float)) or not math.isfinite(rmse) or rmse <= 0:
        raise ValueError("Annual ConvNeXt evaluation has no valid overall RMSE")
    seasons = result.get("seasons", {})
    for season in ("winter", "spring", "summer", "autumn"):
        values = seasons.get(season, {})
        if len(values.get("counts", [])) != 4 or sum(values["counts"]) <= 0:
            raise ValueError(f"Annual ConvNeXt evaluation is incomplete: {season}")


def verify_config(candidate, original, dofa, ssl4eo, work_dir):
    if candidate.get("work_dir") != str(work_dir):
        raise ValueError("The candidate output directory does not match the new run")
    if candidate.get("encoder") != original.get("encoder"):
        raise ValueError("The TerraMind encoder differs from the original run")
    for key in ("dataset", "decoder", "preprocessing", "criterion"):
        if candidate.get(key) != original.get(key):
            raise ValueError(f"The candidate {key} differs from the original TerraMind run")
    ignored = {"encoder", "work_dir"}
    for name, reference in (("DOFA", dofa), ("SSL4EO", ssl4eo)):
        keys = (candidate.keys() | reference.keys()) - ignored
        differences = sorted(key for key in keys if key not in candidate or key not in reference or candidate[key] != reference[key])
        if differences:
            raise ValueError(f"The candidate differs from {name}: {', '.join(differences)}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "evaluation":
        verify_evaluation(json.loads(Path(sys.argv[2]).read_text()))
    elif len(sys.argv) == 7 and sys.argv[1] == "config":
        from omegaconf import OmegaConf

        configs = [OmegaConf.to_container(OmegaConf.load(path), resolve=False) for path in sys.argv[2:6]]
        verify_config(*configs, Path(sys.argv[6]))
    else:
        raise SystemExit("Usage: verify_so2sat_terramind_matched.py evaluation JSON | config CANDIDATE ORIGINAL DOFA SSL4EO WORK_DIR")
    print("Verification passed:", sys.argv[1], flush=True)


if __name__ == "__main__":
    main()
