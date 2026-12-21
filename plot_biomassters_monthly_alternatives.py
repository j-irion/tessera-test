"""Four alternative monthly figures from a paired annual-teacher pilot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import rasterio

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "data/biomassters_monthly_pilot_01"
DATA = ROOT / "data/biomassters_timeseries_01"
AVAILABILITY = ROOT / "results/biomassters_setup_01/summary.json"
OUTPUT = ROOT / "data/biomassters_monthly_alternatives_01"
MONTHS = ("Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug")
SEASON_COLORS = ["#a96a9b"]*3 + ["#d55e00"]*3 + ["#0072b2"]*3 + ["#009e73"]*3
INK = "#19334d"


def summarize(records, chips):
    n = len(chips); lookup = {chip: i for i, chip in enumerate(chips)}
    per_chip = np.full((n, 12), np.nan); counts = np.zeros((12, 4), dtype=np.int64); sse = np.zeros((12, 4))
    seen = set()
    for r in records:
        chip, m = r["chip_id"], r["month"]
        if chip not in lookup or m not in range(12) or (chip, m) in seen: raise ValueError("Invalid or duplicated pilot observation")
        seen.add((chip, m)); c = np.asarray(r["counts"], dtype=np.int64); e = np.asarray(r["squared_errors"], dtype=float)
        if c.shape != (4,) or e.shape != (4,) or c.sum() != 256*256 or np.any(c < 0) or np.any(e < 0) or not np.isfinite(e).all():
            raise ValueError("Invalid pixel counts or errors")
        counts[m] += c; sse[m] += e; per_chip[lookup[chip], m] = np.sqrt(e.sum()/c.sum())
    if len(seen) != n*12 or not np.isfinite(per_chip).all() or np.any(counts == 0): raise ValueError("Incomplete pilot")
    overall = np.sqrt(sse.sum(axis=1)/counts.sum(axis=1)); by_bin = np.sqrt(sse/counts)
    annual_by_bin = np.sqrt(sse.sum(axis=0)/counts.sum(axis=0))
    return per_chip, overall, by_bin, annual_by_bin


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}", flush=True)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8d0d8")
    ax.tick_params(colors=INK, length=0, pad=6)
    ax.set_axisbelow(True)


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not (SOURCE / "completed.json").is_file(): raise ValueError("Monthly pilot did not complete")
    manifest = json.loads((SOURCE / "manifest.json").read_text()); chips = manifest["selected_chip_ids"]
    records = [json.loads(line) for line in (SOURCE / "observations.jsonl").read_text().splitlines()]
    per_chip, overall, by_bin, annual_by_bin = summarize(records, chips)
    n = len(chips); x = np.arange(12)
    avail = json.loads(AVAILABILITY.read_text())["splits"]["test"]
    total = avail["chips"]; available = np.asarray(avail["monthly_images"]); flagged = np.asarray(avail["monthly_cloud_ge_95"])
    if np.any(flagged > available) or np.any(available > total): raise ValueError("Invalid availability counts")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})

    fig, ax = plt.subplots(figsize=(11.4, 5.2), layout="constrained")
    ax.axvspan(2.5, 5.5, color="#fbeedf", zorder=0)
    q25, q75 = np.quantile(per_chip, [.25, .75], axis=0)
    ax.fill_between(x, q25, q75, color="#abc2d1", alpha=.48, label="Middle 50% of chip RMSE")
    ax.plot(x, overall, color=INK, lw=2.5, label="Pooled pixel RMSE")
    ax.scatter(x, overall, c=SEASON_COLORS, s=68, edgecolors="white", linewidths=1.2, zorder=4)
    for i, y in enumerate(overall): ax.annotate(f"{y:.1f}", (i, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x, MONTHS); ax.set_ylabel("RMSE (Mg/ha)"); ax.set_ylim(bottom=0); ax.grid(axis="y", alpha=.2)
    ax.set_title("One teacher, twelve months", loc="left", fontsize=17, pad=14)
    ax.text(.01, 1.02, f"Annual TerraMind · same {n} held-out chips each month · winter shaded", transform=ax.transAxes, fontsize=9, color="#587087")
    ax.legend(frameon=False, loc="upper left", fontsize=9); style(ax)
    fig.text(.01, -.045, f"Exploratory paired pilot: {n} chips randomly chosen from {manifest['eligible_with_12_files']} test chips with all 12 files; cloudy and blank files retained.", fontsize=8, color="#587087")
    save(fig, "01_monthly_error_trajectory")

    fig, ax = plt.subplots(figsize=(12.2, 4.4), layout="constrained")
    delta = (by_bin - annual_by_bin[None, :]).T
    vmax = max(1., float(np.max(np.abs(delta))))
    im = ax.imshow(delta, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    for b in range(4):
        for m in range(12):
            ax.text(m, b, f"{by_bin[m,b]:.1f}", ha="center", va="center", fontsize=8, color="white" if abs(delta[b,m]) > vmax*.6 else INK)
    ax.set_xticks(x, MONTHS); ax.set_yticks(range(4), ["0–<100", "100–<200", "200–<300", "300+"])
    for boundary in (2.5, 5.5, 8.5): ax.axvline(boundary, color="white", lw=2)
    ax.set_xlabel("Monthly image"); ax.set_ylabel("Reference biomass bin (Mg/ha)")
    ax.set_title("When do errors increase?", loc="left", fontsize=17, pad=12)
    ax.text(.01, 1.02, "Numbers = RMSE · color = deviation from the same-bin annual pilot RMSE", transform=ax.transAxes, fontsize=9, color="#587087")
    cb = fig.colorbar(im, ax=ax, pad=.02, shrink=.84); cb.set_label("Monthly minus annual RMSE (Mg/ha)")
    fig.text(.01, -.05, f"Annual TerraMind · same {n} held-out chips in every month · reference values include zero · exploratory pilot, not the full test set.", fontsize=8, color="#587087")
    save(fig, "02_monthly_biomass_error_matrix")

    example = str(np.random.default_rng(manifest["seed"]).choice(chips)); indexed = {(r["chip_id"], r["month"]): r for r in records}
    fig = plt.figure(figsize=(14, 5.6), layout="constrained"); gs = fig.add_gridspec(2, 7, width_ratios=[1]*6+[1.12])
    for m in range(12):
        ax = fig.add_subplot(gs[m//6, m%6])
        with rasterio.open(DATA / "test_features" / f"{example}_S2_{m:02d}.tif") as src: image = src.read([3, 2, 1])
        rgb = np.clip(np.moveaxis(image.astype(float), 0, -1)/4000, 0, 1)
        ax.imshow(rgb); r = indexed[(example, m)]; rmse = np.sqrt(sum(r["squared_errors"])/sum(r["counts"]))
        ax.set_title(MONTHS[m], fontweight="bold", color=SEASON_COLORS[m], fontsize=10)
        ax.text(.04, .05, f"RMSE {rmse:.1f}", transform=ax.transAxes, fontsize=8, color="white", bbox=dict(facecolor="#172e42", edgecolor="none", alpha=.8, pad=3))
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    ax = fig.add_subplot(gs[:, 6]);
    with rasterio.open(DATA / "test_agbm" / f"{example}_agbm.tif") as src: biomass = src.read(1)
    im = ax.imshow(biomass, cmap="viridis", vmin=0, vmax=300); ax.set_title("Reference biomass", fontsize=10, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.colorbar(im, ax=ax, orientation="horizontal", fraction=.035, pad=.03, label="Mg/ha (capped at 300)")
    fig.suptitle("The same forest, twelve views", x=.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.text(.01, -.03, f"One randomly chosen held-out chip ({example}); all 12 images share the same reference map. RGB uses a fixed display stretch; RMSE is per chip (Mg/ha).", fontsize=8, color="#587087")
    save(fig, "03_one_chip_monthly_story")

    fig, ax = plt.subplots(figsize=(9.6, 6), layout="constrained"); y = np.arange(12)
    valid_file = (available-flagged)*100/total; flagged_pct = flagged*100/total; missing = (total-available)*100/total
    ax.barh(y, valid_file, color="#277e9b", label="File, not highly flagged")
    ax.barh(y, flagged_pct, left=valid_file, color="#d55e00", label="File, ≥95% flagged")
    ax.barh(y, missing, left=valid_file+flagged_pct, color="#e4e9ed", label="No file")
    for i in range(12): ax.text(101, i, f"{available[i]:,} files", va="center", fontsize=8, color="#587087")
    ax.set_yticks(y, MONTHS); ax.invert_yaxis(); ax.set_xlim(0, 119); ax.set_xlabel("Share of all 2,773 test chips (%)")
    ax.set_title("The monthly data behind the models", loc="left", fontsize=17, pad=14)
    ax.text(.01, 1.02, "Availability and cloud/invalid flags · full held-out test split", transform=ax.transAxes, fontsize=9, color="#587087")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.18), fontsize=8); style(ax)
    fig.text(.01, -.045, "The tracker flag counts cloud-probability values >70 and also invalid value 255. A file can exist but contain little or no usable imagery.", fontsize=8, color="#587087")
    save(fig, "04_monthly_test_data_quality")
    summary = {"sample_chips": n, "eligible_chips": manifest["eligible_with_12_files"], "seed": manifest["seed"], "example_chip": example,
               "monthly_pooled_pixel_rmse": dict(zip(MONTHS, overall.tolist())), "monthly_bin_rmse": {MONTHS[m]: by_bin[m].tolist() for m in range(12)},
               "annual_pilot_bin_rmse": annual_by_bin.tolist(), "note": "Exploratory sample: all 12 files required, no cloud or invalid filtering; test geography/year unknown."}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
