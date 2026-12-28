"""Shared locations and labels for teacher residual evaluation and plots."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data/runs/biomassters_teacher_residuals_02"
MODELS = ("ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl")
LABELS = ("0--<100", "100--<200", "200--<300", "300+")
