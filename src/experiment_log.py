"""A simple experiment log: one JSON line per tuning run.

Each record keeps what is needed to understand and repeat a run: when, which code version,
which data, which settings, and how every model scored. No external service is needed.

    python -m src.experiment_log --show        # print the history
    python -m src.experiment_log --backfill    # add a record built from the saved artifacts
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import MODELS_DIR, PROJECT_ROOT

LOG_PATH = MODELS_DIR / "experiments.jsonl"
MODEL_FIELDS = ["cv_roc_auc", "oof_pr_auc", "oof_brier", "threshold", "recall", "precision",
                "flagged_pct", "net_benefit"]


def git_commit():
    """Short hash of the current commit, or None if git is not available."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, cwd=PROJECT_ROOT)
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def package_versions() -> dict:
    versions = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "xgboost"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:                       # not installed, or no version attribute
            versions[name] = None
    return versions


def _native(value):
    """json.dumps helper: numpy numbers become plain Python numbers."""
    return value.item() if hasattr(value, "item") else str(value)


def build_record(rows: list[dict], chosen: str, metadata: dict, training_rows: int,
                 training_churn_rate=None, backfilled: bool = False, timestamp=None) -> dict:
    """One log entry. rows: one dict per tuned model (as built in model_tuning)."""
    models = []
    for row in rows:
        entry = {"name": row["model"], "best_params": row.get("best_params")}
        entry.update({field: row.get(field) for field in MODEL_FIELDS})
        models.append(entry)
    return {
        "timestamp_utc": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backfilled": backfilled,
        "git_commit": None if backfilled else git_commit(),
        "python": None if backfilled else platform.python_version(),
        "packages": None if backfilled else package_versions(),
        "random_seed": metadata["random_seed"],
        "training_rows": int(training_rows),
        "training_churn_rate": None if training_churn_rate is None else float(training_churn_rate),
        "assumptions": metadata["assumptions"],
        "selection_tolerance": metadata["selection_tolerance"],
        "features": metadata["feature_columns"],
        "chosen_model": chosen,
        "threshold": metadata["threshold"],
        "models": models,
    }


def append_record(record: dict, path: Path = LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, default=_native) + "\n")


def load_experiments(path: Path = LOG_PATH) -> list[dict]:
    """All records, oldest first. Blank or damaged lines are skipped."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def experiments_table(records: list[dict]) -> pd.DataFrame:
    """One row per run, with the chosen model's headline numbers."""
    rows = []
    for record in records:
        chosen = next((m for m in record["models"] if m["name"] == record["chosen_model"]), {})
        rows.append({
            "run time (UTC)": record["timestamp_utc"].replace("T", " ")[:16],
            "git commit": record.get("git_commit") or "n/a",
            "chosen model": record["chosen_model"],
            "threshold": record["threshold"],
            "CV ROC-AUC": chosen.get("cv_roc_auc"),
            "net benefit ($)": chosen.get("net_benefit"),
            "training rows": record["training_rows"],
            "backfilled": "yes" if record.get("backfilled") else "no",
        })
    return pd.DataFrame(rows)


def backfill_record(models_dir: Path = MODELS_DIR) -> dict:
    """Build a record from the saved artifacts of the last tuning run (no retraining).

    It is marked as backfilled, and code version and package versions are left empty because
    they cannot be known after the fact.
    """
    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(models_dir / "tuning_summary.csv")
    params_path = models_dir / "tuning_params.json"
    params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
    rows = [{**row, "model": row["model"], "best_params": params.get(row["model"])}
            for row in summary.to_dict("records")]
    return build_record(rows, metadata["model_name"], metadata, metadata["trained_on_rows"],
                        backfilled=True, timestamp=metadata["trained_at_utc"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment log.")
    parser.add_argument("--backfill", action="store_true",
                        help="Add a record built from the saved artifacts of the last tuning run")
    parser.add_argument("--show", action="store_true", help="Print the history")
    args = parser.parse_args()

    if args.backfill:
        record = backfill_record()
        if any(r["timestamp_utc"] == record["timestamp_utc"] for r in load_experiments()):
            print("This run is already in the log. Nothing added.")
        else:
            append_record(record)
            print(f"Added a backfilled record for the run of {record['timestamp_utc']}.")
    if args.show or not args.backfill:
        records = load_experiments()
        print(experiments_table(records).to_string(index=False) if records else "The log is empty.")
    return 0


if __name__ == "__main__":
    sys.exit(main())