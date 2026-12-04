import json

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR
from src.experiment_log import (append_record, backfill_record, build_record, experiments_table,
                                load_experiments)

META = {"random_seed": 42, "assumptions": {"offer_cost": 50.0, "offer_success_rate": 0.25,
                                           "value_horizon_months": 12},
        "selection_tolerance": 0.02, "feature_columns": ["tenure_months", "contract"],
        "model_name": "Logistic Regression", "threshold": 0.27, "trained_on_rows": 5634,
        "trained_at_utc": "2026-11-23T10:00:00+00:00"}
ROWS = [
    {"model": "Logistic Regression", "cv_roc_auc": 0.8452, "oof_pr_auc": 0.6571, "oof_brier": 0.1353,
     "threshold": 0.27, "recall": 0.793, "precision": 0.529, "flagged_pct": 39.8,
     "net_benefit": 165177.0, "best_params": {"model__C": 0.5}},
    {"model": "XGBoost", "cv_roc_auc": 0.85, "oof_pr_auc": 0.6673, "oof_brier": 0.1334,
     "threshold": 0.19, "recall": 0.88, "precision": 0.477, "flagged_pct": 48.9,
     "net_benefit": 163444.0, "best_params": {"model__max_depth": 3}},
]


def test_build_record_keeps_the_settings_and_every_model():
    record = build_record(ROWS, "Logistic Regression", META, 5634, 0.2654)
    assert record["chosen_model"] == "Logistic Regression" and record["threshold"] == 0.27
    assert record["random_seed"] == 42 and record["training_rows"] == 5634
    assert record["training_churn_rate"] == pytest.approx(0.2654)
    assert record["assumptions"]["offer_cost"] == 50.0 and record["backfilled"] is False
    assert [m["name"] for m in record["models"]] == ["Logistic Regression", "XGBoost"]
    assert record["models"][1]["best_params"] == {"model__max_depth": 3}
    assert {"numpy", "pandas", "sklearn"} <= set(record["packages"])


def test_append_and_load_round_trip(tmp_path):
    path = tmp_path / "log" / "experiments.jsonl"                 # the folder does not exist yet
    first = build_record(ROWS, "Logistic Regression", META, 5634, 0.2654, timestamp="2026-11-23T10:00:00+00:00")
    second = build_record(ROWS, "XGBoost", META, 5634, 0.2654, timestamp="2026-11-24T10:00:00+00:00")
    append_record(first, path)
    append_record(second, path)
    loaded = load_experiments(path)
    assert [r["chosen_model"] for r in loaded] == ["Logistic Regression", "XGBoost"]   # oldest first
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2                      # one line per run


def test_missing_log_is_empty(tmp_path):
    assert load_experiments(tmp_path / "nothing.jsonl") == []


def test_blank_and_damaged_lines_are_skipped(tmp_path):
    path = tmp_path / "experiments.jsonl"
    good = json.dumps(build_record(ROWS, "Logistic Regression", META, 10, None))
    path.write_text(good + "\n\n{this is not json\n" + good + "\n", encoding="utf-8")
    assert len(load_experiments(path)) == 2


def test_numpy_numbers_can_be_saved(tmp_path):
    rows = [{**ROWS[0], "flagged_pct": np.float64(39.8), "net_benefit": np.float64(165177.0),
             "best_params": {"model__n_estimators": np.int64(300)}}]
    append_record(build_record(rows, "Logistic Regression", META, np.int64(5634), np.float64(0.27)),
                  tmp_path / "experiments.jsonl")
    saved = load_experiments(tmp_path / "experiments.jsonl")[0]
    assert saved["models"][0]["best_params"] == {"model__n_estimators": 300}


def test_experiments_table_shows_the_chosen_models_numbers():
    records = [build_record(ROWS, "Logistic Regression", META, 5634, 0.2654,
                            timestamp="2026-11-23T10:00:00+00:00")]
    table = experiments_table(records)
    row = table.iloc[0]
    assert row["chosen model"] == "Logistic Regression" and row["CV ROC-AUC"] == 0.8452
    assert row["net benefit ($)"] == 165177.0 and row["run time (UTC)"] == "2026-11-23 10:00"
    assert row["backfilled"] == "no"


def test_backfill_builds_a_record_from_saved_artifacts(tmp_path):
    (tmp_path / "model_metadata.json").write_text(json.dumps(META), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in row.items() if k != "best_params"} for row in ROWS]) \
        .to_csv(tmp_path / "tuning_summary.csv", index=False)
    (tmp_path / "tuning_params.json").write_text(
        json.dumps({r["model"]: r["best_params"] for r in ROWS}), encoding="utf-8")

    record = backfill_record(tmp_path)
    assert record["backfilled"] is True and record["timestamp_utc"] == META["trained_at_utc"]
    assert record["git_commit"] is None and record["packages"] is None      # cannot be known later
    assert record["chosen_model"] == "Logistic Regression"
    assert record["models"][0]["best_params"] == {"model__C": 0.5}


@pytest.mark.skipif(
    not all((MODELS_DIR / name).exists() for name in
            ("model_metadata.json", "tuning_summary.csv", "tuning_params.json")),
    reason="Run python -m src.model_tuning first")
def test_backfill_from_the_real_artifacts_matches_the_saved_results():
    record = backfill_record()
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(MODELS_DIR / "tuning_summary.csv").set_index("model")
    assert record["chosen_model"] == metadata["model_name"] and record["threshold"] == metadata["threshold"]
    assert len(record["models"]) == len(summary) == 4
    for entry in record["models"]:
        assert entry["net_benefit"] == pytest.approx(summary.loc[entry["name"], "net_benefit"])
        assert entry["best_params"]                      # the settings were saved for every model