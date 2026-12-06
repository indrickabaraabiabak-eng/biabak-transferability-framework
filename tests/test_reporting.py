from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biabak.reporting import constant_forecast, nndm_scores, write_report


@pytest.fixture
def folds():
    return pd.DataFrame({
        "task": ["classification", "classification"],
        "design": ["kmeans_8", "kmeans_8"],
        "fold": [0, 1],
        "n_train": [10, 10],
        "train_events": [2, 5],
        "n_test": [4, 4],
        "test_events": [3, 1],
    })


def test_constant_forecast_uses_the_event_counts_and_ties(folds):
    row = constant_forecast(folds).iloc[0]
    assert (row["Held-out predictions"], row["Recorded events"]) == (8, 4)
    assert row["Ordinary ROC AUC"] == 0.50
    assert row["Adjusted AUC (not used)"] == 0.75
    assert row["Train prevalence SD"] == 0.15


def test_constant_forecast_with_one_outcome_class(folds):
    folds["test_events"] = 0
    row = constant_forecast(folds).iloc[0]
    assert np.isnan(row["Ordinary ROC AUC"]) and np.isnan(row["Adjusted AUC (not used)"])


def test_fold_counts_cannot_exceed_fold_size(folds):
    folds.loc[0, "test_events"] = 5
    with pytest.raises(ValueError, match="event counts"):
        constant_forecast(folds)


def test_repeated_folds_cannot_be_counted_twice(folds):
    with pytest.raises(ValueError, match="one row"):
        constant_forecast(pd.concat([folds, folds]))


def test_report_reads_both_versions_of_the_score_table(tmp_path):
    source = Path(__file__).resolve().parents[1] / "outputs/step2/Supplementary_Tables_Step2_Validation.xlsx"
    report = write_report(source, tmp_path / "report.xlsx")
    scores = pd.read_excel(report, sheet_name="S29b_ROC_NNDM", header=2)
    original = pd.read_excel(source, sheet_name="S29", header=2)
    revised = original.rename(columns={"auc": "roc_auc"})
    pd.testing.assert_frame_equal(scores, nndm_scores(revised), check_dtype=False)
    assert len(scores) == 9
    logistic = scores.set_index("model").loc["logistic"]
    assert logistic["Brier skill"] == pytest.approx(0.04731650)
    assert logistic["BSS CI low"] == pytest.approx(-0.04047570, abs=1e-6)
    counter = pd.read_excel(report, sheet_name="S43", header=2)
    assert len(counter) == 7
    assert (counter["Ordinary ROC AUC"] == 0.5).all()
    assert counter.set_index("Validation design").loc["nndm_loo", "Adjusted AUC (not used)"] == 0.70744


def test_cannot_replace_the_validation_workbook(tmp_path):
    source = tmp_path / "validation.xlsx"
    with pytest.raises(ValueError, match="different"):
        write_report(source, source)
