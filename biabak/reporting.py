"""Reproduce the classification tables using the public fold and score summaries."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config


DESIGNS = ("random_single", "kmeans_8", "grid_10km", "grid_20km", "grid_35km", "grid_50km", "nndm_loo")
VALIDATION_WORKBOOK = config.OUT_DIR / "step2" / "Supplementary_Tables_Step2_Validation.xlsx"
REPORT_WORKBOOK = config.OUT_DIR / "manuscript" / "Classification_Tables_S29b_S43.xlsx"


def nndm_scores(summary):
    """Select the original 2,000-draw S29 intervals and both point estimates."""
    selected = summary.loc[(summary["design"] == "nndm_loo") & (summary["task"] == "classification")]
    if selected.empty or selected["model"].duplicated().any():
        raise ValueError("S29 must contain one NNDM classification summary per model.")
    auc_column = "roc_auc" if "roc_auc" in selected else "auc"
    columns = {
        "model": "model",
        "n": "n",
        "events": "Recorded zero-discharge cases",
        auc_column: "Pooled ROC AUC",
        "auc_ci_low": "ROC AUC CI low",
        "auc_ci_high": "ROC AUC CI high",
        "bss": "Brier skill",
        "bss_ci_low": "BSS CI low",
        "bss_ci_high": "BSS CI high",
    }
    return selected[list(columns)].rename(columns=columns).sort_values("model").reset_index(drop=True)


def constant_forecast(folds):
    """Compute S43 from fold counts. Each score is shared by every member of its test fold."""
    classification = folds.loc[folds["task"] == "classification"]
    measured = classification.loc[classification["design"].isin(DESIGNS)]
    if measured.empty or measured.duplicated(["design", "fold"]).any():
        raise ValueError("S27 must contain one row per evaluated classification fold.")
    count_columns = ["n_train", "train_events", "n_test", "test_events"]
    rows = []
    for design in DESIGNS:
        group = measured.loc[measured["design"] == design]
        if group.empty:
            continue
        counts = group[count_columns].to_numpy(dtype=float)
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
            raise ValueError(f"Invalid fold counts in S27 for {design}.")
        train, train_events, test, test_events = counts.T
        if (train == 0).any() or (test == 0).any() or (train_events > train).any() or (test_events > test).any():
            raise ValueError(f"Inconsistent event counts or fold sizes in S27 for {design}.")
        prevalence = train_events / train
        # Each fold supplies an event group and a non-event group at the same score.
        outcome = np.repeat([1, 0], len(group))
        weights = np.concatenate([test_events, test - test_events])
        raw = np.full(len(outcome), 0.10)
        adjusted = raw - np.tile(prevalence, 2)
        n, events = int(test.sum()), int(test_events.sum())
        auc = adjusted_auc = np.nan
        if 0 < events < n:
            auc = roc_auc_score(outcome, raw, sample_weight=weights)
            adjusted_auc = roc_auc_score(outcome, adjusted, sample_weight=weights)
        mean = np.average(prevalence, weights=test)
        sd = np.sqrt(np.average((prevalence - mean) ** 2, weights=test))
        rows.append({
            "Validation design": design,
            "Held-out predictions": n,
            "Recorded events": events,
            "Ordinary ROC AUC": auc,
            "Adjusted AUC (not used)": adjusted_auc,
            "Train prevalence SD": sd,
        })
    return pd.DataFrame(rows).round(5)


def write_report(source=VALIDATION_WORKBOOK, destination=REPORT_WORKBOOK):
    """Write only the two aggregate tables, preserving the source workbook."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Choose an output path different from the validation workbook.")
    with pd.ExcelFile(source, engine="openpyxl") as book:
        scores = nndm_scores(book.parse("S29", header=2))
        counterexample = constant_forecast(book.parse("S27", header=2))
    sheets = [
        ("S29b_ROC_NNDM", scores, "Table S29b. NNDM ROC AUC and Brier skill",
         "Intervals use the 2,000-draw borehole bootstrap in S29. Pooled ROC AUC is descriptive."),
        ("S43", counterexample, "Table S43. Constant-forecast counterexample",
         "The forecast is 0.10 for every held-out observation. Adjustment subtracts the training-fold event prevalence."),
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".xlsx", delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with pd.ExcelWriter(stage, engine="openpyxl") as writer:
            for name, frame, title, note in sheets:
                frame.to_excel(writer, sheet_name=name, index=False, startrow=2)
                sheet = writer.sheets[name]
                sheet["A1"], sheet["A2"] = title, note
                sheet.freeze_panes = "B4"
                for idx, label in enumerate(frame.columns, start=1):
                    col = sheet.cell(3, idx).column_letter
                    width = max(len(label), max(frame[label].astype(str).str.len()))
                    sheet.column_dimensions[col].width = max(12, min(38, width + 2))
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)
    return destination
