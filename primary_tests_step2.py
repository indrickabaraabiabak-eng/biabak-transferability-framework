"""One-sided bootstrap tests on the primary estimand (NNDM leave-one-out),
with Holm adjustment across the models of each task and metric."""
import pickle
import numpy as np
import pandas as pd
from biabak import config as C
OUT = C.OUT_DIR / "step2"
rng = np.random.default_rng(C.SEED + 23)
T = pickle.load(open(OUT / "step2_tables.pkl", "rb"))

def holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    run = 0
    for k, i in enumerate(order):
        run = max(run, (len(valid) - k) * p[i])
        adj[i] = min(run, 1)
    return adj

def skill(y, pred, baseline):
    # The squared-loss ratio is R2cv for yields and BSS for event probabilities.
    reference_loss = np.mean((y - baseline) ** 2)
    if reference_loss == 0:
        return np.nan
    return 1 - np.mean((y - pred) ** 2) / reference_loss

rows = []
for task in ["regression", "classification"]:
    p, _ = pickle.load(open(OUT / "checkpoints" / f"{task}__nndm_loo.pkl", "rb"))
    metric = "r2_cv" if task == "regression" else "bss"
    for m, g in p.groupby("model"):
        if m in ("training_mean", "training_prevalence"): continue
        y, q, b = g.y.values, g.pred.values, g.baseline.values
        n = len(y); B = 4000
        boot = np.empty(B)
        for j in range(B):
            i = rng.integers(0, n, n)
            boot[j] = skill(y[i], q[i], b[i])
        v = boot[np.isfinite(boot)]
        lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
        p_value = (1 + np.sum(v <= 0)) / (1 + len(v)) if len(v) else np.nan
        rows.append(dict(task=task, design="nndm_loo", model=m, metric=metric, estimate=skill(y, q, b),
                         ci_low=lo, ci_high=hi, null_value=0.0, one_sided_p=p_value, bootstrap_draws=len(v)))
R = pd.DataFrame(rows)
R["p_holm_within_task_metric"] = R.groupby(["task", "metric"]).one_sided_p.transform(lambda s: holm(s.values))
T["primary_nndm_tests"] = R
pickle.dump(T, open(OUT / "step2_tables.pkl", "wb"))
pd.set_option("display.width", 200)
print(R.round(3).to_string())
