"""Run the six-pipeline analysis. Usage: python run_all.py combined_features.csv
Columns: cohort, subject, recording, class (1 = PD), then the 15 features. Needs scikit-learn 1.10, pandas, joblib."""
import sys, pandas as pd
from joblib import Parallel, delayed
import rerun_lib as R, rerun_analysis as A
if __name__ == "__main__":
    path = sys.argv[1]; pred = []; val = []
    for variant in ("corrected", "corrected_noRPDE"):
        d, _ = R.load(path, variant)
        subs = d[d.cohort == "ChulaPD"].subject.drop_duplicates()
        for v, p, _, _ in Parallel(n_jobs=-1, verbose=5)(delayed(R.fold)(path, variant, s) for s in subs):
            val += v; pred += p
    pred = pd.DataFrame(pred); pred.to_csv("heldout_predictions.csv", index=False)
    pd.DataFrame(val).to_csv("validation_scores.csv", index=False)
    for variant in ("corrected", "corrected_noRPDE"):
        m, c = A.analyse(pred, variant); print(m.T.to_string()); print(c.to_string())
    import rerun_extra as E, numpy as np
    F = R.F; subs = sorted(pred[pred.variant == "corrected"].subject.unique())
    jobs = [("ChulaPD", fs, k, s) for fs in (F, [f for f in F if f != "RPDE"]) for k in ("linear", "rbf") for s in subs]
    jobs += [("UCI", fs, k, "-") for fs in (F, [f for f in F if f != "RPDE"]) for k in ("linear", "rbf")]
    pd.concat(Parallel(n_jobs=-1)(delayed(E.job)(path, *j) for j in jobs)).to_csv("training_cohort_check.csv", index=False)
