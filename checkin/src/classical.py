"""Step 6: classical models on the 70 hand-crafted features (20 astro + PCA-50 of HOG).

Tuning: 5-fold stratified CV on the TRAINING split only (macro F1). Refit on full train, predict val.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from common import FEAT, FIG, PROC, RES, SEED, add_split_args, eval_indices, load_json, load_splits, save_json

N_ASTRO, N_HOG = 20, 1764


def make_pre():
    return ColumnTransformer([
        ("astro", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         slice(0, N_ASTRO)),
        ("hog", Pipeline([("sc", StandardScaler()), ("pca", PCA(50, random_state=SEED))]),
         slice(N_ASTRO, N_ASTRO + N_HOG)),
    ])


def load_xy():
    d = np.load(FEAT / "handcrafted.npz")
    astro = d["astro"].astype(np.float64)
    astro[~np.isfinite(astro)] = np.nan
    X = np.concatenate([astro, d["hog"].astype(np.float64)], 1)
    y = np.load(PROC / "labels.npy")
    return X, y


def model_size(name, m, n_train):
    if name == "logreg":
        return int(m.coef_.size + m.intercept_.size), "coefficients"
    if name == "knn":
        return int(n_train * 70), "stored training values (non-parametric)"
    if name == "svm_rbf":
        nsv = int(m.n_support_.sum())
        return int(nsv * 70 + m.dual_coef_.size + m.intercept_.size), f"{nsv} support vectors"
    if name == "random_forest":
        return int(sum(e.tree_.node_count for e in m.estimators_)), "tree nodes"
    if name == "xgboost":
        dump = m.get_booster().get_dump()
        return int(sum(t.count("\n") for t in dump)), f"tree nodes in {len(dump)} trees"
    return 0, ""


def xgb_fit(Xtr, ytr, depth, n_jobs, n_estimators=2000, early=True):
    params = dict(learning_rate=0.05, max_depth=depth, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                  objective="multi:softprob", eval_metric="mlogloss", n_jobs=n_jobs, random_state=SEED)
    if not early:
        m = XGBClassifier(n_estimators=n_estimators, **params)
        m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr), verbose=False)
        return m
    Xa, Xh, ya, yh = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=SEED)
    m = XGBClassifier(n_estimators=n_estimators, early_stopping_rounds=50, **params)
    m.fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya), eval_set=[(Xh, yh)],
          sample_weight_eval_set=[compute_sample_weight("balanced", yh)], verbose=False)
    return m


def save_preds(name, idx, y, proba, pred, extra=None):
    out = RES / "preds"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{name}_val.npz", idx=idx, y_true=y, proba=proba.astype(np.float32), y_pred=pred,
             **(extra or {}))


def main():
    ap = add_split_args(argparse.ArgumentParser())
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    nj = args.n_jobs
    X, y = load_xy()
    tr = np.asarray(load_splits()["train"])
    va = eval_indices(args.split, args.final)  # raises for test unless --final
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    print(f"train {Xtr.shape}, eval({args.split}) {Xva.shape}; NaN in astro: {int(np.isnan(X[:, :N_ASTRO]).sum())}")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    summary_path = RES / "classical_cv.json"
    summary = load_json(summary_path) if summary_path.exists() else {}

    specs = {
        "logreg": (LogisticRegression(max_iter=3000, class_weight="balanced"), {"m__C": [0.01, 0.1, 1, 10]}),
        "knn": (KNeighborsClassifier(weights="distance"), {"m__n_neighbors": [5, 15, 31]}),
        # probability=False during CV: SVC.predict() uses the decision function either way, so the
        # selection is identical; probabilities (Platt, internal 5-fold) are only fitted in the final refit.
        "svm_rbf": (SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=SEED),
                    {"m__C": [1, 10, 30], "m__gamma": ["scale", 0.01]}),
        "random_forest": (RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=1,
                                                 random_state=SEED),
                          {"m__max_depth": [None, 20], "m__min_samples_leaf": [1, 3]}),
    }
    todo = args.only or ["majority", *specs.keys(), "xgboost"]

    for name in todo:
        t0 = time.time()
        if name == "majority":
            m = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
            proba = m.predict_proba(Xva)
            pred = m.predict(Xva)
            summary[name] = {"best_params": {"strategy": "most_frequent"}, "majority_class": int(m.classes_[np.argmax(m.class_prior_)]),
                             "refit_time_s": 0.0, "params": 0, "size_note": "none"}
            save_preds(name, va, yva, proba, pred)
            print(name, "val macroF1", f1_score(yva, pred, average="macro"))
            continue
        if name == "xgboost":
            cv_rows = []
            for depth in [4, 6]:
                scores, iters = [], []
                for k, (a, b) in enumerate(cv.split(Xtr, ytr)):
                    pre = make_pre().fit(Xtr[a])
                    m = xgb_fit(pre.transform(Xtr[a]), ytr[a], depth, nj)
                    scores.append(f1_score(ytr[b], m.predict(pre.transform(Xtr[b])), average="macro"))
                    iters.append(int(m.best_iteration))
                cv_rows.append({"max_depth": depth, "mean_f1": float(np.mean(scores)), "std_f1": float(np.std(scores)),
                                "best_iterations": iters})
                print("xgb depth", depth, np.mean(scores), iters)
            best = max(cv_rows, key=lambda r: r["mean_f1"])
            tune_time = time.time() - t0
            t1 = time.time()
            pre = make_pre().fit(Xtr)
            Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
            m_es = xgb_fit(Ztr, ytr, best["max_depth"], nj)
            n_best = int(m_es.best_iteration) + 1
            m = xgb_fit(Ztr, ytr, best["max_depth"], nj, n_estimators=n_best, early=False)
            refit = time.time() - t1
            proba = m.predict_proba(Zva)
            pred = proba.argmax(1)
            p, note = model_size(name, m, len(tr))
            summary[name] = {"best_params": {"max_depth": best["max_depth"], "n_estimators": n_best},
                             "cv_mean_macro_f1": best["mean_f1"], "cv_grid": cv_rows, "tune_time_s": round(tune_time, 1),
                             "refit_time_s": round(refit, 1), "params": p, "size_note": note}
            pipe = Pipeline([("pre", pre), ("m", m)])
        else:
            est, grid = specs[name]
            pipe = Pipeline([("pre", make_pre()), ("m", est)])
            gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=nj, refit=False, return_train_score=False)
            gs.fit(Xtr, ytr)
            tune_time = time.time() - t0
            res = pd.DataFrame(gs.cv_results_)
            cv_rows = [{"params": {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                                   for k, v in prm.items()}, "mean_f1": float(mu), "std_f1": float(sd)}
                       for prm, mu, sd in zip(res["params"], res["mean_test_score"], res["std_test_score"])]
            best = gs.best_params_
            print(name, "best", best, round(gs.best_score_, 4))
            pipe.set_params(**best)
            if name == "svm_rbf":
                pipe.set_params(m__probability=True)
            if name == "random_forest":
                pipe.set_params(m__n_jobs=nj)
            t1 = time.time()
            pipe.fit(Xtr, ytr)
            refit = time.time() - t1
            proba = pipe.predict_proba(Xva)
            pred = pipe.predict(Xva)
            p, note = model_size(name, pipe.named_steps["m"], len(tr))
            summary[name] = {"best_params": {k.replace("m__", ""): (v.item() if hasattr(v, "item") else v)
                                             for k, v in best.items()},
                             "cv_mean_macro_f1": float(gs.best_score_), "cv_grid": cv_rows,
                             "tune_time_s": round(tune_time, 1), "refit_time_s": round(refit, 1), "params": p,
                             "size_note": note}
        f1v = f1_score(yva, pred, average="macro")
        summary[name]["val_macro_f1_quick"] = float(f1v)
        print(f"{name}: val macroF1={f1v:.4f} acc={np.mean(pred == yva):.4f} refit={refit:.1f}s")
        save_preds(name, va, yva, proba, pred)
        if name in ("random_forest", "xgboost"):
            import joblib

            (RES / "ckpt").mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, RES / "ckpt" / f"{name}.joblib", compress=3)
        save_json(summary, summary_path)

    save_json(summary, summary_path)
    if "random_forest" in summary and "xgboost" in summary:
        importance(X, y, tr, va, summary, nj)


def importance(X, y, tr, va, summary, nj):
    import joblib

    import plotstyle as ps

    ps.apply()
    import matplotlib.pyplot as plt

    best = max(["random_forest", "xgboost"], key=lambda n: summary[n]["val_macro_f1_quick"])
    pipe = joblib.load(RES / "ckpt" / f"{best}.joblib")
    Zva = pipe.named_steps["pre"].transform(X[va])
    names = load_json(FEAT / "feature_names.json")["astro"] + [f"HOG-PC{k + 1}" for k in range(50)]
    pretty = {
        "r20": "r20", "r50": "r50", "r80": "r80", "concentration_C": "Concentration C", "asymmetry_A": "Asymmetry A",
        "smoothness_S": "Smoothness S", "gini_G": "Gini G", "M20": "M20", "axis_ratio_q": "Axis ratio q",
        "seg_area_px": "Segment area",
    }

    def nice(n):
        if n in pretty:
            return pretty[n]
        if n.startswith("color_"):
            parts = n.split("_")  # color_inner_ch0_ratio / color_inner_ch0_minus_ch1
            if parts[-1] == "ratio":
                return f"Color {parts[1]} {parts[2]} ratio"
            return f"Color {parts[1]} {parts[2]}-{parts[4]}"
        return n

    m = pipe.named_steps["m"]
    r = permutation_importance(m, Zva, y[va], scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=1 if best == "xgboost" else nj)
    order = np.argsort(-r.importances_mean)[:20]
    df = pd.DataFrame({"feature": [nice(names[i]) for i in range(70)], "mean": r.importances_mean,
                       "std": r.importances_std}).sort_values("mean", ascending=False)
    df.to_csv(RES / "permutation_importance_val.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    yy = np.arange(len(order))[::-1]
    cols = [ps.S[1] if names[i].startswith("HOG") else ps.S[0] for i in order]
    ax.barh(yy, r.importances_mean[order], xerr=r.importances_std[order], color=cols, height=0.7,
            error_kw=dict(ecolor=ps.INK2, lw=0.8, capsize=2))
    ax.set_yticks(yy)
    ax.set_yticklabels([nice(names[i]) for i in order])
    ax.set_xlabel("Drop in validation macro F1 when the feature is permuted (mean ± sd, 10 repeats)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=ps.S[0], label="Astronomy feature"), Patch(color=ps.S[1], label="HOG PCA component")],
              loc="lower right")
    label = {"random_forest": "random forest", "xgboost": "XGBoost"}[best]
    ax.set_title(f"Top 20 features by permutation importance ({label}, validation split)", loc="left")
    ps.save(fig, FIG / "feature_importance.png")
    summary["_importance_model"] = best
    save_json(summary, RES / "classical_cv.json")


if __name__ == "__main__":
    main()
