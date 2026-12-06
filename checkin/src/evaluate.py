"""Step 8: metrics for every model on the validation split (test split locked behind --final)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from common import CLASS_NAMES, RES, add_split_args, eval_indices, load_json

DISPLAY = {
    "majority": "Majority baseline", "logreg": "Logistic regression", "knn": "k-NN", "svm_rbf": "SVM (RBF)",
    "random_forest": "Random forest", "xgboost": "XGBoost", "custom_cnn": "Custom CNN", "resnet50": "ResNet-50",
    "resnet50_noweight": "ResNet-50 (no class weights)", "convnext_tiny": "ConvNeXt-Tiny", "vit_small": "ViT-Small",
    "swin_tiny": "Swin-Tiny",
}
FAMILY = {
    "majority": "baseline", "logreg": "classical", "knn": "classical", "svm_rbf": "classical",
    "random_forest": "classical", "xgboost": "classical", "custom_cnn": "scratch CNN", "resnet50": "pretrained CNN",
    "resnet50_noweight": "pretrained CNN", "convnext_tiny": "pretrained CNN", "vit_small": "pretrained transformer",
    "swin_tiny": "pretrained transformer",
}
ORDER = ["majority", "logreg", "knn", "svm_rbf", "random_forest", "xgboost", "custom_cnn", "resnet50",
         "resnet50_noweight", "convnext_tiny", "vit_small", "swin_tiny"]


def model_info(name):
    if FAMILY[name] in ("baseline", "classical"):
        cv = load_json(RES / "classical_cv.json").get(name, {})
        return {"params": cv.get("params"), "size_note": cv.get("size_note", ""),
                "train_time_s": cv.get("refit_time_s"), "tune_time_s": cv.get("tune_time_s"), "hardware": "CPU",
                "best_params": str(cv.get("best_params", ""))}
    p = RES / "runs" / f"{name}.json"
    if not p.exists():
        return {}
    r = load_json(p)
    return {"params": r["params"], "size_note": "trainable parameters", "train_time_s": r["train_time_s"],
            "tune_time_s": None, "hardware": r["gpu"], "best_params": f"best epoch {r['best_epoch']}/{r['epochs']}",
            "restarts": r.get("restarts", 0)}


def main():
    ap = add_split_args(argparse.ArgumentParser())
    args = ap.parse_args()
    idx_ref = eval_indices(args.split, args.final)  # raises for test without --final
    ref = set(idx_ref.tolist())
    test_idx = set(np.asarray(__import__("common").load_splits()["test"]).tolist())
    rows, per_class = [], []
    cm_dir = RES / f"confusion_{args.split}"
    cm_dir.mkdir(parents=True, exist_ok=True)
    for name in ORDER:
        p = RES / "preds" / f"{name}_{args.split}.npz"
        if not p.exists():
            print("missing", p)
            continue
        d = np.load(p)
        idx, y, proba, pred = d["idx"], d["y_true"], d["proba"], d["y_pred"]
        assert set(idx.tolist()) == ref and len(idx) == len(ref), f"{name}: prediction indices != {args.split} split"
        if args.split != "test":
            assert not (set(idx.tolist()) & test_idx), f"{name}: test indices found in predictions"
        proba = proba / proba.sum(1, keepdims=True)
        try:
            auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
        except ValueError:
            auc = float("nan")
        row = {"model": name, "display": DISPLAY[name], "family": FAMILY[name],
               "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
               "balanced_accuracy": balanced_accuracy_score(y, pred), "roc_auc_ovr_macro": auc, "n": len(y)}
        row.update(model_info(name))
        rows.append(row)
        P, R, F, S = precision_recall_fscore_support(y, pred, labels=list(range(10)), zero_division=0)
        for c in range(10):
            per_class.append({"model": name, "display": DISPLAY[name], "family": FAMILY[name], "class": CLASS_NAMES[c],
                              "precision": P[c], "recall": R[c], "f1": F[c], "support": int(S[c])})
        cm = confusion_matrix(y, pred, labels=list(range(10)), normalize="true")
        pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(cm_dir / f"{name}.csv")
    df = pd.DataFrame(rows)
    nonbase = df[df.family != "baseline"]
    best = nonbase.loc[nonbase.macro_f1.idxmax(), "model"]
    df["best"] = df.model == best
    df.to_csv(RES / f"metrics_{args.split}.csv", index=False)
    pd.DataFrame(per_class).to_csv(RES / f"per_class_{args.split}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[["display", "family", "accuracy", "macro_f1", "balanced_accuracy", "roc_auc_ovr_macro", "params",
                  "train_time_s", "hardware"]].round(4).to_string(index=False))
    print("best model (val macro F1):", best)


if __name__ == "__main__":
    main()
