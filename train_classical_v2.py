"""Select Galaxy10 classifiers by training-only grouped CV on the data v2 split."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import h5py
from joblib import Parallel, delayed, parallel_config
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from galaxy_features import (
    DEFAULT_CONFIG, HOG_DIM, N_SCALARS, extraction_fingerprint,
    make_preprocessor, positions_for_original_indices,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "runs/classical_v2"
SPLIT = ROOT / "metadata/data_v2"
RAW = ROOT / "data/raw/Galaxy10_DECals_NoDuplicated.h5"
FEATURES = ROOT / "data/processed/features_v1/raw_features.npz"
SEED = 42
NUM_FOLDS = 5
CLASSES = np.arange(10)
HEADER = ["original_row", "true_label", "predicted_label", *[f"p_{c}" for c in CLASSES]]
ABLATION = "xgboost_metadata"
# Candidates are ordered. Exact CV ties select the first entry, never a validation result.
GRID = {
    "majority": [{}],
    "logreg": [{"C": c} for c in (0.01, 0.1, 1, 10)],
    "knn": [{"n_neighbors": k, "weights": w} for k in (5, 15, 31) for w in ("uniform", "distance")],
    "svm": [{"C": c} for c in (1, 10)],
    "random_forest": [{"max_depth": d, "min_samples_leaf": m} for d in (None, 20) for m in (1, 3)],
    "xgboost": [{"max_depth": d} for d in (4, 6)],
    ABLATION: [{"max_depth": 4}],
}
MAIN_MODELS = tuple(name for name in GRID if name != ABLATION)


@dataclass
class Rows:
    ids: np.ndarray
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    metadata: np.ndarray | None = None

    def take(self, indices):
        meta = None if self.metadata is None else self.metadata[indices]
        return Rows(self.ids[indices], self.X[indices], self.y[indices], self.groups[indices], meta)


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def publish(path, content):
    """Publish a complete immutable file, even if another worker finishes first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(content)
    try:
        if os.name == "nt":
            # On Windows rename refuses to replace an existing destination.
            tmp.rename(path)
        else:
            os.link(tmp, path)
    except FileExistsError:
        if path.read_bytes() != content:
            raise FileExistsError(f"{path} differs from this run. Use a fresh output directory.")
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, value):
    publish(path, (json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n").encode())


def configuration():
    summary = read_json(SPLIT / "summary.json")
    record = read_json(ROOT / "metadata/features_v1/extraction.json")
    if not read_json(SPLIT / "validation_report.json")["all_checks_passed"]:
        raise ValueError("Validate data v2 before running classical models.")
    for name in ("sample_manifest.csv", "train_indices.json", "validation_indices.json", "test_indices.json"):
        if digest(SPLIT / name) != summary["artifact_sha256"][name]:
            raise ValueError(f"Invalid data v2 checksum for {name}")
    if not (summary["raw_md5"] == record["key"]["raw_md5"] == digest(RAW, "md5")):
        raise ValueError("The descriptors and split must derive from the same raw data.")
    if (digest(FEATURES) != record["raw_matrix_sha256"]
            or record["key"]["extraction_fingerprint"] != extraction_fingerprint(DEFAULT_CONFIG)
            or record["key"]["manifest_sha256"] != digest(ROOT / "metadata/data_v1/sample_manifest.csv")):
        raise ValueError("Unverified raw feature cache. Rebuild with build_features.py.")
    packages = ("numpy", "scipy", "scikit-learn", "scikit-image", "h5py", "xgboost", "joblib")
    environment = {name: version(name) for name in packages}
    if environment["xgboost"] != "3.2.0" or environment["scikit-learn"] != "1.6.1":
        raise ValueError("Install xgboost==3.2.0 and scikit-learn==1.6.1 for this protocol.")
    return {
        "split": "data_v2", "split_sha256": digest(SPLIT / "summary.json"),
        "raw_md5": summary["raw_md5"], "raw_features_sha256": record["raw_matrix_sha256"],
        "code_sha256": {name: digest(ROOT / name) for name in ("train_classical_v2.py", "galaxy_features.py")},
        "environment": {**environment, "python": platform.python_version()},
        "seed": SEED, "blas_threads": 1, "cv": "StratifiedGroupKFold", "n_splits": NUM_FOLDS,
        "shuffle": True, "selection": "highest mean fold macro F1 using probability argmax",
        "grid": GRID, "ablation": "validation only, nonpositive or nonfinite metadata treated as missing",
    }


def check_membership(splits, assignment):
    seen = set()
    owners = {}
    for name, ids in splits.items():
        if not ids or ids != sorted(set(ids)):
            raise ValueError(f"Empty, unsorted or duplicate IDs in {name}")
        for row in ids:
            if row in seen or row not in assignment or assignment[row][0] != name:
                raise ValueError(f"Split membership mismatch for row {row}")
            group = assignment[row][1]
            if owners.setdefault(group, name) != name:
                raise ValueError(f"Neighbor group {group} spans splits")
            seen.add(row)
    if seen != assignment.keys():
        raise ValueError("Split and manifest coverage differ")


def load_rows(partitions=("train", "validation")):
    """Read v2 labels only for requested rows. Raw descriptors have no learned transforms."""
    splits = {name: read_json(SPLIT / f"{name}_indices.json") for name in ("train", "validation", "test")}
    with (SPLIT / "sample_manifest.csv").open(newline="", encoding="utf-8") as stream:
        assignment = {int(row["original_index"]): (row["split"], int(row["group_id"]))
                      for row in csv.DictReader(stream) if row["included"] == "1"}
    check_membership(splits, assignment)
    with np.load(FEATURES, allow_pickle=False) as cache:
        ids, raw = cache["original_indices"], cache["X"]
    if set(ids) != assignment.keys() or raw.shape != (len(ids), N_SCALARS + HOG_DIM):
        raise ValueError("Raw descriptor rows or schema differ from the v2 manifest.")
    result = {}
    with h5py.File(RAW, "r") as data:
        for name in partitions:
            rows = np.asarray(splits[name], dtype=np.int64)
            positions = positions_for_original_indices(ids, rows)
            labels = data["ans"][rows].astype(np.int64)
            if not np.array_equal(np.unique(labels), CLASSES):
                raise ValueError(f"Unexpected class IDs in {name}.")
            meta = None
            if name != "test":
                meta = np.column_stack([data[key][rows] for key in ("redshift", "pxscale")]).astype(float)
                meta[(meta <= 0) | ~np.isfinite(meta)] = np.nan
            result[name] = Rows(rows, raw[positions], labels, np.array([assignment[i][1] for i in rows]), meta)
    return result


def split_folds(rows):
    splitter = StratifiedGroupKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
    for fit, held in splitter.split(rows.X, rows.y, rows.groups):
        if np.intersect1d(rows.groups[fit], rows.groups[held]).size:
            raise ValueError("Neighbor group spans CV folds.")
        yield fit, held


def design(fit, held):
    # One fit per fold shared by every candidate. No labels enter either transform.
    prep = make_preprocessor(n_hog_components=64, random_state=SEED)
    x, z = prep.fit_transform(fit.X), prep.transform(held.X)
    meta = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(fit.metadata)
    extra = (np.column_stack((x, meta.transform(fit.metadata))),
             np.column_stack((z, meta.transform(held.metadata))))
    return prep, (x, z), extra


def classifier(name, params):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED, **params)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=1, **params)
    if name == "svm":
        return SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED, **params)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                      n_jobs=1, random_state=SEED, **params)
    if name in ("xgboost", ABLATION):
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=1, random_state=SEED, **params)
    raise ValueError(f"Unknown model: {name}")


def fit_model(name, params, X, y):
    model = classifier(name, params)
    kwargs = {}
    if name in ("xgboost", ABLATION):
        kwargs["sample_weight"] = compute_sample_weight("balanced", y)
    model.fit(X, y, **kwargs)
    if not np.array_equal(model.classes_, CLASSES):
        raise ValueError(f"{name}: training data must contain all ten classes.")
    return model


def probabilities(model, X):
    p = np.asarray(model.predict_proba(X), dtype=float)
    if (p.shape != (len(X), len(CLASSES)) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, rtol=1e-5)):
        raise ValueError("Expected ten finite probabilities summing to one per row.")
    return p / p.sum(axis=1, keepdims=True)


def metrics(y, p):
    pred = p.argmax(axis=1)
    return {"examples": len(y), "macro_f1": float(f1_score(y, pred, average="macro")),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, p, multi_class="ovr", average="macro"))}


def prediction_csv(rows, p):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    for row, label, scores in zip(rows.ids, rows.y, p, strict=True):
        writer.writerow([int(row), int(label), int(scores.argmax()), *[format(a, ".17g") for a in scores]])
    return out.getvalue().encode()

def score_fold(number, train, fit_idx, held_idx, output, config_hash):
    path = output / f"fold_{number}.json"
    fold = {"config_sha256": config_hash, "fold": number, "held_rows": train.ids[held_idx].tolist()}
    if path.exists():
        saved = read_json(path)
        if any(saved[k] != v for k, v in fold.items()):
            raise ValueError(f"Different split or configuration in {path}")
        return saved["scores"]
    with threadpool_limits(limits=1):
        fit, held = train.take(fit_idx), train.take(held_idx)
        _, image, extra = design(fit, held)
        scores = {}
        for name, candidates in GRID.items():
            X, Z = extra if name == ABLATION else image
            scores[name] = []
            for params in candidates:
                model = fit_model(name, params, X, fit.y)
                preds = probabilities(model, Z).argmax(axis=1)
                scores[name].append(float(f1_score(held.y, preds, average="macro")))
                del model
            print(f"CV fold {number}: {name} complete", flush=True)
    save_json(path, {**fold, "scores": scores})
    return scores


def select(scores):
    if len(scores) != NUM_FOLDS:
        raise ValueError("All CV folds are required.")
    selection = {}
    for name, candidates in GRID.items():
        values = np.asarray([fold[name] for fold in scores])
        if (values.shape != (NUM_FOLDS, len(candidates)) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any()):
            raise ValueError(f"Invalid CV scores for {name}")
        means = values.mean(axis=0)
        best = int(means.argmax())
        selection[name] = {"params": candidates[best], "mean_macro_f1": float(means[best]),
                           "sd_macro_f1": float(values[:, best].std(ddof=1)),
                           "candidate_means": means.tolist()}
    return selection


def train(output, jobs):
    config = configuration()
    config_path = output / "config.json"
    if output.exists() and any(output.iterdir()) and not config_path.is_file():
        raise FileExistsError("No matching configuration. Choose an empty output directory.")
    save_json(config_path, config)
    config_hash = digest(config_path)
    data = load_rows()
    train_rows, val = data["train"], data["validation"]
    print(f"Training on {len(train_rows.ids)} images, {jobs} parallel CV folds.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        scores = Parallel(n_jobs=jobs)(
            delayed(score_fold)(n, train_rows, fit, held, output, config_hash)
            for n, (fit, held) in enumerate(split_folds(train_rows), 1)
        )
    selection = select(scores)
    save_json(output / "selection.json", selection)
    with threadpool_limits(limits=1):
        _, image, extra = design(train_rows, val)
        for name, result in selection.items():
            folder = output / name
            info = folder / "validation_metrics.json"
            predictions = folder / "validation_predictions.csv"
            if info.exists():
                saved = read_json(info)
                if (saved["config_sha256"] != config_hash or saved["selection"] != result
                        or saved["prediction_sha256"] != digest(predictions)):
                    raise ValueError(f"Inconsistent saved results in {folder}")
                continue
            X, Z = extra if name == ABLATION else image
            model = fit_model(name, result["params"], X, train_rows.y)
            p = probabilities(model, Z)
            del model
            stats = metrics(val.y, p)
            publish(predictions, prediction_csv(val, p))
            save_json(info, {**stats, "model": name, "selection": result, "config_sha256": config_hash,
                             "prediction_sha256": digest(predictions)})
            print(f"{name} {result['params']}: CV {result['mean_macro_f1']:.5f}, "
                  f"validation macro F1 {stats['macro_f1']:.5f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, choices=range(1, NUM_FOLDS + 1), default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    train(args.output_dir.resolve(), args.jobs)
