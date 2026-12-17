"""Rebuild Galaxy10 tables and charts from saved, row-aligned v2 predictions.

No fitting or inference. By default only validation predictions are read.
Use --split test for previously exported test predictions. --include-40
adds a validation-only comparison and replays patience 4 on the 40-epoch logs.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 2026)
CLASSICAL = ("logreg", "knn", "svm", "random_forest", "xgboost")
PRETRAINED = ("resnet50", "convnext_tiny", "vit_small", "swin_tiny")
DEEP = ("scratch_cnn", *PRETRAINED)
MODELS = (*CLASSICAL, *DEEP)
NAMES = {
    "majority": "Majority class", "logreg": "Logistic regression", "knn": "k-NN",
    "svm": "SVM (RBF)", "random_forest": "Random forest", "xgboost": "XGBoost",
    "scratch_cnn": "Custom CNN", "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny",
    "vit_small": "ViT-Small/16", "swin_tiny": "Swin-Tiny",
}
CLASSES = (
    "Disturbed", "Merging", "Round smooth", "In-between smooth", "Cigar smooth",
    "Barred spiral", "Unbarred tight", "Unbarred loose", "Edge-on, no bulge", "Edge-on, bulge",
)
LABELS = np.arange(len(CLASSES))
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "roc_auc")
COLUMNS = ["original_row", "true_label", "predicted_label", *[f"p_{i}" for i in LABELS]]

# Rounded values from the original report, Table 1. Only used after scoring.
# Columns: validation macro F1, then test accuracy, macro F1, balanced accuracy, AUC, F1 SD.
REFERENCE = {
    "majority":      (.026, .150, .026, .100, None, None),
    "logreg":        (.621, .638, .610, .640, .923, None),
    "knn":           (.483, .527, .477, .475, .870, None),
    "svm":           (.628, .655, .625, .632, .930, None),
    "random_forest": (.618, .648, .623, .638, .927, None),
    "xgboost":       (.667, .683, .659, .669, .941, None),
    "scratch_cnn":   (.693, .711, .684, .718, .947, .006),
    "resnet50":      (.832, .841, .817, .837, .978, .003),
    "convnext_tiny": (.871, .874, .855, .866, .984, .002),
    "vit_small":     (.835, .845, .827, .838, .979, .007),
    "swin_tiny":     (.857, .867, .847, .863, .983, .002),
}


def read_json(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frozen_labels(split_dir, split):
    """Check actual IDs, not just counts: v1 and v2 have identical counts."""
    if split not in ("validation", "test"):
        raise ValueError("Only validation and test predictions can be reported")
    indices = read_json(split_dir / f"{split}_indices.json")
    with (split_dir / "sample_manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted((int(r["original_index"]), int(r["label"])) for r in csv.DictReader(stream)
                      if r["split"] == split and r["included"] == "1")
    if not rows or len(set(indices)) != len(indices) or [r for r, _ in rows] != sorted(indices):
        raise ValueError(f"{split}: split indices and manifest disagree or contain duplicates")
    ids, truth = np.asarray(rows).T
    if not np.array_equal(np.unique(truth), LABELS):
        raise ValueError(f"{split}: expected every Galaxy10 class")
    return ids, truth


@dataclass
class Run:
    metrics: dict
    per_class: np.ndarray
    confusion: np.ndarray
    errors: np.ndarray


def score_predictions(path, ids, truth, *, baseline=False):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != COLUMNS:
            raise ValueError(f"{path}: invalid prediction header")
        rows = np.asarray(list(reader), dtype=float)
    if rows.shape != (len(ids), len(COLUMNS)) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: incomplete or non-finite predictions")
    rows = rows[rows[:, 0].argsort()]
    if not np.array_equal(rows[:, 0], ids) or not np.array_equal(rows[:, 1], truth):
        raise ValueError(f"{path}: original rows or true labels disagree with the frozen split")
    probabilities = rows[:, 3:]
    if (np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError(f"{path}: invalid probabilities")
    predicted = probabilities.argmax(axis=1)
    if not np.array_equal(predicted, rows[:, 2]):
        raise ValueError(f"{path}: predicted_label disagrees with probability argmax")
    if baseline and not np.all(predicted == 2):
        raise ValueError(f"{path}: v2 majority baseline must predict Round Smooth")
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=LABELS, zero_division=0,
    )
    metrics = {
        "accuracy": float(np.mean(predicted == truth)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "roc_auc": None if baseline else float(
            roc_auc_score(truth, probabilities, labels=LABELS, multi_class="ovr", average="macro")
        ),
    }
    return Run(metrics, np.column_stack([precision, recall, f1]),
               confusion_matrix(truth, predicted, labels=LABELS), predicted != truth)


def load_runs(runs_dir, split_dir, split, hashes):
    ids, truth = frozen_labels(split_dir, split)
    runs = {}
    for model in NAMES:
        runs[model] = {}
        for seed in SEEDS if model in DEEP else (None,):
            folder = (runs_dir / "deep_v2" / model / f"seed_{seed}" if seed is not None
                      else runs_dir / "classical_v2" / model)
            path = folder / f"{split}_predictions.csv"
            hashes[path.relative_to(runs_dir).as_posix()] = sha256(path.read_bytes()).hexdigest()
            runs[model][seed] = score_predictions(path, ids, truth, baseline=model == "majority")
    return ids, truth, runs


def aggregate(runs):
    """Average each score, not the predicted probabilities, across runs."""
    overall, by_class = {}, {}
    for model, group in runs.items():
        stats = {}
        for name in METRICS:
            values = [run.metrics[name] for run in group.values()]
            stats[name] = None if values[0] is None else float(np.mean(values))
            stats[name + "_sd"] = None if len(values) == 1 else float(np.std(values, ddof=1))
        overall[model] = stats
        scores = np.stack([run.per_class for run in group.values()])
        by_class[model] = (scores.mean(axis=0), scores.std(axis=0, ddof=1) if len(scores) > 1 else None)
    return overall, by_class


def hypothesis(by_class):
    """Descriptive family-level rule inferred from Table 2, not a significance test."""
    rows = []
    for i in (0, 1):
        row = {"class": CLASSES[i]}
        for m in PRETRAINED:
            mean, sd = by_class[m]
            row[m] = float(mean[i, 1])
            row[m + "_sd"] = float(sd[i, 1])
        row["cnn_mean"] = (row["resnet50"] + row["convnext_tiny"]) / 2
        row["transformer_mean"] = (row["vit_small"] + row["swin_tiny"]) / 2
        row["delta"] = row["transformer_mean"] - row["cnn_mean"]
        row["max_seed_sd"] = max(row[m + "_sd"] for m in PRETRAINED)
        row["transformer_gain_exceeds_sd"] = row["delta"] > row["max_seed_sd"]
        rows.append(row)
    return rows


def error_overlap(runs):
    # As in Figure 10, use only seed 42 and exclude the majority baseline.
    errors = np.stack([runs[m][42 if m in DEEP else None].errors for m in MODELS])
    intersection = errors.astype(np.int64) @ errors.T
    sizes = errors.sum(axis=1)
    union = sizes[:, None] + sizes - intersection
    # Two empty error sets are identical by convention.
    jaccard = np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union > 0)
    return jaccard, errors.all(axis=0), ~errors.any(axis=0)


def replay_early_stop(scores, patience=4):
    """Return best validation F1 and stopping epoch using train_deep.py's strict '>' rule."""
    best, best_epoch = -1., 0
    for epoch, score in enumerate(scores, 1):
        if score > best:
            best, best_epoch = score, epoch
        if epoch - best_epoch >= patience:
            return best, epoch
    return best, len(scores)


def training_records(runs_dir, include_40):
    histories, costs, budgets = {}, [], []
    for model in DEEP:
        histories[model] = []
        times, parameters = [], []
        for seed in SEEDS:
            folder = Path(model) / f"seed_{seed}"
            training = runs_dir / "deep_v2" / folder
            metrics = read_json(training / "validation_metrics.json")
            history = read_json(training / "history.json")
            if (metrics["model"] != model or metrics["seed"] != seed or metrics["smoke_test"]
                    or not 1 <= len(history) <= 12 or len(history) != metrics["epochs_completed"]
                    or [h["epoch"] for h in history] != list(range(1, len(history) + 1))):
                raise ValueError(f"{training}: incorrect training record")
            if (training / "config.json").exists():
                config = read_json(training / "config.json")
                if (config["epochs"] != 12 or config["patience"] != 4
                        or config["model"] != model or config["seed"] != seed
                        or config["split_id"] != metrics["split_id"]):
                    raise ValueError(f"{training}: expected the main 12-epoch training configuration")
            histories[model].append(history)
            times.append(metrics["epoch_compute_seconds"])
            parameters.append(metrics.get("trainable_parameters"))
            if include_40:
                extended = runs_dir / "deep_v2_40" / folder
                history40 = read_json(extended / "history.json")
                if [h["epoch"] for h in history40] != list(range(1, 41)):
                    raise ValueError(f"{extended}: expected a complete 40-epoch history")
                if (extended / "config.json").exists():
                    config40 = read_json(extended / "config.json")
                    if (config40["epochs"] != 40 or config40["patience"] != 0 or config40["smoke_test"]
                            or config40["model"] != model or config40["seed"] != seed
                            or config40["split_id"] != metrics["split_id"]):
                        raise ValueError(f"{extended}: expected a matching 40-epoch run without early stopping")
                scores = [h["macro_f1"] for h in history40]
                replay_score, stop_epoch = replay_early_stop(scores)
                budgets.append({"model": model, "seed": seed,
                                "main_12": max(h["macro_f1"] for h in history),
                                "replay_40_patience_4": replay_score, "replay_stop_epoch": stop_epoch,
                                "full_40_best": max(scores)})
        counts = set(parameters) - {None}
        if len(counts) > 1:
            raise ValueError(f"{model}: inconsistent trainable parameter counts")
        costs.append({"model": model, "trainable_parameters": next(iter(counts), None),
                      "mean_epoch_compute_seconds_per_run": np.mean(times),
                      "sd_epoch_compute_seconds_per_run": np.std(times, ddof=1)})
    return histories, costs, budgets


def save_tables(out, split, ids, truth, runs, overall, by_class, validation, h1, jaccard, missed, correct):
    table, per_class, comparisons = [], [], []
    for model, stats in overall.items():
        table.append({"model": model, "split": split, "runs": len(runs[model]),
                      **stats, "validation_macro_f1": validation[model]["macro_f1"]})
        mean, sd = by_class[model]
        for i, name in enumerate(CLASSES):
            row = {"model": model, "class_id": i, "class": name, "support": (truth == i).sum()}
            for j, measure in enumerate(("precision", "recall", "f1")):
                row[measure] = mean[i, j]
                row[measure + "_sd"] = None if sd is None else sd[i, j]
            per_class.append(row)
        val_f1, *test_reference = REFERENCE[model]
        reference = {"macro_f1": val_f1} if split == "validation" else dict(
            zip((*METRICS, "macro_f1_sd"), test_reference, strict=True)
        )
        for metric, value in reference.items():
            if value is not None:
                comparisons.append({"model": model, "split": split, "metric": metric,
                                    "observed": stats[metric], "report_rounded": value,
                                    "difference": stats[metric] - value})
    write_csv(out / "table1.csv", table)
    write_csv(out / "table2_h1.csv", h1)
    write_csv(out / "per_class.csv", per_class)
    write_csv(out / "comparison_to_report.csv", comparisons)
    write_csv(out / "individual_runs.csv", [
        {"model": model, "seed": seed, **run.metrics}
        for model, group in runs.items() for seed, run in group.items()
    ])
    write_csv(out / "jaccard.csv", [{"model": model, **dict(zip(MODELS, values, strict=True))}
                                   for model, values in zip(MODELS, jaccard, strict=True)])
    write_csv(out / "shared_errors.csv", [
        {"original_row": i, "true_label": label, "all_wrong": wrong, "all_correct": right}
        for i, label, wrong, right in zip(ids, truth, missed, correct, strict=True)
    ])


def criteria(overall, by_class):
    # Fixed in advance from the report, never chosen by the new test rankings.
    conv = overall["convnext_tiny"]
    classical = overall["xgboost"]["macro_f1"]
    scratch = overall["scratch_cnn"]["macro_f1"]
    recalls = by_class["convnext_tiny"][0][:, 1]
    return {
        "deep_model": "convnext_tiny", "classical_model": "xgboost",
        "T1": {"accuracy": conv["accuracy"], "macro_f1": conv["macro_f1"],
               "met": conv["accuracy"] >= .85 and conv["macro_f1"] >= .80},
        "T2": {"gain": conv["macro_f1"] - classical, "met": conv["macro_f1"] - classical >= .10},
        "T3": {"minimum_recall": float(recalls.min()), "class": CLASSES[recalls.argmin()],
               "met": bool(recalls.min() >= .60)},
        "scratch_minus_classical": scratch - classical,
        "fine_tuned_minus_scratch": conv["macro_f1"] - scratch,
    }


def make_figures(out, split, overall, by_class, runs, jaccard, histories, budgets):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    def plot(width, height, columns=1):
        figure = Figure(figsize=(width, height), layout="constrained")
        return figure, figure.subplots(1, columns)

    def save(figure, name):
        figure.savefig(out / (name + ".png"), dpi=165, facecolor="white", bbox_inches="tight", pad_inches=.12)
        figure.clear()

    def heatmap(axis, values, rows, columns, x_label, y_label):
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(range(len(columns)), columns, rotation=42, ha="right")
        axis.set_yticks(range(len(rows)), rows)
        axis.set(xlabel=x_label, ylabel=y_label)
        for (y, x), value in np.ndenumerate(values):
            axis.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=9,
                      color="white" if value >= .55 else "#132539")
        return image

    names = [NAMES[m] for m in MODELS]
    deep_names = [NAMES[m] for m in DEEP]
    colors = ["#64748b", "#b85b08", "#116ca1", "#127762"]
    families = ["Classical", "Scratch CNN", "Pretrained CNN", "Transformer"]
    palette = [colors[0]] * len(CLASSICAL) + [colors[1]] + [colors[2]] * 2 + [colors[3]] * 2
    fig, ax = plot(10.5, 6)
    means = [overall[m]["macro_f1"] for m in MODELS]
    errors = [overall[m]["macro_f1_sd"] or 0 for m in MODELS]
    ax.barh(names, means, xerr=errors, color=palette, height=.64)
    for index, (mean, sd) in enumerate(zip(means, errors, strict=True)):
        ax.text(mean + sd + .012, index, f"{mean:.3f}", va="center")
    ax.invert_yaxis()
    baseline = ax.axvline(overall["majority"]["macro_f1"], ls=":", color="black", label="Majority")
    ax.set(xlim=(0, max(1., np.max(np.add(means, errors)) + .12)), xlabel="Macro F1",
           title=f"Macro F1 on {split} data · deep models show mean ± sample SD over 3 seeds")
    handles = [Patch(color=c, label=n) for c, n in zip(colors, families, strict=True)]
    ax.legend(handles=[*handles, baseline], loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    save(fig, "figure04_macro_f1")

    fig, ax = plot(11, 7)
    recalls = np.array([by_class[m][0][:, 1] for m in MODELS])
    image = heatmap(ax, recalls, names, CLASSES, "True class", "Model")
    fig.colorbar(image, ax=ax, label="Recall")
    ax.set_title(f"Per-class recall on {split} data · deep models averaged over 3 seeds")
    save(fig, "figure05_recall")

    fig, axes = plot(16, 7, 2)
    for ax, model in zip(axes, ("xgboost", "convnext_tiny"), strict=True):
        pooled = sum(run.confusion for run in runs[model].values())
        fractions = pooled / pooled.sum(axis=1, keepdims=True)
        image = heatmap(ax, fractions, CLASSES, CLASSES, "Predicted class", "True class")
        ax.set_title(NAMES[model] + (" · 3 seeds pooled" if model in DEEP else ""))
    fig.colorbar(image, ax=axes, label="Fraction of true class")
    fig.suptitle(f"Row-normalized confusion matrices · {split}")
    save(fig, "figure06_confusion")

    fig, axes = plot(13, 5, 2)
    for ax, metric, title in zip(axes, ("train_loss", "macro_f1"),
                                ("Weighted training loss", "Validation macro F1"), strict=True):
        for model, histories_for_model in histories.items():
            # Only runs still active contribute after another seed stops early.
            values = np.full((len(SEEDS), max(map(len, histories_for_model))), np.nan)
            for i, history in enumerate(histories_for_model):
                values[i, :len(history)] = [h[metric] for h in history]
            epochs = np.arange(1, values.shape[1] + 1)
            line, = ax.plot(epochs, np.nanmean(values, axis=0), label=NAMES[model])
            ax.fill_between(epochs, np.nanmin(values, axis=0), np.nanmax(values, axis=0),
                            color=line.get_color(), alpha=.10)
        ax.set(xlabel="Epoch", ylabel=title, xticks=range(1, 13))
        ax.grid(axis="y", alpha=.16)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle("12-epoch budget · mean and range across active seeds")
    save(fig, "figure07_learning_curves")

    fig, axes = plot(12, 5.5, 2)
    for i, ax in enumerate(axes):
        for x, model in enumerate(PRETRAINED):
            values = [run.per_class[i, 1] for run in runs[model].values()]
            ax.scatter(x + np.array([-.08, 0, .08]), values, color=colors[2 + x // 2],
                       label="Individual seeds" if x == 0 else None)
            ax.errorbar(x, np.mean(values), yerr=np.std(values, ddof=1), fmt="D", capsize=4,
                        color="#1b2537", label="Mean ± sample SD" if x == 0 else None)
        for group, pair in enumerate((PRETRAINED[:2], PRETRAINED[2:])):
            mean = np.mean([by_class[m][0][i, 1] for m in pair])
            ax.axhline(mean, color=colors[group + 2], ls="--", label=f"{families[group+2]} mean {mean:.3f}")
        ax.set_xticks(range(4), deep_names[1:], rotation=20, ha="right")
        ax.set(title=CLASSES[i], ylabel="Recall", xlabel="Model")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.31), ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"H1 · pretrained model recall on {split} data")
    save(fig, "figure08_h1")

    if budgets:
        fig, ax = plot(11, 5)
        for i, (field, label) in enumerate((("main_12", "12 epochs, patience 4"),
                                            ("replay_40_patience_4", "40 epochs, patience 4 replay"),
                                            ("full_40_best", "40 epochs, no early stop"))):
            values = [[r[field] for r in budgets if r["model"] == m] for m in DEEP]
            ax.errorbar(np.arange(len(DEEP)) + (i-1)*.16, np.mean(values, axis=1),
                        yerr=np.std(values, axis=1, ddof=1), fmt=("o", "s", "^")[i], capsize=4, label=label)
        ax.set_xticks(np.arange(len(DEEP)), deep_names)
        ax.set(xlabel="Model", ylabel="Best validation macro F1",
               title="Validation only · training budget comparison (mean ± sample SD)")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        save(fig, "figure09_budget")

    fig, ax = plot(11, 7)
    image = heatmap(ax, jaccard, names, names, "Model", "Model")
    fig.colorbar(image, ax=ax, label="Jaccard overlap")
    ax.set_title(f"Overlap of misclassified images on {split} data · deep models use seed 42")
    save(fig, "figure10_overlap")


def generate(runs_dir, split_dir, output_dir, split="validation", include_40=False):
    hashes = {}
    ids, truth, runs = load_runs(runs_dir, split_dir, split, hashes)
    overall, by_class = aggregate(runs)
    validation = overall
    if split == "test":
        validation, _ = aggregate(load_runs(runs_dir, split_dir, "validation", hashes)[2])
    histories, costs, budgets = training_records(runs_dir, include_40)
    h1 = hypothesis(by_class)
    jaccard, missed, correct = error_overlap(runs)
    summary = {
        "split": split, "images": len(ids), "deep_seeds": SEEDS,
        "purpose": "Independent reproduction. Validation criteria are descriptive only.",
        "h1_rule": "Reconstructed from Table 2. Both transformer gains must exceed the largest "
                   "individual pretrained model's sample SD for that class.",
        "h1_supported": all(r["transformer_gain_exceeds_sd"] for r in h1),
        "criteria": criteria(overall, by_class),
        "overlap_deep_seed": 42, "all_wrong": int(missed.sum()), "all_correct": int(correct.sum()),
        "all_wrong_by_class": dict(zip(CLASSES, np.bincount(truth[missed], minlength=10).tolist())),
        "budget_40": "Validation only, patience 4 replayed on full runs" if include_40 else "Not included",
        "prediction_sha256": hashes,
    }
    out = output_dir / split
    out.mkdir(parents=True, exist_ok=True)
    save_tables(out, split, ids, truth, runs, overall, by_class, validation, h1, jaccard, missed, correct)
    write_csv(out / "costs.csv", costs)
    if budgets:
        write_csv(out / "validation_budgets.csv", budgets)
    make_figures(out, split, overall, by_class, runs, jaccard, histories, budgets)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "metadata/data_v2")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, help="Parent of validation/ or test/ (default: RUNS/report_v2)")
    parser.add_argument("--include-40", action="store_true", help="Include 40-epoch validation histories and replay")
    args = parser.parse_args()
    out = generate(args.runs_dir, args.split_dir, args.output_dir or args.runs_dir / "report_v2",
                   args.split, args.include_40)
    print(f"Saved {args.split} report to {out}")


if __name__ == "__main__":
    main()
