"""Compare depth-4 XGBoost with and without metadata on validation only."""

from statistics import mean, stdev

from threadpoolctl import threadpool_limits

from evaluate_classical_v2 import check_artifacts
import train_classical_v2 as training


DEPTH_FOUR = {"max_depth": 4}


def compare():
    data = training.load_rows(("train", "validation"))
    train, val = data["train"], data["validation"]
    source = training.OUTPUT
    hashes, choices, predictions = check_artifacts(source, train, val)
    if choices[training.ABLATION]["params"] != DEPTH_FOUR:
        raise ValueError("The metadata model must use depth 4.")
    folds = [training.read_json(source / f"fold_{k}.json")["scores"]
             for k in range(1, training.NUM_FOLDS + 1)]
    # The main comparison may select another depth. Keep its predictions untouched.
    if choices["xgboost"]["params"] == DEPTH_FOUR:
        image = predictions["xgboost"]
    else:
        with threadpool_limits(limits=1):
            _, (x, z), _ = training.design(train, val)
            model = training.fit_model("xgboost", DEPTH_FOUR, x, train.y)
            image = training.probabilities(model, z)
    out = training.ROOT / "runs" / "metadata_v2"
    result = {"max_depth": 4, "split": "validation", "training_config_sha256": hashes["config.json"]}
    for name, values in (("xgboost", image), (training.ABLATION, predictions[training.ABLATION])):
        index = training.GRID[name].index(DEPTH_FOUR)
        cv = [fold[name][index] for fold in folds]
        path = out / name / "validation_predictions.csv"
        training.publish(path, training.prediction_csv(val, values))
        result[name] = {"fold_macro_f1": cv, "cv_mean": mean(cv), "cv_sd": stdev(cv),
                        "validation": training.metrics(val.y, values),
                        "prediction_sha256": training.digest(path)}
    gain = (result[training.ABLATION]["validation"]["macro_f1"]
            - result["xgboost"]["validation"]["macro_f1"])
    result["validation_macro_f1_gain"] = gain
    training.save_json(out / "comparison.json", result)
    return result


if __name__ == "__main__":
    print("Validation macro F1 gain from metadata", compare()["validation_macro_f1_gain"])
