import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import load
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


FEATURE_SETS = {
    "baseline": (
        ["Pclass", "Age", "SibSp", "Parch", "Fare"],
        ["Sex", "Embarked"],
    ),
    "extended": (
        ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone",
         "HasCabin", "FarePerPerson", "Child", "Mother"],
        ["Sex", "Embarked", "Title", "FamilyCategory", "Deck"],
    ),
}


def main():
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    data = pd.read_csv("data/test.csv")
    y = data["Survived"]
    X = data.drop(columns="Survived")
    numeric, categorical = FEATURE_SETS[params["features"]]
    features = numeric + categorical
    model = load("model/model.joblib")

    predicted = model.predict(X)
    probability = model.predict_proba(X)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y, predicted),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
    }

    output = Path("evaluation")
    output.mkdir(exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    predictions = pd.DataFrame({
        "passenger_id": X["PassengerId"],
        "actual": y,
        "predicted": predicted,
        "probability": probability,
    })
    predictions.to_csv(output / "predictions.csv", index=False)
    fpr, tpr, _ = roc_curve(y, probability)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(output / "roc.csv", index=False)
    importance = permutation_importance(
        model, X[features], y, scoring="accuracy", n_repeats=5,
        random_state=params["cv"]["random_state"],
    )
    pd.DataFrame({
        "feature": features,
        "accuracy_drop": np.mean(importance.importances, axis=1),
    }).to_csv(output / "importance.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
