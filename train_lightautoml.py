import json
from pathlib import Path

import pandas as pd
from lightautoml.automl.presets.tabular_presets import TabularAutoML
from lightautoml.tasks import Task
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


FEATURES = [
    "Pclass", "Age", "SibSp", "Parch", "Fare",
    "FamilySize", "IsAlone", "HasCabin", "FarePerPerson", "Child", "Mother",
    "Sex", "Embarked", "Title", "FamilyCategory", "Deck",
]
TARGET = "Survived"


def main():
    project = Path(__file__).resolve().parent
    train = pd.read_csv(project / "data/train.csv")
    test = pd.read_csv(project / "data/test.csv")

    automl = TabularAutoML(task=Task("binary", metric="auc"), timeout=60, cpu_limit=2)
    automl.fit_predict(train[FEATURES + [TARGET]], roles={"target": TARGET}, verbose=1)

    probability = automl.predict(test[FEATURES]).data[:, 0]
    predicted = (probability > 0.5).astype(int)
    actual = test[TARGET]
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probability),
    }
    predictions = pd.DataFrame({
        "passenger_id": test["PassengerId"],
        "actual": actual,
        "predicted": predicted,
        "probability": probability,
    })

    output = project / "evaluation_lightautoml"
    output.mkdir(exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(output / "predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
