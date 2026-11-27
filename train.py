import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from joblib import dump
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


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


def make_estimator(params, seed):
    estimators = {
        "forest": RandomForestClassifier,
        "logistic": LogisticRegression,
        "tree": DecisionTreeClassifier,
    }
    name = params["model"]
    if name not in estimators:
        raise ValueError(f"Unknown model {name!r}. Choose: {', '.join(estimators)}")
    return estimators[name](random_state=seed, **params[name])


def make_pipeline(numeric, categorical, estimator):
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def main():
    params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    data = pd.read_csv("data/train.csv")
    y = data["Survived"]
    X = data.drop(columns="Survived")
    numeric, categorical = FEATURE_SETS[params["features"]]
    seed = params["cv"]["random_state"]
    pipeline = make_pipeline(numeric, categorical, make_estimator(params, seed))
    pipeline.fit(X, y)
    output = Path("model")
    output.mkdir(exist_ok=True)
    dump(pipeline, output / "model.joblib")
    print(f"Saved trained model to {output / 'model.joblib'}")


if __name__ == "__main__":
    main()
