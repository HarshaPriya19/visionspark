"""Compare classifiers on the wine data and regressors on a synthetic line."""

import io
import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "output.txt"

# 12-row walkthrough table. Hours and a practice score, pass or fail.
SUPPLIED_X = np.array(
    [
        [1.0, 40.0],
        [1.5, 45.0],
        [2.0, 48.0],
        [2.0, 50.0],
        [2.5, 55.0],
        [3.0, 58.0],
        [3.5, 70.0],
        [4.0, 75.0],
        [4.5, 80.0],
        [5.0, 85.0],
        [5.5, 88.0],
        [6.0, 90.0],
    ],
    dtype=float,
)
SUPPLIED_Y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# 16 synthetic rows for y = 2x + 1. Includes 0, negatives, and duplicate x values.
REG_X = np.array(
    [[0.0], [-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0], [4.0],
     [1.0], [2.0], [-3.0], [5.0], [-1.0], [4.0], [6.0], [-4.0]],
    dtype=float,
)
REG_Y = 2.0 * REG_X[:, 0] + 1.0


def split_data(X, y, stratify=False, random_state=0):
    groups = y if stratify else None
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=groups
    )
    dev_groups = y_dev if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=random_state, stratify=dev_groups
    )
    return X_train, X_val, X_dev, X_test, y_train, y_val, y_dev, y_test


def compare_classifiers(title, models, X, y):
    print(title)
    print(f"  rows = {len(y)}")
    X_train, X_val, X_dev, X_test, y_train, y_val, y_dev, y_test = split_data(
        X, y, stratify=True
    )
    print(f"  train {len(y_train)}, validation {len(y_val)}, held-out {len(y_test)}")
    scores = []
    for name, model in models:
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        accuracy = float(accuracy_score(y_val, fitted.predict(X_val)))
        scores.append((accuracy, name, model))
        print(f"  {name}: validation accuracy {accuracy:.4f}")
    best = max(item[0] for item in scores)
    tied = [item for item in scores if abs(item[0] - best) <= 1e-8]
    accuracy, name, prototype = tied[0]
    if len(tied) > 1:
        print("  tie on validation accuracy: " + ", ".join(item[1] for item in tied))
    print(f"  selected by validation accuracy: {name} ({accuracy:.4f})")
    winner = clone(prototype)
    winner.fit(X_dev, y_dev)
    held_pred = winner.predict(X_test)
    held_accuracy = float(accuracy_score(y_test, held_pred))
    print(f"  held-out accuracy after refit on the development rows: {held_accuracy:.4f}")
    print("  held-out examples (true category -> predicted category):")
    for true_label, pred_label in list(zip(y_test, held_pred))[:8]:
        print(f"    {int(true_label)} -> {int(pred_label)}")
    return name, held_accuracy


def compare_regressors(title, models, X, y):
    print(title)
    print(f"  rows = {len(y)}")
    print(f"  unique x values = {len(np.unique(X, axis=0))} of {len(X)}")
    X_train, X_val, X_dev, X_test, y_train, y_val, y_dev, y_test = split_data(X, y)
    print(f"  train {len(y_train)}, validation {len(y_val)}, held-out {len(y_test)}")
    scores = []
    for name, model in models:
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        error = float(mean_squared_error(y_val, fitted.predict(X_val)))
        scores.append((error, name, model))
        print(f"  {name}: validation mean squared error {error:.4f}")
    best = min(item[0] for item in scores)
    tied = [item for item in scores if abs(item[0] - best) <= 1e-8]
    error, name, prototype = tied[0]
    if len(tied) > 1:
        print("  tie on validation error: " + ", ".join(item[1] for item in tied))
    print(f"  selected by validation error: {name} ({error:.4f})")
    winner = clone(prototype)
    winner.fit(X_dev, y_dev)
    held_pred = winner.predict(X_test)
    held_error = float(mean_squared_error(y_test, held_pred))
    print(f"  held-out mean squared error (not used for selection): {held_error:.4f}")
    print("  held-out examples (true number -> predicted number):")
    for true_value, pred_value in list(zip(y_test, held_pred))[:8]:
        print(f"    {true_value:.1f} -> {pred_value:.4f}")
    probes = winner.predict(np.array([[0.0], [-3.0]]))
    print(f"  prediction at x = 0: {probes[0]:.4f}")
    print(f"  prediction at x = -3: {probes[1]:.4f}")
    return name


def boundary_checks():
    print("Boundary checks")
    try:
        LinearRegression().fit(np.empty((0, 1)), np.empty((0,)))
        print("  empty input: fit completed")
    except ValueError as exc:
        print(f"  empty input raised ValueError: {exc}")

    single = LinearRegression().fit(np.array([[4.0]]), np.array([9.0]))
    at_point = float(single.predict(np.array([[4.0]]))[0])
    at_zero = float(single.predict(np.array([[0.0]]))[0])
    print("  single row fit on x = 4, y = 9")
    print(f"  predict 4 -> {at_point:.4f}")
    print(f"  predict 0 -> {at_zero:.4f}")
    print("  one row cannot identify a slope, so the fitted line stays flat")


def wine_models():
    return [
        (
            "logistic regression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000)),
                ]
            ),
        ),
        (
            "knn (k=5)",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
        ),
        (
            "svm",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", SVC()),
                ]
            ),
        ),
    ]


def regression_models():
    return [
        ("dummy mean", DummyRegressor(strategy="mean")),
        ("linear regression", LinearRegression()),
        (
            "polynomial degree 2",
            Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("model", LinearRegression()),
                ]
            ),
        ),
    ]


def run_walkthrough():
    print("Walkthrough (supplied 12-row table)")
    print("  features: study hours, practice score")
    print("  target: pass (1) or fail (0)")
    compare_classifiers(
        "Two classifiers",
        [
            ("logistic regression", LogisticRegression(max_iter=1000)),
            ("knn (k=3)", KNeighborsClassifier(n_neighbors=3)),
        ],
        SUPPLIED_X,
        SUPPLIED_Y,
    )


def run_independent():
    wine = load_wine()
    print("Independent classification (built-in wine data)")
    print("  source: sklearn.datasets.load_wine")
    print(f"  features: {', '.join(wine.feature_names)}")
    labels = ", ".join(str(name) for name in wine.target_names)
    print(f"  target: cultivar category ({labels})")
    print("  configuration change: three pipelines with scaling, instead of the two walkthrough models")
    compare_classifiers("Scaled classifiers", wine_models(), wine.data, wine.target)
    print()
    print("Independent regression (synthetic line y = 2x + 1)")
    print("  source: 16 rows written in this file")
    print("  feature: x")
    print("  target: y, a numeric value")
    compare_regressors("Regressors on one development split", regression_models(), REG_X, REG_Y)
    print()
    boundary_checks()


def run_all():
    run_walkthrough()
    print()
    run_independent()


def main():
    buffer = io.StringIO()

    class Tee:
        def write(self, text):
            sys.__stdout__.write(text)
            buffer.write(text)

        def flush(self):
            sys.__stdout__.flush()

    previous = sys.stdout
    sys.stdout = Tee()
    try:
        run_all()
    finally:
        sys.stdout = previous
    OUTPUT_PATH.write_text(buffer.getvalue(), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
