"""Tune and evaluate a decision tree on the wine data, plus regression metrics."""

import io
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "output.txt"
SEED = 0

# 12-row walkthrough table. Hours and a practice score, pass or fail.
SUPPLIED_X = np.array(
    [
        [1.0, 40.0], [1.5, 45.0], [2.0, 48.0], [2.0, 50.0],
        [2.5, 55.0], [3.0, 58.0], [3.5, 70.0], [4.0, 75.0],
        [4.5, 80.0], [5.0, 85.0], [5.5, 88.0], [6.0, 90.0],
    ],
    dtype=float,
)
SUPPLIED_Y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# Small numeric example for regression metrics. Includes 0 and negatives.
REG_TRUE = np.array([3.0, -0.5, 2.0, 7.0, 0.0, -2.0])
REG_PRED = np.array([2.5, 0.0, 2.0, 8.0, 0.5, -1.0])


def tree_pipeline(max_depth=None, min_samples_leaf=1):
    return Pipeline(
        [
            (
                "tree",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=SEED,
                ),
            )
        ]
    )


def depth_label(depth):
    return "None" if depth is None else str(depth)


def print_confusion(y_true, y_pred, labels):
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    width = max(len(name) for name in labels) + 2
    print("  confusion matrix (rows = true, columns = predicted)")
    print(" " * (width + 2) + "".join(f"{name:>{width}}" for name in labels))
    for name, row in zip(labels, matrix):
        print(f"  {name:<{width}}" + "".join(f"{count:>{width}}" for count in row))
    return matrix


def run_walkthrough():
    print("Walkthrough (supplied 12-row table)")
    print("  features: study hours, practice score")
    print("  target: pass (1) or fail (0)")
    X_train, X_test, y_train, y_test = train_test_split(
        SUPPLIED_X, SUPPLIED_Y, test_size=0.25, random_state=SEED, stratify=SUPPLIED_Y
    )
    model = tree_pipeline(max_depth=2).fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"  train {len(y_train)}, test {len(y_test)}, tree max_depth = 2")
    print(f"  test accuracy: {accuracy_score(y_test, pred):.4f}")
    print_confusion(y_test, pred, ["fail", "pass"])


def run_independent():
    wine = load_wine()
    labels = [str(name) for name in wine.target_names]
    X_dev, X_test, y_dev, y_test = train_test_split(
        wine.data, wine.target, test_size=0.25, random_state=SEED, stratify=wine.target
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("Independent task (built-in wine data)")
    print("  source: sklearn.datasets.load_wine")
    print(f"  rows {len(wine.target)}, features {wine.data.shape[1]}, classes {', '.join(labels)}")
    print("  split: stratified 75% development / 25% held-out test, random_state 0")
    print(f"  development {len(y_dev)}, test {len(y_test)}")
    print("  tuning: 5-fold stratified cross-validation on the development rows only")
    print("  pipeline: DecisionTreeClassifier (random_state 0), no scaling needed for trees")

    print()
    print("Shallow versus unrestricted tree")
    for name, depth in (("shallow (max_depth 1)", 1), ("unrestricted (max_depth None)", None)):
        model = tree_pipeline(max_depth=depth)
        dev_score = float(cross_val_score(model, X_dev, y_dev, cv=folds, scoring="accuracy").mean())
        train_score = float(accuracy_score(y_dev, model.fit(X_dev, y_dev).predict(X_dev)))
        print(f"  {name}: training accuracy {train_score:.4f}, development-fold accuracy {dev_score:.4f}")

    print()
    print("Depth comparison on development folds (macro F1)")
    for depth in (1, 3, 5):
        scores = cross_val_score(tree_pipeline(max_depth=depth), X_dev, y_dev, cv=folds, scoring="f1_macro")
        print(f"  max_depth {depth}: mean {scores.mean():.4f}, std {scores.std():.4f}")

    print()
    print("Depth and leaf-size grid on development folds (macro F1)")
    results = []
    for depth in (1, 3, 5, None):
        for leaf in (1, 5):
            score = float(
                cross_val_score(
                    tree_pipeline(max_depth=depth, min_samples_leaf=leaf),
                    X_dev,
                    y_dev,
                    cv=folds,
                    scoring="f1_macro",
                ).mean()
            )
            results.append((score, depth, leaf))
            print(f"  max_depth {depth_label(depth):>4}, min_samples_leaf {leaf}: {score:.4f}")
    best_score, best_depth, best_leaf = max(results, key=lambda item: item[0])
    print(
        f"  selected: max_depth {depth_label(best_depth)}, min_samples_leaf {best_leaf} "
        f"(development macro F1 {best_score:.4f})"
    )

    print()
    print("Held-out test (used once, after selection)")
    final = tree_pipeline(max_depth=best_depth, min_samples_leaf=best_leaf).fit(X_dev, y_dev)
    pred = final.predict(X_test)
    print(f"  accuracy {accuracy_score(y_test, pred):.4f}")
    print(f"  macro F1 {f1_score(y_test, pred, average='macro'):.4f}")
    matrix = print_confusion(y_test, pred, labels)
    print("  per-class scores")
    report = classification_report(y_test, pred, target_names=labels, digits=4)
    for line in report.splitlines():
        print(f"    {line}" if line.strip() else "")

    off = matrix.copy()
    np.fill_diagonal(off, 0)
    if off.sum() == 0:
        print("  no test mistakes")
    else:
        true_idx, pred_idx = np.unravel_index(int(np.argmax(off)), off.shape)
        print(
            f"  largest error: {int(off[true_idx, pred_idx])} {labels[true_idx]} wine(s) "
            f"predicted as {labels[pred_idx]}"
        )
        wrong = np.where((y_test == true_idx) & (pred == pred_idx))[0]
        names = list(wine.feature_names)
        first = X_test[wrong[0]]
        for feature in ("flavanoids", "color_intensity", "proline"):
            column = names.index(feature)
            true_mean = X_dev[y_dev == true_idx, column].mean()
            pred_mean = X_dev[y_dev == pred_idx, column].mean()
            print(
                f"    {feature}: this wine {first[column]:.2f}, "
                f"{labels[true_idx]} mean {true_mean:.2f}, {labels[pred_idx]} mean {pred_mean:.2f}"
            )


def run_regression_metrics():
    print("Regression metrics on a small numeric example")
    print(f"  true:      {', '.join(f'{v:g}' for v in REG_TRUE)}")
    print(f"  predicted: {', '.join(f'{v:g}' for v in REG_PRED)}")
    mse = mean_squared_error(REG_TRUE, REG_PRED)
    print(f"  MAE  {mean_absolute_error(REG_TRUE, REG_PRED):.4f}")
    print(f"  MSE  {mse:.4f}")
    print(f"  RMSE {np.sqrt(mse):.4f}")
    print(f"  R2   {r2_score(REG_TRUE, REG_PRED):.4f}")

    print("Boundary checks")
    try:
        mean_absolute_error([], [])
        print("  empty input: no error")
    except ValueError as exc:
        print(f"  empty input raised ValueError: {exc}")
    print(f"  perfect prediction with zeros and negatives: MSE {mean_squared_error([0.0, -1.0], [0.0, -1.0]):.4f}")
    print(f"  single item: MAE {mean_absolute_error([4.0], [1.0]):.4f}")
    print(f"  duplicate values: MAE {mean_absolute_error([2.0, 2.0, 2.0], [2.0, 2.0, 3.0]):.4f}")


def run_all():
    run_walkthrough()
    print()
    run_independent()
    print()
    run_regression_metrics()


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
