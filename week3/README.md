# Supervised Prediction Comparison

A small walkthrough compares two classifiers on a fixed 12-row table. The independent run switches to the built-in wine data, with scaling inside the pipelines, and fits a numeric line with a dummy, a linear model, and a polynomial pipeline.

## Run

From this folder:

```
pip install numpy scikit-learn
python predict.py
python walkthrough/reproduce.py
```

`predict.py` prints both runs and the boundary checks, and writes `output.txt`.

## Dependencies

Python 3, NumPy, and scikit-learn. Nothing is downloaded at run time.

## Data provenance

The walkthrough table is a self-created 12-row sample stored in `predict.py` (study hours, practice score, and a pass/fail label). The classification run uses `sklearn.datasets.load_wine` (178 rows, 13 chemical measurements, 3 cultivar classes). The regression run is a self-created 16-row sample, also in `predict.py`, built as `y = 2x + 1`, with zeros, negative x values, and duplicate x values.

## Features and targets

Walkthrough: features are study hours and practice score. The target is a category, 0 or 1.

Wine: features are alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, color intensity, hue, OD280/OD315, and proline. The target is the cultivar category `class_0`, `class_1`, or `class_2`.

Regression: the only feature is `x`. The target `y` is a number.

A classifier returns a category because the target is a label. A regressor returns a number because the target is a quantity. On this line, `x = 0` predicts `1.0` and `x = -3` predicts `-5.0`.

## Algorithms

The same development split is used inside each comparison. Models are scored on the validation rows. The selected model is refit on the development rows and then applied once to the held-out rows. The held-out score is not used to choose the model.

Walkthrough classifiers, without scaling: logistic regression and k-nearest neighbors (`k = 3`).

Wine pipelines, each starting with `StandardScaler`: logistic regression, k-nearest neighbors (`k = 5`), and a support vector machine.

Regression models on one development split: a dummy regressor that predicts the training mean, linear regression, and a degree-2 polynomial pipeline.

## Results

Walkthrough validation accuracy was 1.0000 for both classifiers, so the script kept logistic regression. Held-out accuracy on 3 rows was 1.0000.

Wine validation accuracy was 0.9706 for logistic regression and 1.0000 for both k-nearest neighbors and the support vector machine. The script kept k-nearest neighbors. Its held-out accuracy was 0.9333 (45 wines).

Regression validation mean squared error was 106.2222 for the dummy model and 0.0000 for both linear regression and the polynomial. The script kept linear regression. Held-out error was 0.0000.

## Observation

The wine validation score for the selected model was perfect, and the held-out score was lower, at 0.9333. The polynomial did not beat the straight line: the rows were generated from `y = 2x + 1`, and a degree-2 polynomial already contains a line, so both errors are zero while the dummy model only repeats the training mean.

An empty feature matrix raises `ValueError` from scikit-learn. A model fit on the single row `(4, 9)` predicts 9 at `x = 4` and also at `x = 0`, because one row does not determine a slope.

## Limits

These scores describe this teaching split only. The wine result is not a claim about a working winery, and the synthetic line is not a claim about any real measurement.
