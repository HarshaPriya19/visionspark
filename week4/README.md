# Evaluation and Decision Tree

A decision tree is tuned on the built-in wine data with stratified cross-validation, then scored once on a held-out test set. A short regression example shows MAE, MSE, RMSE, and R².

## Run

From this folder:

```
pip install numpy scikit-learn
python tree_eval.py
python walkthrough/reproduce.py
```

`tree_eval.py` prints the walkthrough, the wine tuning and test results, and the regression metrics, and writes `output.txt`. `walkthrough/reproduce.py` repeats only the supplied 12-row example.

## Dependencies

Python 3, NumPy, and scikit-learn. Nothing is downloaded at run time.

## Data provenance

The walkthrough table is a self-created 12-row sample in `tree_eval.py` (study hours, practice score, pass/fail). The main task uses `sklearn.datasets.load_wine` (178 wines, 13 chemical measurements, 3 cultivar classes). The regression example is six self-created true/predicted pairs in `tree_eval.py`.

## Split strategy and pipeline

The wine data is split once, stratified by class: 133 development rows (75%) and 45 test rows (25%), `random_state = 0`. All tuning uses 5-fold stratified cross-validation on the development rows. The pipeline is a single `DecisionTreeClassifier` with `random_state = 0`. Trees split on thresholds, so scaling is not needed.

## Candidate results

Shallow versus unrestricted:

| Tree | Training accuracy | Development-fold accuracy |
| --- | --- | --- |
| max_depth 1 | 0.6842 | 0.6547 |
| unrestricted | 1.0000 | 0.9402 |

The depth-1 tree underfits: it is weak on both. The unrestricted tree memorises the development rows (1.0000) but scores lower on unseen folds.

Depth comparison (development-fold macro F1): depth 1 = 0.5180, depth 3 = 0.9137, depth 5 = 0.9408.

Depth × leaf-size grid (development-fold macro F1):

| max_depth | min_samples_leaf 1 | min_samples_leaf 5 |
| --- | --- | --- |
| 1 | 0.5180 | 0.5180 |
| 3 | 0.9137 | 0.8962 |
| 5 | 0.9408 | 0.8962 |
| None | 0.9408 | 0.8962 |

## Selected tree

`max_depth = 5`, `min_samples_leaf = 1` (development macro F1 0.9408). It ties with the unrestricted tree, and the script keeps the first, smaller setting.

## Test results

Accuracy 0.8889, macro F1 0.8929 on 45 wines.

| True \ Predicted | class_0 | class_1 | class_2 |
| --- | --- | --- | --- |
| class_0 | 12 | 3 | 0 |
| class_1 | 1 | 17 | 0 |
| class_2 | 1 | 0 | 11 |

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| class_0 | 0.8571 | 0.8000 | 0.8276 |
| class_1 | 0.8500 | 0.9444 | 0.8947 |
| class_2 | 1.0000 | 0.9167 | 0.9565 |

## Mistake

The largest error is 3 `class_0` wines predicted as `class_1`. For the first of them, flavanoids are 2.61 (class_0 mean 3.02, class_1 mean 2.08), color intensity is 3.52 (class_0 mean 5.57, class_1 mean 3.09), and proline is 845 (class_0 mean 1146.52, class_1 mean 518.04). Its color intensity is close to a typical `class_1` wine, so threshold splits on that feature send it to the wrong side.

Development macro F1 was 0.9408 and test macro F1 was 0.8929. Some drop is expected when a model is scored on rows it never saw.

## Why the test set is not for tuning

The test rows were used once, after the tree was chosen. If depth or leaf size were picked by test score, the test result would be optimistic, because the setting would be fit to those 45 wines. Cross-validation on the development rows does the choosing, and the test set only reports the result.

## Regression metrics

True values `3, -0.5, 2, 7, 0, -2` against predictions `2.5, 0, 2, 8, 0.5, -1`: MAE 0.5833, MSE 0.4583, RMSE 0.6770, R² 0.9463.

Boundary checks: empty input raises `ValueError`; a perfect prediction with 0 and −1 gives MSE 0; a single item `4` vs `1` gives MAE 3; duplicate values `2, 2, 2` vs `2, 2, 3` give MAE 0.3333.

## Limits

These scores apply to this split of the teaching dataset only and are not a claim about real wine classification.
