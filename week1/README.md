# Week 1 — Expense Data Cleaning

Fictional daily expenses are cleaned with pandas, checked with NumPy, and summarised in a labelled bar chart.

## Run

From this folder:

```
pip install pandas numpy matplotlib
python analysis.py
```

The script reads `expenses.csv` and writes:

- `clean.csv` — duplicates removed, rows with a missing category or amount removed
- `category_totals.png` — bar chart of category totals, with the total labelled on each bar

It also prints the category totals and the test results.

## What the script does

1. Load `expenses.csv` (15 rows).
2. Drop exact duplicate rows.
3. Drop rows whose category or amount is missing.
4. Sum the remaining amounts by category.
5. Save the cleaned table and the bar chart.
6. Run the checks below.

## Observations

The raw file has 15 rows: one repeated lunch row, two missing amounts (Snacks, Metro), and one missing category (Misc).

After cleaning, 11 rows remain:

| Category | Total |
| --- | --- |
| Rent | 12000 |
| Utilities | 2400 |
| Entertainment | 1200 |
| Food | 1050 |
| Transport | 200 |

Rent is the largest category. Food has the most rows, but a smaller total than Rent, Utilities, and Entertainment.

## Testing evidence

`python analysis.py` prints these lines when the checks pass:

```
PASS normal: no missing category or amount, no duplicates, totals match the rows
PASS boundary: raw file had duplicates and missing values, and those rows were removed
PASS boundary: a single remaining row still produces a category total
PASS boundary: an amount of zero is kept
```

Normal case: the cleaned table has no blank category, no non-numeric amount, and no repeated rows, and the category totals add up to the cleaned amounts.

Boundary cases: the raw file actually contains the bad rows the cleaner is meant to drop; a one-row table still gets a total; a zero amount is treated as a real value and kept.

## Limitations

- The dataset is fictional and too small to generalise.
- Missing category or amount is dropped, not filled in.
- Only exact duplicate rows are removed. Near-duplicates stay.
- Dates are kept but not analysed.
