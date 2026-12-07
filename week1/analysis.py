"""Clean a small expense file and plot category totals."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "expenses.csv"
CLEAN_PATH = ROOT / "clean.csv"
CHART_PATH = ROOT / "category_totals.png"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["category"] = cleaned["category"].astype("string").str.strip()
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=["category", "amount"])
    cleaned = cleaned[cleaned["category"] != ""]
    return cleaned.reset_index(drop=True)


def category_totals(df: pd.DataFrame) -> pd.Series:
    return df.groupby("category", as_index=True)["amount"].sum().sort_values(ascending=False)


def save_chart(totals: pd.Series, path: Path) -> None:
    values = totals.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(totals.index.astype(str), values, color="#4C78A8")
    ax.set_title("Category-wise Expense Totals")
    ax.set_xlabel("Category")
    ax.set_ylabel("Total amount")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.0f}",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_checks(raw: pd.DataFrame, cleaned: pd.DataFrame, totals: pd.Series) -> None:
    print("Testing evidence")

    amounts = cleaned["amount"].to_numpy(dtype=float)
    assert len(cleaned) >= 1
    assert cleaned["category"].isna().sum() == 0
    assert np.isfinite(amounts).all()
    assert int(cleaned.duplicated().sum()) == 0
    assert np.isclose(totals.to_numpy(dtype=float).sum(), amounts.sum())
    print("PASS normal: no missing category or amount, no duplicates, totals match the rows")

    assert len(raw) > len(cleaned)
    assert int(raw.duplicated().sum()) > 0
    assert pd.to_numeric(raw["amount"], errors="coerce").isna().any()
    assert raw["category"].isna().any()
    print("PASS boundary: raw file had duplicates and missing values, and those rows were removed")

    one = cleaned.iloc[[0]]
    assert np.isclose(category_totals(one).to_numpy(dtype=float).sum(), one["amount"].sum())
    print("PASS boundary: a single remaining row still produces a category total")

    zero_row = cleaned.iloc[[0]].copy()
    zero_row["amount"] = 0
    with_zero = clean(pd.concat([cleaned, zero_row], ignore_index=True))
    assert np.any(with_zero["amount"].to_numpy(dtype=float) == 0)
    print("PASS boundary: an amount of zero is kept")


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    cleaned = clean(raw)
    totals = category_totals(cleaned)
    cleaned.to_csv(CLEAN_PATH, index=False)
    save_chart(totals, CHART_PATH)

    print("Category-wise expense totals")
    print(totals.to_string())
    print(f"Wrote {CLEAN_PATH.name} and {CHART_PATH.name}")
    run_checks(raw, cleaned, totals)


if __name__ == "__main__":
    main()
