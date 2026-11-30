"""Linear price trend ($/year) in the training (first 60%) and test (last 20%)
periods of each market's chronological split, on the rows and order the
temporal experiment uses (``load_*_sorted``).

Reads: data/*.csv.  Writes: code/outputs/price_slopes.csv.

Usage (from the repository root):  python -m code.price_slopes
"""
import numpy as np
import pandas as pd

from .config import OUTPUT_DIR
from .data import load_melb_sorted, load_ames_sorted, load_kc_sorted


def slope(part):
    """Least-squares slope of price (dollars) on years since the period start.

    Parameters
    ----------
    part : pandas.DataFrame
        Rows with ``Date`` and log ``Price``.

    Returns
    -------
    float
        Slope in dollars per year.
    """
    years = (part["Date"] - part["Date"].min()).dt.days / 365.25
    return float(np.polyfit(years, np.exp(part["Price"]), 1)[0])


def main():
    """Compute the slopes for the three markets and write the CSV."""
    rows = []
    for name, loader in (("Melbourne", load_melb_sorted), ("Ames", load_ames_sorted),
                         ("King County", load_kc_sorted)):
        d = loader(keep_date=True)
        n = len(d)
        tr, te = d.iloc[:int(n * .6)], d.iloc[int(n * .8):]
        rows.append({"dataset": name,
                     "train_start": tr.Date.min().date(), "train_end": tr.Date.max().date(),
                     "train_slope": round(slope(tr)),
                     "test_start": te.Date.min().date(), "test_end": te.Date.max().date(),
                     "test_slope": round(slope(te))})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "price_slopes.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
