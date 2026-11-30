#!/usr/bin/env python3
"""Row-filtering stages and final feature lists of the three datasets.

Re-implements the row-level stages of the loaders in ``data.py`` stage by stage
(same files, same constants) and asserts that the final row counts equal the
loaders' output.

Reads: data/*.csv.
Writes: code/outputs/filtering_melbourne.csv, filtering_ames.csv,
filtering_king_county.csv, feature_lists.csv.

Usage (from the repository root):  python -m code.filtering_and_feature_tables
"""

import pandas as pd

from .config import OUTPUT_DIR
from .data import load_ames, load_kc, load_melb, read_raw


def melbourne_stages():
    """Melbourne filtering stages S0-S3 (raw, missing price, below 1st, above 99th percentile).

    Returns
    -------
    tuple
        (list of (stage, rule, rows removed, rows remaining), final row count).
    """
    df = read_raw("Melbourne_housing_FULL.csv")
    rows = [("S0", "Raw file (Melbourne_housing_FULL.csv)", None, len(df))]
    df = df.dropna(subset=["Price"])
    rows.append(("S1", "Drop rows with missing Price", rows[0][3] - len(df), len(df)))
    lo, hi = df["Price"].quantile(0.01), df["Price"].quantile(0.99)
    n0 = len(df)
    df = df[df["Price"] >= lo]
    rows.append(("S2", f"Drop Price below 1st percentile (< {lo:,.0f})", n0 - len(df), len(df)))
    n1 = len(df)
    df = df[df["Price"] <= hi]
    rows.append(("S3", f"Drop Price above 99th percentile (> {hi:,.0f})", n1 - len(df), len(df)))
    return rows, len(df)


def trim_stages(fname, tcol, label, loader, complete_case=False):
    """Filtering stages for Ames or King County.

    Stages: raw file, missing target, 1st-99th percentile trim, and optionally
    a complete-case stage whose count is the trimmed n minus the loader's n.

    Parameters
    ----------
    fname : str
        Raw file name in ``data/``.
    tcol : str
        Raw price column.
    label : str
        Dataset name for error messages.
    loader : callable
        Matching ``data.load_*`` function.
    complete_case : bool, optional
        Add the complete-case stage (Ames).

    Returns
    -------
    list of tuple
        (stage, rule, rows removed, rows remaining).
    """
    df = read_raw(fname)
    rows = [("S0", f"Raw file ({fname})", None, len(df))]
    df = df.dropna(subset=[tcol])
    rows.append(("S1", "Drop rows with missing target", rows[0][3] - len(df), len(df)))
    lo, hi = df[tcol].quantile(0.01), df[tcol].quantile(0.99)
    n0 = len(df)
    df = df[(df[tcol] >= lo) & (df[tcol] <= hi)]
    rows.append(("S2", f"Drop price outside 1st-99th percentile ([{lo:,.0f}, {hi:,.0f}] retained)",
                 n0 - len(df), len(df)))
    n_loader = len(loader()[0])
    if complete_case:
        rows.append(("S3", "Drop rows with any missing value among the 13 model features",
                     len(df) - n_loader, n_loader))
    else:
        assert len(df) == n_loader, (label, len(df), n_loader)
    assert rows[-1][3] == n_loader
    return rows


def feature_rows():
    """Final model features per dataset.

    Returns
    -------
    pandas.DataFrame
        Dataset, Feature, Target_encoded, Dtype, Missing_n, N.
    """
    out = []
    for name, loader in [("Melbourne", load_melb), ("Ames", load_ames),
                         ("King County", load_kc)]:
        df, _, enc, meta = loader()
        feats = [c for c in df.columns if c not in ("Price", "Date")]
        for c in feats:
            out.append({"Dataset": name, "Feature": c,
                        "Target_encoded": c in enc,
                        "Dtype": str(df[c].dtype),
                        "Missing_n": int(df[c].isna().sum()),
                        "N": len(df)})
    return pd.DataFrame(out)


def main():
    """Build and write the three filtering tables and the feature list."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    rows, n_final = melbourne_stages()
    df_loader, _, _, meta = load_melb()
    assert n_final == len(df_loader) == meta["n"], (n_final, len(df_loader))
    st = pd.DataFrame(rows, columns=["Stage", "Rule", "Rows_removed", "Rows_remaining"])
    st.to_csv(OUTPUT_DIR / "filtering_melbourne.csv", index=False)
    for fname, tcol, label, loader, cc, out in [
            ("AmesHousing.csv", "SalePrice", "Ames", load_ames, True, "filtering_ames.csv"),
            ("kc_house_data.csv", "price", "King County", load_kc, False, "filtering_king_county.csv")]:
        r = trim_stages(fname, tcol, label, loader, cc)
        pd.DataFrame(r, columns=["Stage", "Rule", "Rows_removed", "Rows_remaining"]).to_csv(
            OUTPUT_DIR / out, index=False)
        print(label, r)
    ft = feature_rows()
    ft.to_csv(OUTPUT_DIR / "feature_lists.csv", index=False)
    print(st.to_string(index=False))
    print(ft.groupby("Dataset").size())


if __name__ == "__main__":
    main()
