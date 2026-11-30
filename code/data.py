"""Dataset loaders and feature engineering for the three housing datasets.

Reads the raw CSV files from ``data/`` (not shipped; see ``data/README.md``):
``Melbourne_housing_FULL.csv``, ``AmesHousing.csv`` and ``kc_house_data.csv``.
Each file is checked against ``data/SHA256SUMS`` before it is parsed. Writes
nothing. Every loader log-transforms the price, so ``Price`` in the returned
frames is log price.
"""

import functools
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import BASE_DIR, DATA_DIR
from .utils import haversine, find_col
from .models import ann_standard, ann_small

PROJECT_DIR = BASE_DIR

# Public download pages for the raw files (no file is redistributed).
SOURCES = {
    "Melbourne_housing_FULL.csv":
        "https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market",
    "AmesHousing.csv":
        "https://www.kaggle.com/datasets/prevek18/ames-housing-dataset",
    "kc_house_data.csv":
        "https://www.kaggle.com/datasets/harlfoxem/housesalesprediction",
}
CHECKSUM_FILE = DATA_DIR / "SHA256SUMS"


def _expected_sha256(filename):
    """Expected SHA-256 of ``filename`` as listed in ``data/SHA256SUMS``."""
    for line in CHECKSUM_FILE.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            if Path(name.strip()).name == filename:
                return digest.lower()
    raise KeyError(f"{filename} is not listed in {CHECKSUM_FILE}")


@functools.lru_cache(maxsize=None)
def verify_raw(filename):
    """Check that a raw data file is present and has the published checksum.

    Parameters
    ----------
    filename : str
        File name inside ``data/``, e.g. ``"AmesHousing.csv"``.

    Returns
    -------
    pathlib.Path
        Absolute path of the verified file.

    Raises
    ------
    FileNotFoundError
        If the file is missing; the message gives the download page and the
        expected location.
    ValueError
        If the file's SHA-256 differs from ``data/SHA256SUMS``.
    """
    path = DATA_DIR / filename
    url = SOURCES.get(filename, "see data/README.md")
    if not path.exists():
        raise FileNotFoundError(
            f"{filename} not found. Download it from {url} and save it as "
            f"{path} (see data/README.md).")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = _expected_sha256(filename)
    if digest != expected:
        raise ValueError(
            f"{path} has SHA-256 {digest}, expected {expected}. The results "
            f"were computed from the file at {url}; a different version of "
            "the data will not reproduce them.")
    return path


def read_raw(filename):
    """Read a raw data file with ``pandas.read_csv`` after ``verify_raw``.

    Parameters
    ----------
    filename : str
        File name inside ``data/``.

    Returns
    -------
    pandas.DataFrame
        The file as parsed by ``pandas.read_csv`` with default arguments.

    Raises
    ------
    FileNotFoundError, ValueError
        As ``verify_raw``.
    """
    return pd.read_csv(verify_raw(filename))


def load_melb(trim=True):
    """Load the Melbourne housing data (Pino, Domain.com.au listings).

    Drops rows without a price, adds property age at sale, distance to the
    CBD and three ratio features, label-encodes string columns except the
    location columns, and drops identifiers and coordinates.

    Parameters
    ----------
    trim : bool, optional
        If True (default), drop rows whose raw price lies outside the 1st-99th
        percentile of the full dataset. ``robustness.py`` passes False and
        trims inside each training fold instead.

    Returns
    -------
    df : pandas.DataFrame
        Cleaned frame; ``Price`` is log price.
    date_col : str
        Name of the sale-date column (``"Date"``).
    enc_cols : list of str
        Columns that the pipelines target-encode (``Suburb``, ``CouncilArea``).
    meta : dict
        ``name``, ``country``, ``n``, ``n_cat`` (number of categories in the
        location column), ``spc`` (mean samples per category), ``groups``
        (property key per row, for grouped CV), and the ANN settings
        ``build_fn``, ``vl_limit`` (convergence threshold on best validation
        loss), ``epochs`` and ``patience``.

    Raises
    ------
    FileNotFoundError, ValueError
        If the raw file is missing or fails its checksum (``verify_raw``).
    """
    print("\n--- Loading Melbourne ---")
    df = read_raw("Melbourne_housing_FULL.csv")
    df.dropna(subset=["Price"], inplace=True)
    df["Date"]      = pd.to_datetime(
        df["Date"], dayfirst=True)
    df["Sale_Year"] = df["Date"].dt.year
    # Property age at the time of sale
    df["Property_Age"] = df["Sale_Year"] - df["YearBuilt"]
    if trim:  # full-data target trim; robustness.py re-does it per training fold
        lo = df["Price"].quantile(0.01)
        hi = df["Price"].quantile(0.99)
        df = df[(df["Price"]>=lo)
                &(df["Price"]<=hi)].copy()
    df["Price"] = np.log(df["Price"])
    # Great-circle distance to the Melbourne CBD
    df["CBD_km"] = df.apply(lambda r: haversine(
        r["Lattitude"],r["Longtitude"],
        -37.8136,144.9631), axis=1)
    df["Bath_per_Room"] = df["Bathroom"]/(df["Rooms"]+1)
    df["Area_per_Room"] = (df["BuildingArea"]
                           /(df["Rooms"]+1))
    df["Land_to_Build"] = (df["Landsize"]
                           /(df["BuildingArea"]+1))
    groups = (df["Address"].astype(str) + "|" + df["Suburb"].astype(str)).values
    for c in ["Address","SellerG","Lattitude",
               "Longtitude","Sale_Year"]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    skip = ["Suburb","CouncilArea","Price","Date"]
    for c in df.select_dtypes("object").columns:
        if c not in skip:
            le = LabelEncoder()
            df[c] = le.fit_transform(df[c].astype(str))
    n  = df["Suburb"].nunique()
    sp = round(len(df)/n, 1)
    print("  Rows:{} Suburbs:{} SPC:{}".format(
        len(df), n, sp))
    return df, "Date", ["Suburb","CouncilArea"], {
        "name":     "Melbourne",
        "groups":   groups,  # property key for GroupKFold (robustness.py)
        "country":  "Australia",
        "n":        len(df),
        "n_cat":    n,
        "spc":      sp,
        "build_fn": ann_standard,
        "vl_limit": 0.20,
        "epochs":   400,
        "patience": 25,
    }


def load_ames(trim=True):
    """Load the Ames housing data (De Cock 2011).

    Keeps 12 numeric predictors plus the label-encoded neighbourhood, sorts by
    sale date and drops rows with any missing predictor (complete cases).

    Parameters
    ----------
    trim : bool, optional
        If True (default), drop rows whose raw price lies outside the 1st-99th
        percentile of the full dataset. ``robustness.py`` passes False and
        trims inside each training fold instead.

    Returns
    -------
    df : pandas.DataFrame
        Cleaned frame; ``Price`` is log price.
    date_col : str
        Name of the sale-date column (``"Date"``).
    enc_cols : list of str
        Columns that the pipelines target-encode (``Neighborhood_enc``).
    meta : dict
        ``name``, ``country``, ``n``, ``n_cat`` (number of categories in the
        location column), ``spc`` (mean samples per category), ``groups``
        (property key per row, for grouped CV), and the ANN settings
        ``build_fn``, ``vl_limit`` (convergence threshold on best validation
        loss), ``epochs`` and ``patience``.

    Raises
    ------
    FileNotFoundError, ValueError
        If the raw file is missing or fails its checksum (``verify_raw``).
    """
    print("\n--- Loading Ames ---")
    df = read_raw("AmesHousing.csv")
    df.dropna(subset=["SalePrice"], inplace=True)
    df.rename(columns={"SalePrice":"Price"},
              inplace=True)
    if trim:  # full-data target trim; robustness.py re-does it per training fold
        lo = df["Price"].quantile(0.01)
        hi = df["Price"].quantile(0.99)
        df = df[(df["Price"]>=lo)
                &(df["Price"]<=hi)].copy()
    df["Price"] = np.log(df["Price"])
    ys = find_col(df, ["Yr Sold","YrSold"])
    yb = find_col(df, ["Year Built","YearBuilt"])
    ms = find_col(df, ["Mo Sold","MoSold"])
    lv = find_col(df, ["Gr Liv Area","GrLivArea"])
    rm = find_col(df, ["TotRms AbvGrd","TotRmsAbvGrd"])
    bt = find_col(df, ["Full Bath","FullBath"])
    gc = find_col(df, ["Garage Cars","GarageCars"])
    la = find_col(df, ["Lot Area","LotArea"])
    oq = find_col(df, ["Overall Qual","OverallQual"])
    oc = find_col(df, ["Overall Cond","OverallCond"])
    bs = find_col(df, ["Total Bsmt SF","TotalBsmtSF"])
    nb = find_col(df, ["Neighborhood"])
    # Property age at the time of sale
    df["Sale_Year"]    = df[ys]
    df["Property_Age"] = df[ys] - df[yb]
    df["Date"] = pd.to_datetime(
        df[ys].astype(str) + "-" +
        df[ms].astype(str).str.zfill(2) + "-01")
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["Area_per_Room"] = df[lv]/(df[rm]+1)
    df["Lot_to_Living"] = df[la]/(df[lv]+1)
    df["Bath_per_Room"] = df[bt]/(df[rm]+1)
    keep = [lv,rm,bt,gc,la,oq,oc,bs,
            "Property_Age","Area_per_Room",
            "Lot_to_Living","Bath_per_Room",
            nb,"Price","Date","PID"]
    keep = [c for c in keep
            if c and c in df.columns]
    df   = df[keep].copy()
    le2  = LabelEncoder()
    df[nb+"_enc"] = le2.fit_transform(
        df[nb].astype(str))
    df.drop(columns=[nb], inplace=True)
    fc = [c for c in df.columns
          if c not in ["Price","Date"]]
    df = df[~df[fc].isnull().any(axis=1)].copy()
    groups = df.pop("PID").values
    n  = le2.classes_.shape[0]
    sp = round(len(df)/n, 1)
    print("  Rows:{} Nbrs:{} SPC:{}".format(
        len(df), n, sp))
    # Neighborhood is label-encoded above only to get a numeric category id;
    # listing it here makes lf_transforms / the leaky arm target-encode it, so
    # Ames tests the same mechanism as Melbourne (Suburb) and King County
    # (zipcode).
    return df, "Date", [nb + "_enc"], {
        "name":     "Ames",
        "groups":   groups,  # property key for GroupKFold (robustness.py)
        "country":  "USA (Iowa)",
        "n":        len(df),
        "n_cat":    n,
        "spc":      sp,
        "build_fn": ann_small,
        "vl_limit": 0.05,
        "epochs":   500,
        "patience": 30,
    }


def load_kc(trim=True):
    """Load the King County (Washington) house-sales data.

    Adds property age at sale, years since renovation, distance to the Seattle
    CBD and three ratio features; drops identifiers and coordinates.

    Parameters
    ----------
    trim : bool, optional
        If True (default), drop rows whose raw price lies outside the 1st-99th
        percentile of the full dataset. ``robustness.py`` passes False and
        trims inside each training fold instead.

    Returns
    -------
    df : pandas.DataFrame
        Cleaned frame; ``Price`` is log price.
    date_col : str
        Name of the sale-date column (``"Date"``).
    enc_cols : list of str
        Columns that the pipelines target-encode (``zipcode``).
    meta : dict
        ``name``, ``country``, ``n``, ``n_cat`` (number of categories in the
        location column), ``spc`` (mean samples per category), ``groups``
        (property key per row, for grouped CV), and the ANN settings
        ``build_fn``, ``vl_limit`` (convergence threshold on best validation
        loss), ``epochs`` and ``patience``.

    Raises
    ------
    FileNotFoundError, ValueError
        If the raw file is missing or fails its checksum (``verify_raw``).
    """
    print("\n--- Loading King County ---")
    df = read_raw("kc_house_data.csv")
    df.dropna(subset=["price"], inplace=True)
    df.rename(columns={"price":"Price"}, inplace=True)
    if trim:  # full-data target trim; robustness.py re-does it per training fold
        lo = df["Price"].quantile(0.01)
        hi = df["Price"].quantile(0.99)
        df = df[(df["Price"]>=lo)
                &(df["Price"]<=hi)].copy()
    df["Price"] = np.log(df["Price"])
    df["Date"]       = pd.to_datetime(df["date"])
    df["Sale_Year"]  = df["Date"].dt.year
    # Property age at the time of sale
    df["Property_Age"] = df["Sale_Year"] - df["yr_built"]
    # Great-circle distance to the Seattle CBD
    df["CBD_km"] = df.apply(lambda r: haversine(
        r["lat"],r["long"],
        47.6062,-122.3321), axis=1)
    df["Bath_per_Room"] = (df["bathrooms"]
                           /(df["bedrooms"]+1))
    df["Area_per_Room"] = (df["sqft_living"]
                           /(df["bedrooms"]+1))
    df["Lot_to_Living"] = (df["sqft_lot"]
                           /(df["sqft_living"]+1))
    df["Renov_Age"] = df.apply(
        lambda r: r["Sale_Year"]-r["yr_renovated"]
        if r["yr_renovated"]>0
        else r["Property_Age"], axis=1)
    df["zipcode"] = df["zipcode"].astype(str)
    n = df["zipcode"].nunique()
    groups = df["id"].values
    for c in ["id","lat","long","date",
               "yr_renovated","yr_built","Sale_Year"]:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)
    sp = round(len(df)/n, 1)
    print("  Rows:{} Zips:{} SPC:{}".format(
        len(df), n, sp))
    return df, "Date", ["zipcode"], {
        "name":     "King County",
        "groups":   groups,  # property key for GroupKFold (robustness.py)
        "country":  "USA (WA)",
        "n":        len(df),
        "n_cat":    n,
        "spc":      sp,
        "build_fn": ann_standard,
        "vl_limit": 0.20,
        "epochs":   400,
        "patience": 25,
    }


def load_melb_sorted(keep_date=False):
    """Load the Melbourne data sorted by sale date, for the chronological-split experiments.

    Same rows and features as ``load_melb`` (full-data 1st-99th percentile price
    trim), sorted by date with a fresh index.

    Parameters
    ----------
    keep_date : bool, optional
        Keep the ``Date`` column (default False drops it).

    Returns
    -------
    pandas.DataFrame
        Date-sorted frame; ``Price`` is log price.

    Raises
    ------
    FileNotFoundError, ValueError
        If the raw file is missing or fails its checksum (``verify_raw``).
    """
    df = read_raw("Melbourne_housing_FULL.csv")
    df.dropna(subset=["Price"], inplace=True)
    df["Date"]      = pd.to_datetime(
        df["Date"], dayfirst=True)
    df["Sale_Year"] = df["Date"].dt.year
    df["Property_Age"] = (df["Sale_Year"]
                          - df["YearBuilt"])
    lo = df["Price"].quantile(0.01)
    hi = df["Price"].quantile(0.99)
    df = df[(df["Price"]>=lo)&
            (df["Price"]<=hi)].copy()
    df["Price"] = np.log(df["Price"])
    df["CBD_km"] = df.apply(
        lambda r: haversine(
            r["Lattitude"],r["Longtitude"],
            -37.8136,144.9631), axis=1)
    df["Bath_per_Room"] = (df["Bathroom"]
                           /(df["Rooms"]+1))
    df["Area_per_Room"] = (df["BuildingArea"]
                           /(df["Rooms"]+1))
    df["Land_to_Build"] = (df["Landsize"]
                           /(df["BuildingArea"]+1))
    for c in ["Address","SellerG","Lattitude",
               "Longtitude","Sale_Year"]:
        if c in df.columns:
            df.drop(columns=[c],inplace=True)
    skip = ["Suburb","CouncilArea","Price","Date"]
    for c in df.select_dtypes("object").columns:
        if c not in skip:
            le = LabelEncoder()
            df[c] = le.fit_transform(
                df[c].astype(str))
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if not keep_date:
        df.drop(columns=["Date"], inplace=True)
    print("  Melbourne loaded (sorted):",
          len(df), "rows")
    return df


def load_ames_sorted(keep_date=False):
    """Load the Ames data sorted by sale date, for the chronological-split experiments.

    Same rows and features as ``load_ames`` (full-data 1st-99th percentile price
    trim), sorted by date with a fresh index.

    Parameters
    ----------
    keep_date : bool, optional
        Keep the ``Date`` column (default False drops it).

    Returns
    -------
    pandas.DataFrame
        Date-sorted frame; ``Price`` is log price.

    Raises
    ------
    FileNotFoundError, ValueError
        If the raw file is missing or fails its checksum (``verify_raw``).
    """
    df = read_raw("AmesHousing.csv")
    df.dropna(subset=["SalePrice"],inplace=True)
    df.rename(columns={"SalePrice":"Price"},
              inplace=True)
    lo = df["Price"].quantile(0.01)
    hi = df["Price"].quantile(0.99)
    df = df[(df["Price"]>=lo)&
            (df["Price"]<=hi)].copy()
    df["Price"] = np.log(df["Price"])
    ys = find_col(df,["Yr Sold","YrSold"])
    yb = find_col(df,["Year Built","YearBuilt"])
    ms = find_col(df,["Mo Sold","MoSold"])
    lv = find_col(df,["Gr Liv Area","GrLivArea"])
    rm = find_col(df,["TotRms AbvGrd",
                       "TotRmsAbvGrd"])
    bt = find_col(df,["Full Bath","FullBath"])
    gc = find_col(df,["Garage Cars","GarageCars"])
    la = find_col(df,["Lot Area","LotArea"])
    oq = find_col(df,["Overall Qual","OverallQual"])
    oc = find_col(df,["Overall Cond","OverallCond"])
    bs = find_col(df,["Total Bsmt SF","TotalBsmtSF"])
    nb = find_col(df,["Neighborhood"])
    df["Sale_Year"]    = df[ys]
    df["Property_Age"] = df[ys]-df[yb]
    df["Date"] = pd.to_datetime(
        df[ys].astype(str)+"-"+
        df[ms].astype(str).str.zfill(2)+"-01")
    df["Area_per_Room"] = df[lv]/(df[rm]+1)
    df["Lot_to_Living"] = df[la]/(df[lv]+1)
    df["Bath_per_Room"] = df[bt]/(df[rm]+1)
    keep = [lv,rm,bt,gc,la,oq,oc,bs,
            "Property_Age","Area_per_Room",
            "Lot_to_Living","Bath_per_Room",
            nb,"Price","Date"]
    keep = [c for c in keep
            if c and c in df.columns]
    df   = df[keep].copy()
    le2  = LabelEncoder()
    df[nb+"_enc"] = le2.fit_transform(
        df[nb].astype(str))
    df.drop(columns=[nb],inplace=True)
    fc = [c for c in df.columns
          if c not in ["Price","Date"]]
    df = df[~df[fc].isnull().any(axis=1)].copy()
    df.sort_values("Date",inplace=True)
    df.reset_index(drop=True,inplace=True)
    if not keep_date:
        df.drop(columns=["Date"], inplace=True)
    print("  Ames loaded (sorted):", len(df), "rows")
    return df


def load_kc_sorted(keep_date=False):
    """Load the King County data sorted by sale date, for the chronological-split experiments.

    Same rows and features as ``load_kc`` (full-data 1st-99th percentile price
    trim), sorted by date with a fresh index.

    Parameters
    ----------
    keep_date : bool, optional
        Keep the ``Date`` column (default False drops it).

    Returns
    -------
    pandas.DataFrame
        Date-sorted frame; ``Price`` is log price.

    Raises
    ------
    FileNotFoundError, ValueError
        If the raw file is missing or fails its checksum (``verify_raw``).
    """
    df = read_raw("kc_house_data.csv")
    df.dropna(subset=["price"],inplace=True)
    df.rename(columns={"price":"Price"},
              inplace=True)
    lo = df["Price"].quantile(0.01)
    hi = df["Price"].quantile(0.99)
    df = df[(df["Price"]>=lo)&
            (df["Price"]<=hi)].copy()
    df["Price"] = np.log(df["Price"])
    df["Date"]       = pd.to_datetime(df["date"])
    df["Sale_Year"]  = df["Date"].dt.year
    df["Property_Age"] = (df["Sale_Year"]
                          - df["yr_built"])
    df["CBD_km"] = df.apply(
        lambda r: haversine(
            r["lat"],r["long"],
            47.6062,-122.3321), axis=1)
    df["Bath_per_Room"] = (df["bathrooms"]
                           /(df["bedrooms"]+1))
    df["Area_per_Room"] = (df["sqft_living"]
                           /(df["bedrooms"]+1))
    df["Lot_to_Living"] = (df["sqft_lot"]
                           /(df["sqft_living"]+1))
    df["Renov_Age"] = df.apply(
        lambda r: r["Sale_Year"]-r["yr_renovated"]
        if r["yr_renovated"]>0
        else r["Property_Age"], axis=1)
    df["zipcode"] = df["zipcode"].astype(str)
    for c in ["id","lat","long","date",
               "yr_renovated","yr_built",
               "Sale_Year"]:
        if c in df.columns:
            df.drop(columns=[c],inplace=True)
    df.sort_values("Date",inplace=True)
    df.reset_index(drop=True,inplace=True)
    if not keep_date:
        df.drop(columns=["Date"], inplace=True)
    print("  King County loaded (sorted):",
          len(df), "rows")
    return df
