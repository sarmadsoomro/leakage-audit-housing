# Raw data (not included)

No data file is included in this repository. Download the three public
datasets from the pages below and save them in this directory under these
exact names:

| File | Rows | Source |
|------|------|--------|
| `Melbourne_housing_FULL.csv` | 34,857 | https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market (Pino; listings from Domain.com.au) |
| `AmesHousing.csv` | 2,930 (82 columns, including `Order` and `PID`) | https://www.kaggle.com/datasets/prevek18/ames-housing-dataset (original data: De Cock, 2011, https://jse.amstat.org/v19n3/decock.pdf; Ames City Assessor's Office) |
| `kc_house_data.csv` | 21,613 | https://www.kaggle.com/datasets/harlfoxem/housesalesprediction |

Kaggle needs a free account to download.

Check the files from the repository root:

```bash
shasum -a 256 -c data/SHA256SUMS      # or: make check-data
```

The loaders in `code/data.py` run the same check before reading a file and
stop with an error naming the download page if a file is missing or its
checksum differs. A different version of a file will not reproduce the stored
results.

This repository makes no statement about the licences of these datasets.
Check each source's terms of use before redistributing them.
