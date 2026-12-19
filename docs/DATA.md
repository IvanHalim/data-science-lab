# Data provenance and acquisition

For the v0.3 case, read the [Online Retail II data card](RETAIL_DATA.md) and [study protocol](RETAIL_PROTOCOL.md). The explicit `acquire-retail` command downloads the public UCI archive. Raw inputs stay local. Country-days without qualifying lines carry zero observed GBP, with opening status unknown.

## Store datasets

**Real Rossmann performance is unmeasured.** The bundled store files are synthetic. These workflows read local CSVs and never sign in, download competition data or submit forecasts automatically.

## Run on the official CSVs

1. Sign in to [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) with your own Kaggle account. Read and accept the applicable competition terms if prompted.
2. From the [data page](https://www.kaggle.com/competitions/rossmann-store-sales/data), download the competition archive. Extract `train.csv`, `store.csv` and `test.csv` directly under `data/raw/rossmann/`. If your download contains compressed individual files, unpack those too. `sample_submission.csv` is optional.
3. Alternatively, with the project environment active and the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md) authenticated, use these commands from the project root.

```bash
python -m pip install -e '.[kaggle]'
kaggle competitions download -c rossmann-store-sales -p data/raw/rossmann
python -m zipfile -e data/raw/rossmann/rossmann-store-sales.zip data/raw/rossmann
```

4. Validate the files and run a bounded study. Use a fresh output directory per run. Confirm that source, dates, row and store counts in the audit match your download. Output manifests include raw SHA-256 values and the recorded training limits.

```bash
ds-lab audit --data data/raw/rossmann
ds-lab study --data data/raw/rossmann --config configs/study_quick.json --output reports/rossmann-quick
```

5. For a larger budget select `configs/study_full.json`. To produce a forecast file using the original comparison and full-history refit, use `run`. These are distinct experiments. Choose a budget before reviewing final labels. A second run on the same final dates does not supply a new independent test.

```bash
ds-lab study --data data/raw/rossmann --config configs/study_full.json --output reports/rossmann-full
ds-lab run --data data/raw/rossmann --config configs/rossmann.json --output reports/rossmann-forecast
```

The legacy real-data configuration caps learned fitting at the latest 300,000 eligible rows and uses two threads. The full study uses up to 60,000 sampled forecast keys per fit. Loading, validation, calendar lookup and saving every assessed forecast can still be expensive. To limit the cohort, copy the quick study JSON, set `"store_limit": 50` and use that copy with `--config`. This keeps the lowest 50 IDs and still reads the full CSVs. Report the subset, date span, counts, budget, runtime and file hashes with results. The loader labels external CSVs as user-supplied because schema checks alone cannot establish provenance.

Keep credentials, raw data and any derived private reports, artifacts or notebook outputs out of the release. The project license covers its code. Consult the competition terms for third-party data. The project makes no claim about live submission availability.

## File contract

| File | Required columns |
| --- | --- |
| `train.csv` | Store, Date, DayOfWeek, Sales, Open, Promo, StateHoliday, SchoolHoliday |
| `test.csv` | Id, Store, Date, DayOfWeek, Open, Promo, StateHoliday, SchoolHoliday |
| `store.csv` | Store, StoreType, Assortment, CompetitionDistance, Promo2 |

Optional store timing fields are CompetitionOpenSinceMonth, CompetitionOpenSinceYear, Promo2SinceWeek, Promo2SinceYear and PromoInterval. Unavailable fields receive unknown values. Customers may appear in train and is excluded from prediction. Extra daily columns must not duplicate metadata names.

The loader accepts mixed numeric and string zeros for StateHoliday and verifies DayOfWeek against the date. IDs are positive integers. Store/date keys are unique. Each daily record requires one metadata row. Test rows retain original order, carry no Sales and lie after the historical cutoff. The ordinary forecast model rejects dates beyond its configured horizon. The study uses labeled historical blocks exclusively.

## Missingness and zeros

- **Known closure.** Open=0 forces forecasts and interval endpoints to zero. Positive sales on such a training row are rejected.
- **Unknown opening.** Missing Open is treated as possibly open. The plan group includes a missingness flag.
- **Open with zero sales.** Excluded from supervised fitting and RMSPE. Included in point-error diagnostics on all rows and in the study's calibration and primary interval evaluation.
- **Absent date.** An unobserved store-day supplies neither a scored target nor a historical zero. Calendar summaries count observations. Whole missing evaluation dates are rejected.
- **New store.** Metadata remain required. Baselines can fall back to the global positive mean. Learned models handle unknown categories and missing history. See [the dedicated cold-start comparison](METHODS.md#stress-tests).

Store metadata are assumed known at issuance. The CSV format lacks vintage history for auditing that assumption. Supplied holiday and promotion flags are also assumed available unless a scenario explicitly changes them.

## Synthetic data and shifts

`data/demo/` retains the original v0.1 generator and its historical generator version marker. It contains 12 artificial stores, 730 training dates, 8,745 observed training rows, 15 missing store-days and 504 future rows with shuffled IDs. Seasonality, promotion effects, store scale, mild growth, closures and multiplicative noise generate turnover. Customers depends on realized turnover. It illustrates how a powerful feature can be unavailable.

To generate a separate v0.2 stress panel, keep the original inputs untouched.

```bash
ds-lab generate-demo --scenario stress --seed 42 --output reports/stress-input
ds-lab study --data reports/stress-input --config configs/study_quick.json --output reports/stress-study
```

Starting from the legacy panel, the stress generator drops the ten days before the final labeled block for store IDs divisible by three. It adds independent mean-one lognormal noise with log standard deviation `0.025 + 0.035 × (Store mod 4)`, multiplies final-block outcomes by 1.5, and zeros 1.5% of open outcomes in expectation. Its default shift length is 42 days. The Python `generate_demo(..., horizon_days=H, scenario="stress")` API lets you align the shift to another horizon. A second synthetic shift in `interval_metrics.csv` always multiplies the actual evaluation outcomes again. Use the `observed` rows to assess the generator's own shift.

The notebooks resolve `DSLAB_DATA_DIR` from the repository root and disclose the selected stores. They default to the unshifted demo. Running any notebook with real data replaces its outputs with derived results if saved. Use a local copy for private work.
