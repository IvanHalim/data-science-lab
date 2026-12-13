# Data provenance and acquisition

## Official task

Primary source: [Rossmann Store Sales on Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales), with [data definitions](https://www.kaggle.com/competitions/rossmann-store-sales/data). Checked when preparing this release on 2026-12-13.

The original task forecasts six weeks of daily store sales. This project accepts the original train/test/store CSV layout. Download the official files through your own Kaggle account, accepting any applicable competition terms. The competition is historical; this project supports local practice and a compatible prediction file. It does not promise that new live submissions will be accepted.

For authenticated Kaggle CLI users, after installing the optional dependency and configuring your own credentials:

```bash
python -m pip install -e '.[kaggle]'
kaggle competitions download -c rossmann-store-sales -p data/raw/rossmann
python -m zipfile -e data/raw/rossmann/rossmann-store-sales.zip data/raw/rossmann
```

If the CLI asks you to accept rules, do that on Kaggle. A browser download works equally well. Do not add credentials or the downloaded competition data to Git. This project's MIT license does not cover third-party data; refer to the competition's current terms before redistribution or other uses.

## File contract

| File | Required columns |
| --- | --- |
| `train.csv` | Store, Date, DayOfWeek, Sales, Open, Promo, StateHoliday, SchoolHoliday |
| `test.csv` | Id, Store, Date, DayOfWeek, Open, Promo, StateHoliday, SchoolHoliday |
| `store.csv` | Store, StoreType, Assortment, CompetitionDistance, Promo2 |

Optional store timing fields: CompetitionOpenSinceMonth/Year, Promo2SinceWeek/Year, PromoInterval. Missing optional fields receive unknown values, not invented dates. Customers may appear in train and is deliberately ignored in prediction features. Extra daily columns are ignored unless they duplicate metadata names, which is rejected to avoid ambiguous joins.

The loader accepts mixed string/numeric zero representations of StateHoliday. It verifies that DayOfWeek agrees with the parsed date. IDs are positive integers, Store/Date keys are unique, and every daily record must have exactly one store metadata record. Test rows retain their original ordering and must lie after the training cutoff. The model separately checks that dates lie within the configured horizon.

## Missingness and zeros

- **Known closure:** Open=0 is an operational input. A positive Sales value on such a training row is rejected. Prediction and interval bounds are forced to zero.
- **Unknown opening:** missing Open is assumed to mean open. OpenMissing records the uncertainty. This is a modelling policy that should be revisited for actual deployment.
- **Open day with zero sales:** retained for reporting. It is excluded from positive-sales model fitting and from RMSPE, but contributes to absolute-error metrics.
- **Absent observation:** missing Store/Date records are not inserted into the target table. Historical feature construction uses a full calendar grid with NaN for absent labels. A missing date is never converted into zero sales or filled from a future observation.
- **Unseen store:** a metadata row is still required. Baselines fall back to the training global mean; learned models handle unknown categorical values and missing historical sales. Accuracy for such stores is unverified by the ordinary same-store time split.

Static metadata are assumed known at each origin. This dataset does not include metadata version history, so a true point-in-time audit would require additional records. Future promotion and holiday flags are also assumed supplied before the forecast is issued.

## Synthetic demonstration

`data/demo/` contains 12 artificial stores and 730 training calendar days, followed by 42 test dates. One store has 15 omitted observations; some explicit closures and missing test opening values exercise edge cases. A seeded process combines store scale, weekly and annual patterns, a mild trend, promotion associations and multiplicative noise. Customers is deliberately correlated with Sales to illustrate why predictive usefulness alone does not establish feature availability.

`dataset_info.json` labels these records synthetic and records generator settings. No real Rossmann records or private data are included. The generator does not simulate economic causal identification, inventory constraints, competitor dynamics, or realistic abrupt regime changes. Its model rankings are not evidence about performance on the actual competition.

## Notebook data selection

By default, notebooks load the bundled demo. Set `DSLAB_DATA_DIR` to switch datasets; relative paths are interpreted from the project root. Interactive comparisons select the first 12 training store IDs deterministically. This is a convenience subset, not a representative sample or real competition score. CLI experiments do not select this store subset. Every displayed analysis prints its source and selected-store count.
