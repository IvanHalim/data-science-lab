# External validation · retail products

**What can transfer to another panel?** The external test asks whether the locked forecasting and calibration rules work on product quantities. A better score here would support transfer to these product-days. Future UK invoice accuracy remains a separate question.

## Origin and independence

Matthias Brueggenolte, Lara Kuhlmann, Anne Meyer and Michael Henke (2026), [A Sales Dataset – Retail, v1](https://doi.org/10.5281/zenodo.19680571). The [Zenodo record](https://zenodo.org/records/19680571) describes anonymized retail business data and lists the [CC0 1.0 dedication](https://creativecommons.org/publicdomain/zero/1.0/). We checked the catalogue and its open-access metadata, then fetched the [original archive](https://zenodo.org/records/19680571/files/sales-forecasting.zip?download=1) from Zenodo. The lab filters and groups the released quantities and supplies forecasts and diagnostics. The download and full daily input remain local.

The previous study used [Online Retail II](RETAIL_DATA.md) through 8 December 2011. No later complete UCI block was supplied. Zenodo provides different product identifiers, a different measure, and labeled dates from December 2012 through June 2018. No overlap was identified. Because dates have been shifted and the company is anonymous, the publisher's record cannot establish the identity of the business or rule out every shared source. Treat this as an independently sourced panel.

The project had no prior study using this source. During selection we checked the catalogue, including its December 2012 example, file identity, headers and date bounds. We reserved **20 November–31 December 2017** before examining those outcomes. We checked the [protocol](ACTIVITY_PROTOCOL.md) digest before preparing the panel. The external model comparison uses the rules in that file. Replaying the same block cannot provide a second independent test.

## What each row measures

- Use only `sales-forecasting/train/train.csv`. The publisher's `test.csv` covers July–September 2018 and supplies no outcome column. No competition submission is involved.
- On the **reported** calendar from 1 January 2016 through 31 December 2017, keep rows with a nonblank product code `X7`, unit `PC` and finite, strictly positive `SalesQuantity`. Trim spaces from codes and units. Sum by product and date across the remaining dimensions. Keep repeated lines because there is no event key to distinguish repeats from independent sales. This may overcount if the source contains accidental duplicates.
- The unit is **reported PC-scale quantity per product-day**. The supplier may have transformed quantities. We cannot infer actual piece counts, prices, GBP, profit or latent demand. Never rank the two panels by their raw MAE.
- Through 30 November 2016 inclusive, count distinct dates with qualifying sales. Require at least 30 dates, take up to ten products ordered by descending active days and break ties by ascending code text. Retain the same products on all subsequent dates. The audit records the eligible prefix counts and the number below the threshold.
- A missing qualifying row contributes zero observed quantity. This assumes continuous recording. It cannot distinguish a genuinely quiet day, a missing feed, stockouts, retirement or closure. No known-closure override applies.
- Assume a reported date is available at the end of that date. Displacement can distort weekday and seasonal patterns. The source provides no arrival history to validate timeliness. Predictors use the chosen product, calendar, lead and observations available by issue. No target-day quantities or operating plans enter the inputs.

The saved daily file uses `Date`, `Product` and `Sales`. The loader maps `Product` to both `Country` and `Store` for the shared forecasting code and sets `Open` to unknown. In external artifacts these series keys identify products. Group calibration therefore uses product identity at issuance.

## Reproduction

From the project root, use a base installation and separate new or empty output directories. Skip acquisition or preparation if the corresponding verified files already exist.

```bash
python -m pip install -e .
ds-lab acquire-external --output data/raw/zenodo
ds-lab prepare-external --data data/raw/zenodo --output data/derived/zenodo
ds-lab study --source external --config configs/activity_full.json --data data/derived/zenodo --output reports/my-external
```

The acquisition record dates the verified download to 19 December 2026 at 20:16 UTC (20 December in Jakarta). The official archive was 9,459,694 bytes. The published MD5 was `03c6d931fa0faae531d7d018346821c7` and matched the downloaded bytes. The adapter uses the independently recorded SHA-256 digests below. Changes to the pinned source require review.

| Artifact | SHA-256 |
| --- | --- |
| Official ZIP | `a17b757916d90e547c36662103d22822d3b780eeb69315b2614467876913639c` |
| Labeled CSV | `3a51492fe5a056e6414ebdc7e4b49ce5dbf4e88308188374a2a608703d5bf90a` |
| Derived daily CSV, revision `zenodo-19680571-pc-v1` | `96c9b047cb9d13727227376fc986114793b243d4940e47b26bb60d4b1088fa25` |
| Protocol checked before preparation | `fbe35127455c9e3772759441f81d43c0e6316da9599ba0ffbfc347094e13b821` |

`retrieval.json` records the download. `data_audit.json` carries the source, attribution, target, cohort, capabilities, daily digest, preparation time and process peak memory where available. The loader checks the audit, daily digest, rectangular calendar and nonnegative outcomes. The retained forecasts and aggregate observations allow offline scoring without this source archive.
