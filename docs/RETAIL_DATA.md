# Data card · UCI Online Retail II

**What does a zero mean?** Across 7,370 country-days in this panel, 4,860 have no lines at all and another 225 have lines but none that qualify. Both contribute £0 of observed gross positive invoiced value. Neither establishes closure, a confirmed data outage or lack of demand.

## Source and credit

Daqing Chen (2012), [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository. The [official catalogue](https://archive.ics.uci.edu/dataset/502/online+retail+ii) identifies this as a UK online retailer's transaction history, denominates unit prices in sterling and lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The lab partitions the overlapping sheets, filters lines, selects countries, aggregates values, inserts calendar rows and derives forecasts and error summaries. Keep this attribution, the source and license links and the description of changes with derived material. No endorsement is implied. The project's MIT license covers the code.

The [acquisition record](../reports/retail/data_audit.json) captures the [official ZIP](https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip) retrieved **19 December 2026 at 19:23 UTC** (20 December in Jakarta). These SHA-256 digests identify the observed bytes. They are local measurements, independent of the schema checks.

| Artifact | SHA-256 |
| --- | --- |
| ZIP, 45,622,418 bytes | `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` |
| `online_retail_II.xlsx`, 45,622,278 bytes | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |
| Derived `daily.csv`, revision `uci-502-v1` | `2f378fe14bd29e094e0325a789f4bfeea2bc0d51f793f7618cdbd7a69eea7626` |

## Reproduce from the project root

Use fresh output directories. Only acquisition contacts UCI. If the raw or derived directory already exists and passes verification, reuse it and skip that step. A changed source digest stops processing so that the replacement can be reviewed independently.

```bash
python -m pip install -e '.[retail]'
ds-lab acquire-retail --output data/raw/uci
ds-lab prepare-retail --data data/raw/uci --output data/derived/uci
ds-lab audit --source retail --data data/derived/uci
ds-lab study --source retail --config configs/retail_full.json --data data/derived/uci --output reports/my-retail
```

The first command installs the optional workbook reader. The reference used python-calamine 0.11.0. The raw directory holds only the unchanged ZIP and `retrieval.json`. Preparation verifies both source hashes and processes every row before limiting countries. The derived directory holds `daily.csv` and `data_audit.json`. The audit command checks that CSV against its recorded digest, acquisition metadata and expected grid. Hashes can catch accidental changes but cannot authenticate a substituted local manifest. To establish provenance independently, retrieve the pinned source and prepare again.

Use `configs/retail_quick.json` to reduce model work. It uses the same prepared observations. With the base package alone, `ds-lab rescore --data reports/retail --output reports/replay` recomputes metrics from the bundled forecasts and actuals. No raw invoices, customer identifiers or product lines are needed for replay.

## From 1,067,371 rows to a daily target

Use the date of `InvoiceDate` as written, without a timezone conversion. Treat each dated event as available at the end of that day. The workbook provides no ingestion timestamps or revision history to test this assumption. Drop both outer dates because their completeness is uncertain. Every retained day from 2 December 2009 through 8 December 2011 has one row per selected country.

Each sheet contains **22,523 rows** during 1–9 December 2010. Use the earlier sheet through 30 November 2010 and the later sheet from 1 December 2010 onward. This removes the overlap without matching invoices or collapsing repeated lines. The counts below describe the sheets before filtering, except for the last two rows.

| Audit item | Year 2009-2010 | Year 2010-2011 |
| --- | ---: | ---: |
| First timestamp | 2009-12-01 07:45 | 2010-12-01 08:26 |
| Last timestamp | 2010-12-09 20:01 | 2011-12-09 12:50 |
| Rows | 525,461 | 541,910 |
| Distinct invoices | 28,816 | 25,900 |
| Distinct stock codes | 4,631 | 4,070 |
| Missing description | 2,928 | 1,454 |
| Missing customer ID | 107,927 | 135,080 |
| Cancellation prefix C | 10,206 | 9,288 |
| Adjustment prefix A | 3 | 3 |
| Nonpositive quantity | 12,326 | 10,624 |
| Nonpositive unit price | 3,690 | 2,517 |
| Exact repeats beyond the first | 6,865 | 5,268 |
| Within-sheet repeats retained after line filters | 6,478 | 5,219 |
| All qualifying lines before country selection | 486,444 | 528,478 |

Flags can overlap. For exclusive counts, inspect each sheet's `disposition` in the [audit](../reports/retail/data_audit.json). The first applicable rule wins.

1. Remove invalid timestamps, rows owned by the other sheet and dates outside the retained calendar.
2. Require nonblank country and invoice. Trim spaces and permit the trailing decimal zeros of integer spreadsheet invoice IDs. Reject cancellation IDs beginning with C regardless of case, then reject all other nondigit IDs including A adjustments.
3. Require a nonblank stock code. Retain alphanumeric codes and positive fees. Description and customer ID can be missing. Require finite, strictly positive quantity and price. This omits returns and credits without subtracting them from earlier orders. A later reversal can therefore leave the original positive amount in scope.
4. Sum `Quantity × Price` by customer country and date in GBP, preserving fractional pence until display. A single invoice commonly spans several items. Exact repeats across all eight fields within one sheet might be distinct purchases or recording errors. Without a line key, keep and flag them. This can overstate value if lines were erroneously recorded twice.

All other fields were populated on both sheets. No invoice within a sheet spanned multiple country labels. There were no country whitespace corrections or case-only variants. The grouping retains the source labels, including EIRE. The target cannot determine profit, net receipts, fulfillment, stockouts, units demanded or customer location at delivery.

## Who enters the panel?

Count dates with at least one included line from **2 December 2009 through 30 November 2010**. Exclude Unspecified, European Community, West Indies and Channel Islands as missing or grouped locations. Require 30 active dates, then take the ten highest counts with ascending country name as the tiebreaker. Activity after the cutoff has no influence. The [audit](../reports/retail/data_audit.json) records a decision for all 43 labels, including labels first seen later.

| Country | Active days in the selection period |
| --- | ---: |
| United Kingdom | 298 |
| Germany | 183 |
| EIRE | 168 |
| France | 127 |
| Netherlands | 93 |
| Spain | 52 |
| Belgium | 41 |
| Sweden | 39 |
| Switzerland | 33 |
| Australia | 32 |

Portugal also had 32 active dates and fell outside the cap. After selection, 998,422 qualifying lines remain from 1,014,922. All ten countries stay in the grid for all 737 days. There were 135 dates without any raw lines for **any selected country**, including 104 Saturdays. A shared seasonal pattern or missing feed could affect many series at once. The [protocol](RETAIL_PROTOCOL.md) permits weekday as a calendar feature and never uses an inferred opening schedule.

The adapter records `raw_lines`, `included_lines`, `repeated_lines`, `missing_customer_lines` and `no_included_lines` for audit only. The internal `Store` key is exactly the `Country` string. `Open` is unknown on every row. Calendar, country identity, horizon and observed history supply the predictors. There are no reliable promotion plans, holidays, assortment, competition or operating schedules. Product, customer, price, quantity, line counts and realized value from a forecast date cannot enter its inputs. Only a completed block can refresh history at the next issue.
