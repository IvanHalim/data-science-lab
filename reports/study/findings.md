# Retail forecasting over 42 days

SYNTHETIC DEMO — generated data, not Rossmann observations

## Forecast calendar

Each row covers one issuance. Later searches can use past assessment blocks. Calibration and final labels stay outside search. Reserved blocks are shown even when unused.

## How much history entered the fit?

At the first fit on 2014-04-23, 12 origins spaced 21 days apart produced 4,846 eligible forecast keys for 2,531 distinct store-day labels. The fit used 3,000 keys for 2,112 labels. We sample keys uniformly without replacement when the cap binds.

## History endpoint

Direct uses history through issue day. Fixed aligns the endpoint with the target weekday. Lowest pooled development RMSPE was 0.0913 for fixed across 864 positive targets. Deltas subtract direct.

## Feature groups

Known closures always predict zero. Removing a parent also removes its interactions. Differences measure predictive usefulness under this recipe. Lowest pooled development RMSPE was 0.0913 for without_history across 864 positive targets. Deltas subtract full.

## Training loss

Each fit uses identical positive examples. Relative weights are proportional to inverse squared sales with mean one. Lowest pooled development RMSPE was 0.0990 for log across 864 positive targets. Deltas subtract log.

## Nested assessment

Each later block assesses the preceding search procedure. Redesign based on these scores makes them development feedback. Pooled outer RMSPE was 0.0882 over 864 positive targets.

## Information and demand shocks

Frozen Ridge. Only level_shift changes outcomes. The other perturbations change forecast inputs. Promo sensitivity has no causal interpretation. Hiding opening status changed all-row MAE by +784.0. RMSPE omits the zero-sales days most exposed to that failure.

## Unseen stores

The same stores are scored twice. The cold fit excludes all their history, including supervised labels. The reference knows their earlier sales. Cold-start MAE was 2,145.6 compared with 596.6 with history.

## Selection on earlier blocks

4 candidates per search. 0 of 24 trial folds failed. Only complete candidates are eligible. Scores here pool inner predictions. The last search fixes the direct, full, log-scale point model at ridge with parameters {"alpha":2.0}.

## Final evaluation

Parameters frozen on 2014-10-08. History refreshed on 2014-11-19. Point RMSPE 0.0882 over 408 positive rows. Nominal coverage was 90.0%. We repaired 1 of 504 quantile triples by sorting. Calibration used 432 possibly-open rows and rank 390. Calibrated bounds covered 83.8% of 408 possibly-open rows at a mean width of 4,794.4. Multiplying sales by 1.5 after issuance gave 23.3% coverage.

## Reading the evidence

RMSPE excludes zeros. MAE, RMSE and bias include them. The spread across origins describes variation. Different forecasts of one target share information. Temporal dependence and drift rule out a blanket coverage guarantee. Synthetic experiments cannot establish real Rossmann accuracy or business impact.
