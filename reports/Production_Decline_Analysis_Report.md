# Production Decline Analysis Report

## 1. Introduction

Production decline analysis was conducted as part of the Oil & Gas Production Forecasting project using historical production data from the Volve oil field.

The objective was to examine historical oil production behaviour across six wells, identify long-term production trends, investigate the decline characteristics of a selected well, and compare exponential and hyperbolic decline models.

The analysis focuses on historical production patterns and preliminary decline-curve modelling. It does not attempt to estimate recoverable reserves or establish reservoir engineering parameters.

## 2. Dataset Overview

The analysis used the cleaned Volve production dataset.

- **Number of wells:** 6
- **Total production observations:** 9,143
- **Overall date range:** 12 February 2008 – 17 September 2016
- **Production variable:** `BORE_OIL_VOL`
- **Selected well for detailed decline modelling:** NO 15/9-F-14 H

The six wells included:

1. NO 15/9-F-1 C
2. NO 15/9-F-11 H
3. NO 15/9-F-12 H
4. NO 15/9-F-14 H
5. NO 15/9-F-15 D
6. NO 15/9-F-5 AH

## 3. Annual Production Trend Analysis

Annual average oil production was calculated separately for each well to examine changes in production behaviour over time.

The analysis identified different production patterns across the six wells.

### Key observations

- **F-1 C:** Annual average production declined throughout its observed period from 2014 to 2016.
- **F-11 H:** Production increased between 2013 and 2015, followed by a decrease in 2016.
- **F-12 H:** Demonstrated a substantial long-term decline, with a temporary increase in annual average production during 2015.
- **F-14 H:** Recorded its highest annual average production in 2009, followed by a long-term declining trend.
- **F-15 D:** Annual average production declined between 2014 and 2016.
- **F-5 AH:** Only 2016 production observations were available, making long-term trend analysis insufficient.

The annual production comparison demonstrates that production behaviour differs between wells. Some wells exhibit sustained declines, while others show temporary increases or fluctuations.

**Figure:** `results/production_decline/figures/annual_production_trends_all_wells.png`

### Data interpretation considerations

Annual averages were calculated using available recorded observations, including zero-production records. Missing calendar dates were not treated as zero-production observations.

The year 2016 represents a partial year in the dataset and should therefore be interpreted cautiously.

## 4. Detailed Production Analysis – F-14 H

NO 15/9-F-14 H was selected for detailed production decline analysis.

Its historical production dataset contained:

- Total recorded observations: 3,056
- Positive-production observations: 2,723
- Zero-production observations: 333
- Missing calendar dates: 85
- Historical period: 12 February 2008 – 17 September 2016

The historical production profile showed fluctuations in daily oil production, together with a longer-term reduction in production levels.

### Annual average production

| Year | Average oil production |
|---|---:|
| 2008 | 1,835.18 |
| 2009 | 3,209.53 |
| 2010 | 2,279.54 |
| 2011 | 1,512.64 |
| 2012 | 1,043.07 |
| 2013 | 742.98 |
| 2014 | 417.53 |
| 2015 | 214.78 |
| 2016 | 88.23 |

The annual figures indicate a substantial decline following the 2009 production peak.

**Figures:**
- `results/production_decline/figures/f14_h_detailed_production_history.png`
- `results/production_decline/figures/f14_h_monthly_production_analysis.png`

## 5. Production Data Completeness and Candidate Period Selection

Before fitting decline models, the historical production data was examined to identify missing dates, zero-production observations, and periods suitable for decline analysis.

The selected candidate period was:

**January 2013 – June 2016**

This period was selected to examine a relatively sustained declining production phase.

### Candidate period data summary

| Description | Value |
|---|---:|
| Expected calendar days | 1,277 |
| Recorded observations | 1,265 |
| Positive-production observations | 1,248 |
| Zero-production observations | 17 |
| Missing dates | 12 |
| Data coverage | 99.06% |

The candidate period contained 42 monthly positive-production average observations.

The monthly positive-production average decreased from 973.70 in January 2013 to 102.50 in June 2016, representing an approximate reduction of 89.5%.

Although the overall trend was declining, production did not decrease uniformly. Monthly fluctuations were present throughout the selected period.

### Data treatment

- Zero-production records were excluded when calculating the monthly positive-production average used for decline-curve fitting.
- Missing dates were identified separately and were not treated as zero production.
- The candidate period was selected for preliminary historical decline modelling rather than as a confirmed future production forecast period.

**Figure:** `results/production_decline/figures/f14_h_candidate_period_production.png`

## 6. Exponential Decline Model

An exponential decline model was fitted to the monthly positive-production averages for F-14 H.

The model was estimated using log-linear regression, with elapsed time in days as the independent variable and the logarithm of production as the dependent variable.

### Model results

| Metric | Result |
|---|---:|
| Initial production rate (qi) | 1,037.43 |
| Nominal daily decline rate (D) | 0.001796 |
| Effective annual decline rate | 48.11% |
| MAE | 28.57 |
| RMSE | 47.58 |
| R² (original production scale) | 0.9658 |
| R² (log scale) | 0.9830 |

The fitted exponential curve captured the overall declining production pattern during the selected historical period.

The residual analysis was also performed to examine differences between actual and predicted production values.

**Figures:**
- `results/production_decline/figures/f14_h_exponential_decline_fit.png`
- `results/production_decline/figures/f14_h_exponential_residuals.png`

## 7. Hyperbolic Decline Model

A hyperbolic decline model was also fitted to the same candidate-period production observations.

The model was estimated using nonlinear curve fitting with constrained parameter bounds.

### Model results

| Metric | Result |
|---|---:|
| Initial production rate (qi) | 992.09 |
| Initial nominal decline rate (Di) | 0.001688 |
| Hyperbolic exponent (b) | 0.0100 |
| MAE | 28.84 |
| RMSE | 44.71 |
| R² (original production scale) | 0.9698 |
| R² (log scale) | 0.9760 |

The estimated hyperbolic exponent reached the lower parameter bound of 0.01. This indicates that the fitted hyperbolic curve was close to the exponential limiting case under the selected constraints.

Therefore, the estimated exponent should not be interpreted as a precisely established reservoir decline characteristic.

## 8. Exponential vs. Hyperbolic Model Comparison

Both models were evaluated using the same candidate-period observations.

| Evaluation metric | Exponential | Hyperbolic |
|---|---:|---:|
| MAE | 28.57 | 28.84 |
| RMSE | 47.58 | 44.71 |
| R² (original scale) | 0.9658 | 0.9698 |
| R² (log scale) | 0.9830 | 0.9760 |
| Residual standard deviation | 48.15 | 45.20 |

### Comparison findings

- The exponential model achieved a slightly lower MAE.
- The hyperbolic model achieved a lower RMSE and a higher R² on the original production scale.
- The exponential model achieved a higher R² on the logarithmic scale.
- Both models followed broadly similar declining production trajectories.
- Residual analysis indicated differences in model behaviour during the later part of the candidate period.

The hyperbolic model generally produced slightly negative residuals during parts of 2015–2016, indicating some overprediction in that period.

### Preferred preliminary model

The exponential model was retained as the preferred preliminary historical decline curve because it achieved a lower MAE, a higher log-scale R², and followed the later production trajectory reasonably well.

However, the hyperbolic model performed better on RMSE and original-scale R². Consequently, neither model dominated every evaluation metric.

This comparison is based on historical in-sample fitting and should not be interpreted as proof that the exponential model will provide more accurate future forecasts.

**Figures:**
- `results/production_decline/figures/f14_h_exponential_vs_hyperbolic.png`
- `results/production_decline/figures/f14_h_residual_comparison.png`

## 9. Key Findings

The production decline analysis produced the following findings:

1. The six wells demonstrated different annual production patterns, including sustained declines, temporary increases, and fluctuations.
2. F-14 H showed a substantial long-term reduction in annual average oil production after its 2009 peak.
3. The January 2013–June 2016 candidate period provided a high level of recorded-date coverage of 99.06%.
4. Monthly positive-production averages showed an approximate 89.5% reduction between January 2013 and June 2016.
5. Both exponential and hyperbolic models captured the broad historical decline pattern.
6. The exponential model was selected as the preferred preliminary curve based on MAE and log-scale R², although the hyperbolic model performed better on other metrics.
7. Residual analysis highlighted that neither model perfectly captured every production fluctuation.

## 10. Limitations

The following limitations should be considered when interpreting the results:

- The analysis is based on historical production records and does not incorporate detailed reservoir engineering information.
- Zero production may represent shutdowns, operational interruptions, or other conditions rather than natural reservoir decline.
- Missing production dates were not assumed to represent zero production.
- Monthly positive-production averages exclude zero-production observations and therefore do not represent average production across every calendar day.
- The selected candidate period was chosen for historical decline analysis and does not guarantee stable future production behaviour.
- Model fitting was performed on historical observations without an independent future validation period.
- The hyperbolic exponent reached its lower fitting bound, limiting the interpretation of that parameter.
- The 2016 annual averages are based on a partial year.

The fitted curves should therefore be treated as preliminary analytical models rather than validated production forecasts or reserve estimates.

## 11. Conclusion

The production decline analysis provided a detailed examination of historical oil production behaviour across six wells in the Volve oil field.

The analysis identified well-level annual production trends and examined F-14 H in greater detail through monthly production analysis, data completeness assessment, candidate period selection, decline-curve fitting, and residual evaluation.

Both exponential and hyperbolic decline models were investigated. Although their performance differed across evaluation metrics, the exponential model was retained as the preferred preliminary historical decline curve.

Overall, this stage extended the project beyond production forecasting by introducing historical production trend analysis, decline-curve modelling, and model residual comparison.

---

## 12. Output Files

The production decline analysis outputs are organised within the project results directory.

### Figures

`results/production_decline/figures/`

Contains the saved annual production trends, F-14 H production history, candidate period, decline model fits, and residual comparison charts.

### Numerical tables

`results/production_decline/tables/`

Contains the following CSV outputs:

- `well_production_summary.csv`
- `annual_production_summary.csv`
- `f14_h_monthly_production_summary.csv`
- `f14_h_missing_dates_summary.csv`
- `f14_h_candidate_period_monthly_data.csv`
- `f14_h_decline_model_comparison.csv`
- `f14_h_decline_model_predictions.csv`

These files preserve the numerical summaries, model evaluation results, and prediction data generated during the analysis.