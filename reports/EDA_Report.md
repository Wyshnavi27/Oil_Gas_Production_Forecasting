
# Exploratory Data Analysis (EDA) Report

## Oil and Gas Production Analysis and Forecasting

### 1. Project Overview

This project focuses on analysing historical oil and gas production data from the Volve field to understand production behaviour, identify unusual observations, and prepare the dataset for production forecasting and anomaly detection.

Exploratory Data Analysis (EDA) is performed to investigate production trends, distributions, relationships between operational variables, data quality issues, and potential outliers.

The findings from this analysis will guide the data preprocessing, feature engineering, and machine learning stages of the project.

### 2. Project Objectives

The main objectives of this analysis are:

- Understand the structure and characteristics of the production dataset.
- Examine oil, gas, and water production patterns.
- Investigate production trends across different wells and time periods.
- Identify missing values, unusual measurements, and potential outliers.
- Analyse relationships between operational parameters and production volumes.
- Identify relevant variables for future production forecasting.
- Establish a foundation for production anomaly detection.


---

## 3. Dataset Description

### 3.1 Dataset Overview

The analysis uses historical production data from the Volve oil field.

The original dataset contains:

- Total records: 15,634
- Total columns: 24
- Data type: Structured time-series production data
- Time-related information: Daily production records
- Well information: Multiple wellbores

### 3.2 Important Dataset Variables

The dataset contains information about production volumes, operating conditions, and well performance.

| Variable | Description |
|---|---|
| DATEPRD | Production date |
| WELL_BORE_CODE | Unique wellbore identifier |
| WELL_TYPE | Well classification (OP or WI) |
| FLOW_KIND | Type of flow |
| ON_STREAM_HRS | Operating hours |
| BORE_OIL_VOL | Oil production volume |
| BORE_GAS_VOL | Gas production volume |
| BORE_WAT_VOL | Water production volume |
| BORE_WI_VOL | Water injection volume |
| AVG_DOWNHOLE_PRESSURE | Average downhole pressure |
| AVG_DOWNHOLE_TEMPERATURE | Average downhole temperature |
| AVG_WHP_P | Average wellhead pressure |
| AVG_WHT_P | Average wellhead temperature |
| AVG_CHOKE_SIZE_P | Average choke opening percentage |

### 3.3 Well and Flow Classification

The original dataset contains different well and flow categories:

| Well type | Flow kind | Number of records |
|---|---|---:|
| OP | Production | 9,143 |
| WI | Injection | 6,473 |
| WI | Production | 18 |
| **Total** | | **15,634** |

The main production analysis focuses on records classified as `OP` and `production`.

The injection records and the 18 `WI` + `production` records are distinguished from the main operational production population to avoid mixing different record categories.


---

## 4. Data Quality and Missing Values

### 4.1 Missing Value Investigation

An initial missing-value investigation was performed to understand the completeness of the dataset.

The following variables contained missing values:

| Variable | Missing Records |
|---|---:|
| ON_STREAM_HRS | 285 |
| AVG_DOWNHOLE_PRESSURE | 6,654 |
| AVG_DOWNHOLE_TEMPERATURE | 6,654 |
| AVG_DP_TUBING | 6,654 |
| AVG_ANNULUS_PRESS | 7,744 |
| BORE_OIL_VOL | 6,473 |
| BORE_GAS_VOL | 6,473 |
| BORE_WAT_VOL | 6,473 |
| BORE_WI_VOL | 9,928 |

### 4.2 Observations from Missing Values

- Several operational pressure and temperature measurements contain substantial missing values.
- Missing production-volume measurements are associated largely with different well and flow categories in the original dataset.
- Injection-related records have different measurement requirements from operational production records.
- Missing values should therefore be investigated in relation to well type and flow category rather than automatically treated as data errors.

### 4.3 Unusual and Inconsistent Measurements

During data investigation, several unusual measurements were identified:

- Some production records contained zero production volumes.
- Four records contained negative water-production values.
- Some downhole pressure and temperature measurements were recorded as zero.
- Eighteen records were classified as `WI` with `production` flow, which requires separate consideration.

These observations should be investigated before preprocessing.

### 4.4 Data Preprocessing Considerations

The EDA identified several considerations for the upcoming machine-learning stage:

- Investigate the causes of missing measurements before selecting an imputation strategy.
- Distinguish genuine zero production from missing or unavailable measurements.
- Investigate negative water-production values before deciding how to handle them.
- Assess zero pressure and temperature readings against the dataset documentation.
- Keep operational production and injection records appropriately separated.
- Avoid automatically removing high production values because some may represent genuine operating conditions.

The preprocessing strategy will be selected based on the intended forecasting and anomaly-detection objectives.



---

## 5. Production Distribution Analysis

### 5.1 Oil Production Distribution

The main oil production analysis focuses on records classified as `OP` and `production`, containing 9,143 valid records.

| Statistical Measure | Oil Production |
|---|---:|
| Count | 9,143 |
| Mean | 1,097.43 |
| Standard Deviation | 1,324.19 |
| Minimum | 0.00 |
| First Quartile (Q1) | 190.89 |
| Median | 559.22 |
| Third Quartile (Q3) | 1,346.34 |
| Maximum | 5,901.84 |
| Skewness | 1.6644 |
| Kurtosis | 1.9933 |

**Key observations:**

- The mean is considerably higher than the median, indicating a positively skewed distribution.
- Most oil production observations are concentrated at relatively lower production levels.
- A smaller number of high-production observations extend the distribution towards larger values.
- The distribution is not symmetrical and contains potential high-value outliers.

### 5.2 Gas Production Distribution

The gas production statistics below were calculated using 9,161 valid production-flow records. This population includes 18 records classified as `WI` and `production`, so it is broader than the OP-only population used for the oil statistics above.

| Statistical Measure | Gas Production |
|---|---:|
| Count | 9,161 |
| Mean | 161,049.06 |
| Standard Deviation | 188,136.41 |
| Minimum | 0.00 |
| First Quartile (Q1) | 29,430.59 |
| Median | 87,749.66 |
| Third Quartile (Q3) | 202,482.30 |
| Maximum | 851,131.52 |
| Skewness | 1.6052 |
| Kurtosis | 1.8624 |

**Key observations:**

- Gas production has a positively skewed distribution.
- The mean is substantially higher than the median, suggesting that some high-production observations influence the average.
- Production values show considerable variation.
- The distribution contains potential high-value outliers.

### 5.3 Water Production Distribution

The water production statistics below use the same 9,161-record production-flow population described in Section 5.2.

| Statistical Measure | Water Production |
|---|---:|
| Count | 9,161 |
| Mean | 1,672.15 |
| Standard Deviation | 1,706.98 |
| Minimum | -457.84 |
| First Quartile (Q1) | 19.87 |
| Median | 1,097.79 |
| Third Quartile (Q3) | 3,260.95 |
| Maximum | 8,019.74 |
| Skewness | 0.5238 |
| Kurtosis | -1.1927 |

**Key observations:**

- Water production shows a moderately positive skew.
- The mean is higher than the median, indicating that higher water-production observations influence the average.
- Water production varies considerably across the dataset.
- Four negative water-production measurements were identified and require further investigation.

### 5.4 Overall Distribution Findings

The distribution analysis highlights the following characteristics:

- Oil and gas production are strongly positively skewed.
- Water production is also positively skewed, but less strongly than oil and gas.
- High production values contribute to the long right tails observed in the distributions.
- The production variables show considerable variation, which should be considered during model development.
- Potential outliers should be investigated in their operational and temporal context rather than automatically removed.

**Population note:** Oil statistics in Section 5.1 use 9,143 `OP` + `production` records. Gas and water statistics in Sections 5.2 and 5.3 use 9,161 valid production-flow records, including 18 `WI` + `production` records. These populations should not be treated as identical.



---

## 6. Production Trends Over Time

### 6.1 Oil Production Trends

The oil production time-series analysis was performed to understand how oil output changed over the observation period.

**Key observations:**

- Oil production shows considerable variation over time.
- Production levels are not constant throughout the observation period.
- High-production periods and lower-production periods are visible.
- Some fluctuations may be associated with changes in operating conditions, well availability, or production performance.
- Long-term production behaviour should be considered when developing forecasting models.

### 6.2 Gas Production Trends

The gas production time-series visualization shows changes in gas output across the observation period.

**Key observations:**

- Gas production experienced high production levels during certain periods, particularly in the earlier years.
- Considerable fluctuations are visible throughout the production history.
- The production trend is not uniform across the entire observation period.
- Gas production should be analysed alongside oil production because the two variables show a very strong positive correlation in the analysed production records.

### 6.3 Water Production Trends

The water production time-series analysis was performed to examine changes in water output over time.

**Key observations:**

- Water production varies considerably across the observation period.
- Periods of higher and lower water production are visible.
- Water production behaviour differs from oil and gas production and should be investigated as a separate production variable.
- Changes in water production may provide useful information for understanding well performance and production behaviour.

### 6.4 Importance of Time-Based Analysis

Time-series analysis is important for the next stages of this project because:

- Historical production patterns provide information for forecasting future production.
- Long-term trends can help distinguish gradual production decline from short-term fluctuations.
- Sudden changes in production may indicate unusual behaviour that requires investigation.
- Time-based features, such as year, month, and previous production values, may be useful during feature engineering.
- Chronological data splitting will help prevent future observations from being used to predict the past during model evaluation.

**Overall finding:** Production trends over time demonstrate that oil, gas, and water output are dynamic rather than constant. Therefore, the forecasting stage should account for temporal patterns and changes in production behaviour.



---

## 7. Well-Wise Production Performance Analysis

### 7.1 Comparison of Selected Wells

A well-wise production comparison was performed to investigate differences in oil, gas, and water production between selected wellbores.

The analysis focused on:

- NO 15/9-F-12 H
- NO 15/9-F-14 H

### 7.2 Average Production Comparison

The following average production values were observed:

| Production Variable | F-12 | F-14 |
|---|---:|---:|
| Average Oil Production | 1,498.56 | 1,290.00 |
| Average Gas Production | 218,436.61 | 189,139.25 |
| Average Water Production | 2,236.03 | 2,330.25 |

**Key observations:**

- F-12 recorded higher average oil production than F-14.
- F-12 also recorded higher average gas production.
- F-14 recorded slightly higher average water production.
- These differences indicate that the selected wells have different production characteristics.

### 7.3 Relationship Between Oil, Gas, and Water Production

The correlation analysis showed the following relationships:

| Relationship | F-12 | F-14 |
|---|---:|---:|
| Oil and Gas | +0.9986 | +0.9983 |
| Oil and Water | -0.4463 | -0.2787 |
| Gas and Water | -0.4348 | -0.2528 |

**Key observations:**

- Both wells show an extremely strong positive relationship between oil and gas production.
- Water production has a moderate negative relationship with oil and gas production in F-12.
- The negative relationships are weaker in F-14.
- These correlations describe associations in the observed data and do not establish causal relationships.

### 7.4 Production Variability

The coefficient of variation (CV) was used to compare relative production variability between the two wells.

| Production Variable | F-12 CV (%) | F-14 CV (%) |
|---|---:|---:|
| Oil Production | 110.96 | 100.65 |
| Gas Production | 107.70 | 97.39 |
| Water Production | 87.32 | 62.78 |

**Key observations:**

- All three production variables show substantial relative variability in both wells.
- F-12 has higher relative variability than F-14 across all three variables.
- Water production has the lowest CV among the three variables for both wells.
- Higher variability may make production forecasting more challenging.

### 7.5 Unusual Production Behaviour

Additional investigation of F-12 identified:

- 220 records with zero oil production.
- These records represented approximately 7.20% of the analysed F-12 records.
- The longest consecutive zero-oil period lasted 36 days, from 13 August 2016 to 17 September 2016.
- The total operating hours during this period were zero.

This illustrates why zero production should be interpreted together with operating hours and other available operational measurements.

### 7.6 Overall Well-Wise Findings

The well-wise analysis indicates that:

- Different wellbores can exhibit different production levels and variability.
- F-12 had higher average oil and gas production than F-14.
- Both wells showed very strong oil-gas correlations.
- F-12 showed greater relative production variability.
- Operating conditions and periods of zero production should be considered when developing well-level forecasting and anomaly-detection approaches.

**Overall finding:** Well-level analysis provides useful information that may be hidden when production data from multiple wells are combined. Well identity should therefore be considered during feature engineering and model development.
 


---

## 8. Outlier Investigation and Unusual Production Measurements

### 8.1 Outlier Detection Method

The Interquartile Range (IQR) method was used to identify potential outliers in oil, gas, and water production.

The IQR is calculated as:

IQR = Q3 - Q1

The outlier boundaries are calculated as:

- Lower boundary = Q1 - 1.5 × IQR
- Upper boundary = Q3 + 1.5 × IQR

Observations outside these boundaries are classified as potential outliers.

The IQR method identifies statistically unusual values but does not automatically determine whether they are measurement errors or genuine operational observations.

### 8.2 Oil Production Outliers

For the main oil production analysis, 9,143 `OP` and `production` records were considered.

| Statistical Measure | Value |
|---|---:|
| Q1 | 190.89 |
| Q3 | 1,346.34 |
| IQR | 1,155.45 |
| Lower Boundary | -1,542.285 |
| Upper Boundary | 3,079.515 |
| Potential Upper Outliers | 986 |

**Key observations:**

- The analysis identified 986 potential upper outliers.
- No lower outliers were identified.
- The outliers represent approximately 10.78% of the 9,143 analysed records.
- High oil production observations may represent genuine periods of strong well performance and should not be removed automatically.

### 8.3 Gas Production Outliers

The gas outlier analysis used 9,161 valid production-flow records, including 18 `WI` and `production` records.

| Statistical Measure | Value |
|---|---:|
| Q1 | 29,430.59 |
| Q3 | 202,482.30 |
| IQR | 173,051.71 |
| Lower Boundary | -230,146.975 |
| Upper Boundary | 462,059.865 |
| Potential Upper Outliers | 916 |

**Key observations:**

- The analysis identified 916 potential upper outliers.
- No lower outliers were identified.
- These observations represent approximately 10.00% of the analysed records.
- High gas production values require investigation in relation to their dates, wellbores, and operating conditions.

### 8.4 Water Production Outliers

The water outlier analysis also used 9,161 valid production-flow records.

| Statistical Measure | Value |
|---|---:|
| Q1 | 19.87 |
| Q3 | 3,260.95 |
| IQR | 3,241.08 |
| Lower Boundary | -4,841.75 |
| Upper Boundary | 8,122.57 |
| Potential IQR Outliers | 0 |

**Key observations:**

- No observations fell outside the IQR boundaries.
- The maximum water production value was 8,019.74, which was below the upper boundary.
- Four negative water-production measurements were identified separately.
- Although these negative values were within the IQR boundaries, they remain unusual and require data-quality investigation.

### 8.5 Investigation of Negative Water Production

Four negative water-production observations were identified:

- Minimum negative value: -457.84.
- Two negative observations occurred on 13 August 2012, affecting both F-12 and F-14.
- The observations require investigation before deciding whether they represent measurement issues or another operational condition.

Negative water-production measurements should not automatically be removed or converted to zero without supporting evidence.

### 8.6 Interpretation of Outlier Findings

The outlier investigation highlights several important points:

- Oil and gas production contain statistically high observations.
- Water production has no IQR-detected outliers, but unusual negative measurements still exist.
- Statistical outliers may represent genuine production behaviour.
- Outlier investigation should consider operational conditions, well identity, and production history.
- Removing all outliers could eliminate useful information about high-production periods.

**Overall finding:** Outlier detection is useful for identifying unusual observations, but engineering context and data-quality checks are necessary before deciding how to handle them during preprocessing and anomaly detection.

**Population note:** The oil outlier figures use the 9,143-record `OP` + `production` population. The gas and water figures use 9,161 valid production-flow records, including 18 `WI` + `production` records. The populations are not identical.
 


---

## 9. Correlation Analysis

### 9.1 Purpose of Correlation Analysis

Correlation analysis was performed to investigate the strength and direction of linear relationships between production variables and operational parameters.

The Pearson correlation coefficient was used.

Its values range from -1 to +1:

- +1 indicates a perfect positive linear relationship.
- -1 indicates a perfect negative linear relationship.
- 0 indicates no linear correlation.

Correlation identifies statistical relationships but does not establish causation.

### 9.2 Relationships Between Production Variables

The analysis identified the following correlations:

| Variable Relationship | Pearson Correlation |
|---|---:|
| Oil and Gas Production | +0.9986 |
| Oil and Water Production | Not reported here |
| Gas and Water Production | Not reported here |

**Key observations:**

- Oil and gas production have an extremely strong positive linear relationship.
- Higher oil production observations generally correspond to higher gas production observations.
- This strong association suggests that oil and gas production may provide useful information when analysing production behaviour.

### 9.3 Relationships Between Operational Variables and Production

The following correlations were identified in the operational production analysis:

| Operational Variable | Oil | Gas | Water |
|---|---:|---:|---:|
| ON_STREAM_HRS | +0.3409 | +0.3526 | +0.4037 |
| AVG_WHP_P | +0.4296 | +0.4277 | -0.3323 |
| AVG_WHT_P | +0.3814 | +0.3948 | +0.6837 |
| AVG_DOWNHOLE_PRESSURE | +0.2485 | +0.2459 | -0.2970 |
| AVG_DOWNHOLE_TEMPERATURE | +0.2898 | +0.2873 | -0.3438 |
| AVG_DP_TUBING | +0.1268 | +0.1253 | -0.1722 |
| AVG_ANNULUS_PRESS | -0.0263 | -0.0295 | +0.0932 |
| AVG_CHOKE_SIZE_P | +0.0291 | +0.0391 | +0.7618 |
| DP_CHOKE_SIZE | +0.2869 | +0.2814 | -0.4959 |

**Key observations:**

- Wellhead pressure shows a moderate positive correlation with oil and gas production.
- Operating hours have positive correlations with all three production variables.
- Choke opening percentage has a strong positive correlation with water production.
- Differential pressure across the choke has a moderate negative correlation with water production.
- Annulus pressure has very weak linear correlations with the three production variables.

### 9.4 Relationships Between Operational Variables

Some operational variables also showed strong correlations with one another:

| Variable Pair | Pearson Correlation |
|---|---:|
| Downhole Pressure and Downhole Temperature | +0.9678 |
| Downhole Pressure and DP Tubing | +0.9497 |
| Wellhead Pressure and DP Choke Size | +0.9089 |
| Downhole Temperature and DP Tubing | +0.8989 |

These strong relationships are important when selecting model features because highly correlated input variables may introduce multicollinearity in some statistical and machine-learning models.

### 9.5 Important Interpretation and Limitations

- Correlation does not prove that one variable causes changes in another.
- Pearson correlation measures linear relationships and may not capture nonlinear patterns.
- Missing measurements can cause different variable pairs to use different numbers of observations.
- Strongly correlated input variables should be examined before selecting features.
- Engineering context is necessary when interpreting relationships between operating parameters and production.

**Overall finding:** Oil and gas production show an extremely strong positive relationship, while several operational variables show moderate or strong associations with particular production variables. These findings provide useful guidance for feature selection, but further investigation is required before drawing engineering conclusions.



---

## 10. Operating Variables and Production Relationships

### 10.1 Operating Hours and Production

The scatter plots showed positive relationships between operating hours and production volumes.

**Key observations:**

- Oil, gas, and water production generally increase with operating hours.
- A dense concentration of observations appears around 24 operating hours.
- Even at full operating hours, production values vary considerably.
- Some observations with fewer operating hours still show relatively high production.

**Interpretation:** Operating hours provide useful information about production availability, but they alone cannot explain the differences in production volumes.

### 10.2 Wellhead Pressure and Production

Wellhead pressure showed moderate positive correlations with oil and gas production and a negative correlation with water production.

**Key observations:**

- Oil and gas production show broad, nonlinear patterns across different wellhead pressure values.
- Higher oil and gas production observations are concentrated within particular pressure ranges.
- Water production shows a different pattern, with relatively higher values in some lower-to-moderate pressure ranges.

**Interpretation:** Wellhead pressure may be a useful predictive feature, but its relationship with production is not necessarily linear.

### 10.3 Wellhead Temperature and Production

Wellhead temperature showed positive correlations with oil, gas, and water production.

**Key observations:**

- Higher oil and gas production observations are concentrated within particular temperature ranges.
- Water production also shows a positive relationship with wellhead temperature.
- Production values become more widely distributed across some temperature ranges.

**Interpretation:** Wellhead temperature may contain useful information about production behaviour. However, the observed associations do not establish a direct causal relationship.

### 10.4 Downhole Pressure and Production

Downhole pressure showed weak-to-moderate positive correlations with oil and gas production and a negative correlation with water production.

**Key observations:**

- A vertical concentration of zero-pressure observations appears in the scatter plots.
- Many non-zero pressure observations are concentrated within particular operating ranges.
- Oil and gas production show considerable variation at similar pressure values.
- Water production follows a different pattern from oil and gas.

**Interpretation:** Downhole pressure may help explain production behaviour, but zero readings and missing measurements require careful investigation before modelling.

### 10.5 Downhole Temperature and Production

Downhole temperature showed positive correlations with oil and gas production and a negative correlation with water production.

**Key observations:**

- Zero-temperature observations form a separate concentration in the scatter plots.
- Non-zero temperature observations are concentrated within particular ranges.
- Production values vary even when downhole temperatures are similar.

**Interpretation:** Downhole temperature may be relevant to forecasting, but zero readings should be assessed before being used as valid measurements.

### 10.6 Differential Pressure Across Tubing and Production

The relationship between differential pressure across tubing (`AVG_DP_TUBING`) and production was relatively weak.

**Key observations:**

- Oil and gas production show similar clusters across different tubing pressure values.
- Water production also forms distinct clusters.
- The overall linear correlations are weak.

**Interpretation:** This variable may provide additional information to a forecasting model, but its individual linear relationship with production is limited.

### 10.7 Annulus Pressure and Production

Annulus pressure showed very weak linear correlations with oil, gas, and water production.

**Key observations:**

- The scatter plots contain a concentration of observations at zero annulus pressure.
- Non-zero measurements form a broader distribution.
- No strong linear pattern is apparent between annulus pressure and the production variables.

**Interpretation:** Annulus pressure may have limited standalone linear predictive value. Its usefulness should be evaluated alongside other variables and after investigating zero readings.

### 10.8 Choke Opening Percentage and Production

Choke opening percentage (`AVG_CHOKE_SIZE_P`) showed very weak linear correlations with oil and gas production but a strong positive correlation with water production.

**Key observations:**

- Oil and gas production display nonlinear patterns across different choke opening percentages.
- Water production shows a stronger positive relationship with choke opening percentage.
- Similar choke opening percentages can correspond to substantially different production volumes.

**Interpretation:** Choke opening percentage may contain useful information, particularly for understanding water production. Its nonlinear relationships should be considered during feature engineering and model selection.

### 10.9 Differential Pressure Across the Choke and Production

Differential pressure across the choke (`DP_CHOKE_SIZE`) showed positive correlations with oil and gas production and a negative correlation with water production.

**Key observations:**

- Oil and gas production show similar broad patterns across different differential pressure values.
- Water production displays a different, generally decreasing pattern as differential pressure increases.
- The relationships are not perfectly linear.

**Interpretation:** Differential pressure across the choke may provide useful operational information, but its relationship with production should be evaluated using appropriate modelling techniques.

### 10.10 Overall Findings

The operating-variable analysis highlights several important points:

- Production behaviour is influenced by multiple operating measurements and cannot be explained by one variable alone.
- Some relationships are nonlinear and may not be fully represented by Pearson correlation.
- Oil and gas production often show similar patterns across operating variables.
- Water production displays different relationships with several operational parameters.
- Zero pressure and temperature readings require further data-quality investigation.
- Feature selection should consider correlation, missingness, engineering relevance, and predictive performance.

**Overall finding:** The scatter-plot analysis suggests that production forecasting should consider multiple operational variables and potentially nonlinear relationships. Tree-based machine-learning models may be useful candidates for evaluating these patterns alongside suitable baseline models.



---

## 11. Final EDA Findings and Data Preparation Recommendations

### 11.1 Summary of Major EDA Findings

The exploratory data analysis identified several important characteristics of the Volve production dataset.

**1. Production behaviour**

- Oil, gas, and water production show considerable variation over time.
- Oil and gas production have strongly positively skewed distributions.
- Production levels differ between individual wellbores.
- Zero production observations need to be interpreted alongside operating hours and other operational information.

**2. Production relationships**

- Oil and gas production have an extremely strong positive correlation.
- Several operational variables show moderate relationships with production.
- Water production behaves differently from oil and gas production for several operational measurements.
- Some relationships are nonlinear and may require models capable of capturing complex patterns.

**3. Outliers and unusual observations**

- Potential high-value outliers were identified in oil and gas production.
- No water-production observations fell outside the calculated IQR boundaries.
- Four negative water-production measurements were identified.
- High production values should be investigated rather than automatically removed.

**4. Data quality**

- Several operational variables contain substantial missing values.
- Zero pressure and temperature readings require investigation.
- Different well and flow categories must be distinguished during data preparation.
- The 18 `WI` + `production` records should not be silently combined with the main operational production population.

### 11.2 Data Preparation Recommendations

Based on the EDA findings, the following steps are recommended before machine-learning development:

- Filter the main production dataset to the appropriate operational well and flow categories.
- Convert and validate date-related variables.
- Investigate missing values and select suitable handling strategies.
- Distinguish genuine zero production from unavailable or missing measurements.
- Investigate negative water-production values.
- Evaluate potential outliers using operational and temporal context.
- Consider well-specific production characteristics.
- Create relevant time-based and historical production features.
- Examine highly correlated input variables before selecting model features.

### 11.3 Recommendations for Production Forecasting

The EDA findings suggest that the forecasting stage should:

- Use chronological training and testing periods.
- Establish a simple baseline forecasting model before evaluating more complex models.
- Consider historical production values and relevant operational variables as potential predictors.
- Evaluate models using appropriate regression metrics.
- Compare predicted production with actual production over time.
- Examine performance across different wells where sufficient data is available.

### 11.4 Recommendations for Anomaly Detection

The findings also provide a foundation for production anomaly detection.

The planned approach is to:

- Estimate expected production using a forecasting model.
- Compare actual production with predicted production.
- Calculate prediction residuals.
- Identify unusually large deviations from expected production.
- Investigate sudden production declines and unusual production changes.
- Use operating hours and other available measurements to help interpret flagged observations.

A flagged observation should be treated as a potential anomaly requiring investigation, not automatically as evidence of equipment failure or an operational problem.

### 11.5 EDA Conclusion

The exploratory data analysis provided an understanding of production distributions, time-based behaviour, well-level differences, operational relationships, outliers, and data-quality issues.

These findings establish a foundation for the next stage of the project: data preprocessing, feature engineering, production forecasting, and anomaly detection.

The EDA findings will guide the selection of relevant features, the handling of unusual observations, and the evaluation of machine-learning models.
