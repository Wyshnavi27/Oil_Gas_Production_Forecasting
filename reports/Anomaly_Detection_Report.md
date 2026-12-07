# Anomaly Detection and Production Behaviour Analysis
## Volve Oil Field Production Forecasting Project

### 1. Executive Summary

Anomaly detection was conducted to investigate unusual oil production behaviour across six wells in the Volve oil field dataset. The objective was to identify production observations that deviate from typical patterns, examine significant changes in production behaviour, and provide information that could support production surveillance and further operational investigation.

In an oil and gas production environment, unusual production observations may be associated with several possible circumstances, including changes in well performance, production interruptions, operational adjustments, measurement inconsistencies, or changes in operating conditions. However, identifying an unusual observation does not establish its underlying cause.

Three complementary approaches were implemented: Interquartile Range (IQR), Z-score analysis, and Isolation Forest. Their results were compared to examine the consistency of anomaly detection across statistical and machine-learning approaches.

The analysis identified 486 unique records flagged by at least one of the three methods. Of these, 31 records were identified by all three methods, indicating a group of observations that consistently appeared unusual under different detection approaches.

In addition to statistical and machine-learning anomaly detection, consecutive production observations were examined to identify sudden increases, sudden decreases, production stopping, production restarting, and observations separated by longer time gaps.

The findings provide a preliminary production surveillance perspective. They can help prioritise unusual production observations for further investigation, but they should not be interpreted as confirmed equipment failures, operational incidents, or production losses without supporting operational information.

---

### 2. Business Objective and Industrial Relevance

Production surveillance is an important activity in oil and gas operations because changes in production behaviour can affect production planning, well performance evaluation, and operational decision-making.

Monitoring production volumes only through averages or total production figures may conceal unusual behaviour at individual observations or within individual wells.

For example:

- An unusually high production observation may require verification against normal operating conditions and measurement records.
- A sudden reduction in oil production may justify reviewing well performance and operating history.
- A transition from positive production to zero production may indicate a production interruption that requires contextual investigation.
- Repeated fluctuations may indicate unstable production behaviour or changes in operating conditions.

The purpose of this analysis is therefore to move beyond simply describing production volumes and investigate unusual patterns that could be relevant to production monitoring.

The analysis is designed as an exploratory screening process. It identifies records that may deserve engineering attention rather than automatically diagnosing operational problems.

### 3. Dataset and Analytical Scope

The analysis used the cleaned Volve production dataset.

| Description | Details |
|---|---|
| Oil field | Volve |
| Number of wells | 6 |
| Total production observations | 9,143 |
| Observation period | 12 February 2008 – 17 September 2016 |
| Main production variable | BORE_OIL_VOL |
| Additional production variables | BORE_GAS_VOL, BORE_WAT_VOL |
| Analysis level | Individual production observations, grouped by well where applicable |

The dataset contains daily production observations, although some wells have missing calendar dates between consecutive records.

Production records were retained when oil production was zero because zero-production observations are important for identifying production interruptions and subsequent restarts.

Four missing water-volume observations were also retained in the cleaned dataset. These records were not evaluated by Isolation Forest where the required input information was unavailable.

The analysis was performed on the available historical production data. It did not include complete operational event logs, equipment condition records, maintenance reports, pressure measurements, or confirmed shutdown reasons.

Consequently, operational explanations discussed in this report are potential interpretations rather than verified causes.

---

### 4. Anomaly Detection Methodology

Three complementary methods were selected to identify unusual production observations.

#### 4.1 Interquartile Range (IQR)

IQR is a statistical technique that identifies observations outside the typical distributional range.

The interquartile range is calculated as:

IQR = Q3 − Q1

The upper and lower boundaries are:

Upper boundary = Q3 + 1.5 × IQR

Lower boundary = Q1 − 1.5 × IQR

Observations outside these boundaries are flagged as potential anomalies.

**Industrial relevance:**

IQR provides a straightforward way to identify production observations that differ substantially from the central distribution of recorded production values.

This can be useful during preliminary production data quality checks and the identification of unusually high or low observations.

However, a statistically unusual production value is not necessarily operationally abnormal. Naturally occurring changes in production performance may also produce observations outside the statistical boundaries.

#### 4.2 Z-score Analysis

Z-score analysis measures how far an observation is from the mean in terms of standard deviations.

Z = (x − μ) / σ

Where:

- x represents the observed production value.
- μ represents the mean.
- σ represents the standard deviation.

A threshold of |Z| > 3 was used to identify observations that were substantially distant from the mean.

**Industrial relevance:**

Z-score analysis provides another way of screening extreme production observations.

It can help identify values that are unusually high or low relative to the overall statistical distribution.

However, production data may be skewed and may contain different operating regimes. In such cases, the mean and standard deviation may not fully represent normal production behaviour.

Therefore, Z-score results should be interpreted alongside other analytical evidence.

#### 4.3 Isolation Forest

Isolation Forest is an unsupervised machine-learning algorithm used to identify observations that are easier to isolate from the rest of the dataset.

It creates multiple random isolation trees by repeatedly partitioning the feature space.

Unusual observations tend to become isolated with fewer splits than typical observations.

**Industrial relevance:**

Unlike IQR and Z-score, Isolation Forest uses a machine-learning approach to identify unusual observations.

It can identify unusual combinations of input characteristics rather than relying exclusively on a single statistical boundary.

This provides an additional perspective for investigating production behaviour.

The contamination parameter was configured at 0.05. This is a model setting that influences the expected proportion of observations classified as anomalies. It should not be interpreted as evidence that exactly 5% of the records represent genuine operational problems.

---

### 5. Anomaly Detection Results

The three methods produced the following results:

| Detection method | Records flagged |
|---|---:|
| IQR | 100 |
| Z-score | 31 |
| Isolation Forest | 460 |
| Unique records flagged by at least one method | 486 |
| Records identified by multiple methods | 74 |
| Records identified by all three methods | 31 |

The four records with missing water-volume information were not evaluated by Isolation Forest.

#### 5.1 Interpretation of Statistical Detection Results

IQR identified 100 potential anomalies, whereas Z-score identified 31.

The comparison showed that all 31 Z-score anomalies also overlapped with the IQR results.

This indicates that, for this dataset and the selected thresholds, Z-score identified a smaller subset of observations already identified by IQR.

This does not establish that IQR is universally more accurate or that the additional IQR observations are necessarily operational anomalies.

The difference reflects how the two statistical methods define unusual observations.

IQR uses quartile-based boundaries, whereas Z-score measures distance from the mean using standard deviation. Their different responses to the distribution of production data explain why their detection counts differ.

#### 5.2 Interpretation of Isolation Forest Results

Isolation Forest identified 460 potential anomalies.

This is substantially more than either statistical method.

One possible interpretation is that the machine-learning method identified a broader range of unusual observations based on the input characteristics considered by the model.

However, a higher number of flagged observations does not automatically indicate better detection performance.

The results may include genuine unusual production behaviour, naturally occurring production variability, and observations that require additional context before being classified as operationally significant.

The 0.05 contamination setting also influences the number of observations flagged.

Therefore, the Isolation Forest results should be treated as a screening output rather than a confirmed list of operational incidents.

#### 5.3 Agreement Between Detection Methods

A total of 74 records were flagged by multiple methods, and 31 records were identified by all three approaches.

These overlapping observations are particularly useful for prioritising further investigation because their unusual characteristics were recognised by different detection approaches.

Nevertheless, agreement between algorithms does not establish the physical cause or operational significance of an observation.

It increases analytical consistency, not operational certainty.

The 31 observations identified by all three methods can therefore be considered a useful initial review group for production engineers or data quality analysts.

---

### 6. Production Change and Behaviour Analysis

In addition to identifying unusual individual observations, the analysis examined changes between consecutive available production records within each well.

This provides a different perspective from conventional outlier detection.

An individual observation may not be statistically extreme but may still represent a meaningful change relative to the previous available production observation.

The following calculations were used:

Absolute production change:

Change = Current oil volume − Previous oil volume

Percentage production change:

Percentage change = (Change / Previous oil volume) × 100

Percentage changes were not calculated where the previous oil production was zero because division by zero would make the calculation undefined.

A 30% threshold was adopted as an exploratory rule to classify sudden increases and decreases. It is an analytical threshold selected for this project, not an established operational alarm limit.

#### 6.1 Sudden Production Increases and Decreases

The analysis identified:

- 407 sudden production increases.
- 340 sudden production decreases.

The combined total was 747 observations.

Sudden increases exceeded sudden decreases across all six wells.

The most notable differences were observed in:

- F-1 C: 49 sudden increases and 21 sudden decreases.
- F-14 H: 143 sudden increases and 124 sudden decreases.
- F-12 H: 132 sudden increases and 120 sudden decreases.

**Industrial interpretation:**

A sudden increase in oil production may warrant reviewing the preceding production history and available operating records.

Potential explanations could include a return to production following an interruption, operating-condition changes, or well interventions.

Similarly, a sudden decrease may justify examining operating conditions, production interruptions, well performance, and measurement records.

However, these possibilities cannot be confirmed from production volumes alone.

The consistently higher number of sudden increases is an observed pattern in this dataset. It should not automatically be interpreted as evidence of a particular operational practice or intervention.

#### 6.2 Production Stopping and Restarting

The analysis identified:

- 121 production stopping transitions.
- 121 production restarting transitions.

A production stop was classified when the previous available oil production was positive and the current observation was zero.

A production restart was classified when the previous available oil production was zero and the current observation was positive.

The well-level results were:

| Well | Production stopped | Production restarted |
|---|---:|---:|
| F-1 C | 18 | 18 |
| F-11 H | 10 | 11 |
| F-12 H | 46 | 45 |
| F-14 H | 33 | 33 |
| F-15 D | 13 | 13 |
| F-5 AH | 1 | 1 |

**Industrial interpretation:**

Transitions between positive and zero production are important from a production surveillance perspective.

A production stop may warrant investigation into whether the observation reflects a planned shutdown, an unplanned interruption, operational restrictions, or a data recording issue.

A subsequent restart may indicate that production resumed, but the production dataset alone cannot establish whether the restart followed a maintenance activity, operational adjustment, or another event.

The nearly balanced stopping and restarting counts provide an interesting observation. However, they do not prove that every production stop was followed by a restart within the dataset period.

The transitions represent consecutive available observations, not necessarily confirmed shutdown and restart events recorded in operational systems.

#### 6.3 Observations Across Time Gaps

The analysis identified 71 records classified as Change Across Time Gap.

These observations had more than one calendar day between consecutive available production records.

The identified gap distribution was:

| Gap duration | Number of records |
|---|---:|
| 2 days | 43 |
| 3 days | 8 |
| 4 days | 14 |
| 5 days | 2 |
| 8 days | 2 |
| 12 days | 2 |
| **Total** | **71** |

**Industrial interpretation:**

Production comparisons across longer observation intervals require additional caution.

For example, comparing production values separated by one day is not equivalent to comparing values separated by twelve days.

A substantial change across a longer interval may have occurred gradually, suddenly, or through several unobserved operational events.

Therefore, these records were separated from ordinary one-day sudden-change classifications to avoid treating changes across different observation intervals as directly equivalent.

The time-gap category does not necessarily indicate an operational anomaly. It identifies observations that require a different interpretation because the elapsed time between records is longer.

---

### 7. Overall Production Change Summary

The final production change classification contained 9,143 observations.

| Production change category | Records |
|---|---:|
| No Significant Change | 8,077 |
| Sudden Increase | 407 |
| Sudden Decrease | 340 |
| Production Stopped | 121 |
| Production Restarted | 121 |
| Change Across Time Gap | 71 |
| Not Evaluated | 6 |
| **Total** | **9,143** |

The majority of observations were classified as No Significant Change.

This means that they did not satisfy the selected sudden-change thresholds or the other special classification conditions. It does not prove that production was perfectly stable or that no operationally meaningful changes occurred.

The six Not Evaluated records represent the first available observation for each well, where a previous observation was unavailable for comparison.

---

### 8. Key Industrial Findings

The combined analysis provides several useful findings for preliminary production surveillance.

**Finding 1: Different detection methods identify different forms of unusual behaviour.**

IQR, Z-score, and Isolation Forest produced different detection counts because they rely on different analytical principles.

Using multiple methods provides a broader screening perspective than depending on a single detection technique.

**Finding 2: Agreement between detection methods provides a useful investigation priority.**

The 31 observations identified by all three methods form a consistent group of statistically and algorithmically unusual records.

These observations could be prioritised for detailed review against production history and operational records.

**Finding 3: Sudden production increases were more frequent than sudden decreases.**

The analysis identified 407 increases compared with 340 decreases.

This pattern was observed across all six wells and deserves further investigation using additional operating information.

**Finding 4: Production stopping and restarting transitions were nearly balanced.**

The analysis identified 121 transitions in each direction.

This indicates a similar number of observed transitions into and out of zero production, although it does not establish that individual stops and restarts were paired.

**Finding 5: Observation intervals influence production-change interpretation.**

The 71 records separated by longer time gaps demonstrate why elapsed time must be considered when comparing production values.

Ignoring observation intervals could lead to misleading interpretations of production changes.

**Finding 6: Well-level comparisons require consideration of data volume.**

Wells with more observations naturally have more opportunities to produce flagged records.

For this reason, both absolute counts and percentages were examined.

Well-level anomaly counts should not be interpreted as direct rankings of operational risk without accounting for observation volume, operating history, and well-specific production characteristics.

---

### 9. Assumptions and Analytical Limitations

Several assumptions and limitations must be considered before using these results for operational decisions.

1. **Statistical thresholds:** IQR and Z-score boundaries identify statistical deviations, not confirmed operational incidents.

2. **Machine-learning configuration:** Isolation Forest results depend on the selected input features, model configuration, and contamination parameter.

3. **Exploratory production-change threshold:** The 30% threshold was selected for analytical screening. It has not been validated as an operational alarm threshold.

4. **Historical production data:** The analysis is based on recorded production volumes and available timestamps. It does not provide a complete explanation of the operating conditions behind each observation.

5. **Missing operational context:** Maintenance records, shutdown logs, choke settings, pressure information, and equipment condition data were not incorporated into the analysis.

6. **Time gaps:** Changes between observations separated by multiple days cannot be assumed to have occurred instantaneously.

7. **Well-specific behaviour:** Different wells may have different production characteristics. A common threshold may not represent normal behaviour equally well for every well.

8. **Anomaly interpretation:** An unusual observation may represent genuine production behaviour, a data-quality issue, or an operational event. Further verification is required.

These limitations mean that the analysis should be used as a preliminary screening and investigation-support tool rather than an automated operational diagnosis system.

---

### 10. Recommendations for an Industrial Production Surveillance Workflow

The findings suggest several ways the analysis could be extended towards a practical production surveillance workflow.

**1. Prioritise observations detected by multiple methods.**

Records flagged by all three methods can be placed in a high-priority review group for initial investigation.

This should be treated as an analytical prioritisation rule, not a definitive risk classification.

**2. Investigate sudden production changes against operational records.**

Sudden increases, decreases, and zero-production transitions should be compared with available operating history, shutdown records, maintenance activities, and well intervention reports.

This would help distinguish expected operational changes from unexplained production behaviour.

**3. Develop well-specific production monitoring thresholds.**

Future work could investigate well-specific statistical limits or rolling production baselines.

This may help account for differences in production levels and operating characteristics between wells.

**4. Incorporate additional operational variables.**

Future analysis could include available pressure measurements, choke settings, water cut, gas-oil ratio, operating hours, and equipment or maintenance information.

These variables could provide additional context when investigating unusual production observations.

**5. Develop a production surveillance dashboard.**

A dashboard could combine production trends, anomaly flags, production change categories, and well-level summaries.

Such a system could help analysts monitor production behaviour and identify observations requiring further investigation.

**6. Validate anomaly detection using engineering knowledge.**

Where operational event logs are available, detected anomalies should be compared with documented events.

This would help evaluate whether the detection methods identify operationally meaningful behaviour and support the refinement of thresholds and model configurations.

---

### 11. Conclusion

The anomaly detection and production behaviour analysis provided a structured approach to examining unusual oil production observations across six Volve field wells.

By combining statistical methods, unsupervised machine learning, and consecutive production-change analysis, the project investigated unusual production values, changes in production direction, transitions between zero and positive production, and the effect of irregular observation intervals.

A total of 486 unique records were flagged by at least one detection method. The 31 records identified by all three methods provide a useful starting point for further investigation. The production change analysis also identified 407 sudden increases, 340 sudden decreases, 121 production stopping transitions, 121 restarting transitions, and 71 observations across longer time gaps.

From an industrial perspective, the most important outcome is not simply the number of anomalies detected. It is the ability to identify unusual production behaviour, distinguish different types of production changes, and establish a structured basis for further investigation.

The analysis demonstrates how historical production data can be transformed into useful production surveillance information.

However, the identified anomalies and production changes should not be treated as confirmed operational problems without validation against engineering records and actual operating conditions.

Overall, this work provides an analytical foundation for future production monitoring, well performance investigation, and data-driven decision support within oil and gas operations.