# Task Enjoyment and AI Automation Preferences
## An AI-assisted analysis of WORKBank and O*NET

Independent research  |  December 2026  |  Exploratory study

### Abstract
How does interest in complete AI automation vary across levels of task enjoyment? Across 5,731 ratings of 844 tasks by 1,361 workers in 104 occupations, the largest adjusted difference occurred between the two lowest enjoyment ratings. Within workers, tasks rated 2 versus 1 on enjoyment had an adjusted difference of −0.507 points in automation desire on a five-point scale (95% CI −0.641 to −0.372). The average difference across the three later steps was −0.246 points. After adjusting for both worker and task effects, the first difference minus the average later difference was −0.216 points (95% CI −0.394 to −0.037). The clearest separation concerned the strongest endorsement of automation. Prediction remained modest for unseen workers (mean R² = .077) and occupations (.073). The results describe stated preferences in one survey. Item order, response habits and scale boundaries may contribute to the pattern.

**Keywords:** AI automation; work enjoyment; work design; secondary analysis; fixed effects; ordinal responses

## 1. Research question and prior evidence
Shao et al. (2025) asked workers about automating tasks drawn from O*NET and asked AI experts to assess technical capability. At the task level, workers’ desire for automation correlated negatively with enjoyment (Spearman ρ = −0.284) and concern about job replacement (ρ = −0.223). It correlated weakly and positively with expert assessments of capability (ρ = 0.17). These findings establish the overall direction of the associations but leave open whether the relationship is equally strong across the enjoyment scale.

This study compares adjacent enjoyment ratings after accounting for differences across workers and tasks. It also examines which levels of automation desire account for the pattern and how well a set of survey responses and work characteristics predicts ratings for new workers or occupations. Each worker rated a given task only once. The estimates therefore compare different tasks rated by the same worker and different workers rating the same task.

Job characteristics theory (Hackman & Oldham, 1976) and self-determination theory (Ryan & Deci, 2000) motivate asking whether people value retaining aspects of their work. But enjoyment is a single self-report item; O*NET descriptors characterize occupations rather than individual need satisfaction, identity, ownership or meaningfulness. The analysis does not test those theories.

<!-- PAGE -->
## 2. Data and measures
WORKBank public-release CSVs were linked to task-level expert ratings and O*NET 29.2 (February 2025). Exact input hashes are recorded in the compendium. The unit is a worker–task rating; each worker belongs to one occupation, and multiple workers may rate the same task.

| Data flow | Count |
|---|---:|
| Worker metadata records | 1,500 |
| Workers with ratings (metadata-only workers excluded) | 1,361 |
| Distinct worker–task ratings | 5,731 |
| Rated tasks; occupations | 844; 104 |
| Expert rows as supplied; after exact deduplication | 2,057; 2,038 |
| Expert IDs in raw, deduplicated and linked data | 53 |
| Expert rows within the 844 analytic tasks | 2,033 |
| Workers with only one rating; removed in worker FE | 175 |
| Worker FE analytic rows; workers | 5,556; 1,186 |

**Release discrepancies.** Shao et al. report recruiting 52 experts. All 53 distinct IDs in this snapshot survive exact deduplication and restriction to rated tasks. IDs need not correspond one-to-one to people. The origin of the discrepancy is unknown. Of 1,500 worker metadata IDs, 139 have no task ratings in the supplied file (122 Prolific, 8 Upwork, 9 word-of-mouth). The original survey skipped unfamiliar tasks, but the specific reason for each absence is not available. There are 21 tasks with only one expert rating; 475 have two, 330 three and 18 four. This differs from the paper’s stated assessment protocol.

Task IDs were unique in the task metadata. All 2,131 metadata tasks matched O*NET 29.2 by ID and SOC and matched task text exactly. All 5,731 desire rows linked to worker metadata and averaged expert ratings. No duplicate worker–task observations or missing retained occupational predictors occurred. Exact duplicate expert rows (19) were dropped before averaging across task ratings.

| Measure | Meaning and level |
|---|---|
| Automation desire (1–5) | Stated preference for AI doing the task completely; higher = more desire |
| Enjoyment (1–5) | Enjoyment of the task apart from compensation |
| Replacement concern (1–5) | Worry about job replacement if AI can perform the task; not actual job security |
| Core skill (1–5); expertise | Self-rated centrality to strengths; novice/average/expert |
| Expert capability and requirements | Task means of judgments on capability, physical action, uncertainty, expertise and communication |
| Importance, frequency, relevance, type | Task metadata; O*NET task descriptors |
| Occupational characteristics | Ten O*NET Work Context or Work Activities indicators, joined by SOC |

The survey appendix gives the item wording. Desire differs from the Human Agency Scale and is not observed behavior. O*NET indicators are occupation attributes, not individual or task-specific measures. Suppressed/not-relevant occupational estimates were set missing before linkage; none remained in the analytic rows.

<!-- PAGE -->
## 3. Analysis plan and model specifications
Model selection was exploratory. Intervals are nominal 95% intervals. Holm adjustments cover specified families of tests only.

The principal regression models automation desire as a numeric 1–5 score. Four indicators for enjoyment categories 2–5 (category 1 reference) avoid imposing equal increments for the predictor. Covariates include the five expert task means, task importance/frequency/relevance/type, worker-rated core skill, replacement concern and categorical expertise. The within-worker specification demeans outcome and design matrix by worker. The first contrast is β₂; the three later contrasts are β₃−β₂, β₄−β₃ and β₅−β₄. The key nonlinear contrast is β₂−(β₅−β₂)/3. It tests deviations from an equal-step association on the recorded score, not on an unobserved psychological continuum.

Adding task fixed effects by alternating demeaning removes stable differences across both workers and tasks; constant task-level controls are absorbed. Occupation-clustered sandwich uncertainty accounts for within-occupation dependencies, including nested workers and tasks, with a t reference distribution (103 df in the main models). Single-rating workers do not contribute to within-worker estimation. For the crossed model, iterative pruning excludes singleton workers/tasks where necessary. A conservative sensitivity correction counts the rank of absorbed effects in the residual degrees-of-freedom adjustment, even though fixed effects are nested in the clusters.

Because the outcome is ordinal, four worker-demeaned **linear probability models** estimate changes in Pr(desire > k), for k = 1, 2, 3, 4. A final check fits separate worker-conditional binary logistic models at each threshold, conditional on each worker’s binary response total. Workers with no response variation at that threshold cannot contribute, so estimates use distinct subsamples. Clustered covariance is computed from occupation-summed worker score vectors and the likelihood Hessian; inference uses t with cluster count minus one df. Four first-minus-later log-odds contrasts receive Holm correction within this family. This is not one proportional-odds model.

Ridge regression used five outer folds and four inner folds to select among six penalties. Each training partition determined its scaling and category encoding. Random row splits allowed workers to recur across training and test sets. Grouped splits held out entire workers or occupations at both stages. The full model combines current self-reports, task descriptors, all expert means (including human agency), expert count and occupation descriptors. The baseline uses capability alone. This comparison cannot isolate the contribution of enjoyment. R² uses the test fold mean as its benchmark. Fold ranges describe variability across splits.

### Additional checks
Ten repetitions of five-fold row splits assessed response tendencies using ridge regression (penalty 5). For workers with at least two training ratings, predictors included averages of enjoyment, core skill and concern, frequencies of midpoint and extreme responses, and mean desire on other tasks. Histories used training data only and excluded each row’s own rating.

The occupational analysis standardizes the outcome and predictors and treats enjoyment as numeric. It includes the five expert means, task importance, frequency and relevance, three worker perceptions and ten occupation descriptors. Holm correction covers the ten descriptors. An alternative regression gives each occupation equal weight and uses HC3 robust standard errors.

<!-- PAGE -->
## 4. Enjoyment and automation desire
![Adjacent contrasts](../figures/5-enjoyment-contrasts.png)

*Figure 1. Worker fixed-effect adjusted adjacent enjoyment contrasts, with nominal occupation-clustered 95% confidence intervals. n = 5,556.*

| Enjoyment contrast | Change in desire | 95% CI |
|---|---:|---:|
| 1 → 2 | −0.507 | [−0.641, −0.372] |
| 2 → 3 | −0.322 | [−0.396, −0.247] |
| 3 → 4 | −0.205 | [−0.305, −0.106] |
| 4 → 5 | −0.211 | [−0.324, −0.099] |
| First minus average later | −0.260 | [−0.395, −0.126] |
| 1 → 5 | −1.246 | [−1.461, −1.031] |

The joint equal-step test yields F(3, 103) = 6.45, p = .000477. With worker and task fixed effects, the first contrast is −0.450 (95% CI −0.596 to −0.304), and the 1-to-5 contrast is −1.153 (−1.377 to −0.929). The first-minus-later contrast remains −0.216 (−0.360 to −0.071). Using all absorbed degrees of freedom, the worker-only first-minus-later contrast has CI −0.412 to −0.109 (p = .000929); the crossed model has CI −0.394 to −0.037 (p = .0184). Removing major occupation groups in turn yields estimates from −0.295 to −0.217. The evidence supports unequal adjacent differences in recorded ratings.

The capability-only pooled regression explains 0.51% of rating variation. This is not evidence of irrelevance: measurement error is material. Repeated expert ratings agree exactly in 37.5% of 1,573 pairs and are within one rating point in 88.9%. A random-task-intercept method-of-moments calculation estimates single-rating ICC ≈ 0.538 and mean task-average reliability ≈ 0.728 (assuming independent exchangeable errors). Among tasks with at least three experts, worker-level desire–capability correlation is 0.137 with all ratings averaged versus median 0.112 using one random expert. These are approximate diagnostics, not correction for attenuation or validation against actual AI performance.

<!-- PAGE -->
## 5. Ordinal scale and response-tendency checks
![Unadjusted distributions](../figures/5-response-distribution.png)

*Figure 2. Observed desire category percentages for each enjoyment category (all 5,731 ratings). Maximum desire occurs for 38.4% at enjoyment 1, 12.5% at 2, 8.4% at 3, 7.1% at 4 and 16.8% at 5. The high-end rebound is descriptive and not the adjusted mean association.*

At enjoyment 1 versus 2, 361 of 941 ratings versus 172 of 1,379 expressed maximum desire. The table separates adjusted probability differences in percentage points (pp) from log-odds contrasts.

| Outcome threshold | ΔPr for 1→2 (pp) | Log-odds first minus later (95% CI) | Holm p |
|---|---:|---:|---:|
| Desire > 1 | −0.77 | +0.667 [0.176, 1.157] | .0166 |
| Desire > 2 | −9.60 | −0.095 [−0.496, 0.305] | .637 |
| Desire > 3 | −19.15 | −0.574 [−0.946, −0.202] | .00847 |
| Desire = 5 | −21.14 | −1.146 [−1.611, −0.680] | .0000167 |

*Linear probability changes use 5,556 rows; conditional logit samples include 331, 631, 644 and 360 workers respectively (1,865; 3,398; 3,408; 2,023 rows). Holm p adjusts only the four conditional-logit nonlinear contrasts.*

For maximum desire, the 1-to-2 conditional log-odds change is −1.460 (95% CI −1.868 to −1.052), or odds ratio 0.232. The corresponding linear probability estimate is −21.1 pp (−26.4, −15.9). At the lowest threshold, the logit change is essentially zero (−0.002; −0.442, 0.439). The pattern persists when the outcome is binary, but its direction depends on the threshold. Different workers contribute to each model, so these coefficients do not directly test differences between thresholds. The spacing of enjoyment categories and possible ceiling or floor effects remain unresolved.

A response-style proxy model improves mean row-level R² from .070 to .092; desire on other tasks raises it to .360, and both to .400. Stable person differences matter, but these proxies are not validated measures of response style. Worker fixed effects remove stable response levels, not category-specific response tendencies, consistency motives, shared questionnaire wording or task-level confounding. The survey asks about enjoyment immediately before automation desire. Respondents may try to answer consistently across the two items. These data cannot separate that tendency from genuine preference.

<!-- PAGE -->
## 6. Prediction and other work characteristics
![Predictive comparisons](../figures/5-prediction.png)

*Figure 3. Mean outer-fold R². Random row and grouped splits answer different prediction questions.*

| Outer split/model | Mean R² | Mean RMSE |
|---|---:|---:|
| Random rows, measured features | .091 | 1.211 |
| Random rows, features + worker ID | .344 | 1.029 |
| Random rows, + worker ID, known-worker subset | .363 | 1.010 |
| Random rows, + worker ID, unknown-worker subset | −.045 | 1.328 |
| Held-out workers, measured features | .077 | 1.218 |
| Held-out workers, capability only | .0004 | 1.268 |
| Held-out occupations, measured features | .073 | 1.222 |
| Held-out occupations, capability only | .0020 | 1.268 |

The unknown-worker subset contains only 280 test ratings across five random folds. It is not a designed new-worker validation. In stricter grouped tests, all five feature-model folds have positive R² (worker range .056–.115; occupation range .048–.103), with no overlapping worker IDs. Compared with capability-only models, measured characteristics add modest predictive information, conditional on current self-report features. This does not identify a generalizable latent trait or a deployable recommendation system.

The full pooled standardized model also includes occupational indicators. Repetition (β = −.099, 95% CI −.160 to −.037; Holm p = .018), contact with others (−.093; Holm p = .0021) and creative thinking (−.095; Holm p = .041) are negative, but occupation-level associations can reflect selection and correlated characteristics. Aggregating to equal occupation weight weakens repetition evidence (−.070; CI −.168 to .028); the estimand changes as well as the weighting. Autonomy, decision impact and error-consequence findings are inconclusive. Core skill centrality changes sign between pooled (+.073) and worker FE (−.056) standardized models; replacement concern remains negative (−.074 within worker). No evidence supports the tested enjoyment-by-capability interaction (joint p = .601).

Among 857 maximum-desire responses, repetition is endorsed in 270/361 (74.8%) at enjoyment 1 versus 34/106 (32.1%) at enjoyment 5; the error/quality item is endorsed in 176/361 (48.8%) versus 72/106 (67.9%). These are multiple-response, selected-subgroup patterns, not established causal mechanisms.

<!-- PAGE -->
## 7. Conclusions and limitations
The largest adjusted decline in stated automation desire occurred between the lowest two enjoyment categories. In particular, the estimated probability of choosing maximum desire was 21.1 percentage points lower at enjoyment 2 than at 1. The estimated difference for choosing anything above the minimum was only −0.77 percentage points (95% CI −3.95 to 2.41). The data provide clearer evidence about strong enthusiasm for automation than about willingness to consider it at all.

WORKBank is a survey of selected computer-performable tasks, captured in early 2025. Release discrepancies, sparse expert ratings, uncertain respondent coverage and lack of a representative sampling design limit inference. Occupational estimates apply to occupation attributes; person-to-task fit, actual autonomy and identity were not measured. No longitudinal design, behavioral outcome, intervention or external holdout is available. Many exploratory tests were performed; even targeted Holm families do not remedy selection of hypotheses after observing data. Models treat measured covariates as available; unmeasured confounding and common-method variance remain. Confidence intervals are conditional on selected specifications, not post-selection intervals.

A follow-up study could randomize question order and observe whether workers actually delegate tasks when AI capability is held constant. That design could help separate survey framing from behavioral preferences.

**Reproducibility.** The companion materials include analysis code, aggregate results and checksums for six source files. A replay using retained inputs reproduced 24 aggregate CSV files. A separate calculation using sparse least squares also recovered the central worker and crossed fixed-effect estimates. The original WORKBank download revision was not recorded, so current downloads may differ.



## References
Shao, Y., Zope, H., Jiang, Y., Pei, J., Nguyen, D., Brynjolfsson, E., & Yang, D. (2025). Future of work with AI agents: Auditing automation and augmentation potential across the U.S. workforce. arXiv:2506.06576. https://arxiv.org/abs/2506.06576v1 (v1, §§2–3 and Appendices A–B).

SALT-NLP. (2025). WORKBank dataset and codebook. https://huggingface.co/datasets/SALT-NLP/WORKBank and https://github.com/SALT-NLP/workbank

U.S. Department of Labor, Employment and Training Administration. (2025). O*NET® database 29.2. https://www.onetcenter.org/db_releases.html and https://www.onetcenter.org/dictionary/29.2/excel/introduction.html (CC BY 4.0; selected data transformed).

Hackman, J. R., & Oldham, G. R. (1976). Motivation through the design of work: Test of a theory. Organizational Behavior and Human Performance, 16(2), 250–279. https://doi.org/10.1016/0030-5073(76)90016-7

Ryan, R. M., & Deci, E. L. (2000). Self-determination theory and the facilitation of intrinsic motivation, social development, and well-being. American Psychologist, 55(1), 68–78. https://doi.org/10.1037/0003-066X.55.1.68
