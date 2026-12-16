# Nested cross-validation for five-class prediction

An R methods demonstration using independently simulated data (6,640 rows, 73 fields). The schema, class counts and rounded marginal missingness rates reflect aggregate design inputs; no original patient rows are included. Values are not validated clinical simulations. Class labels are abstract.

## Workflow

```mermaid
flowchart TD
 A[Synthetic data] --> B[Stratified 70/30 split]
 B --> C[Development set]
 B --> T[Held-out test set]
 C --> D[Outer five-fold CV]
 D --> E[Inner five-fold CV]
 E --> F[Independent log rules, RF imputation and VIF]
 F --> G[Grouped LASSO paths and validation log loss]
 G --> H[One-standard-error lambda]
 H --> I[Refit preprocessing and LASSO on outer training fold]
 I --> J[Rank active predictors by standardized coefficient norm]
 J --> K[Retain at most ten]
 K --> L[Five algorithms share prepared fold]
 L --> M[Outer OOF predictions and model selection]
 M --> N[Repeat inner CV and refit on full development set]
 N --> O[Final model evaluation]
 T --> O
```

Each inner training fold independently learns log transformations, iterative RF imputation and VIF screening. A common fixed absolute lambda grid is evaluated using multinomial log loss. Only grid points fitted in all five folds are eligible. The largest lambda within one standard error of the minimum mean loss is selected. The full outer training fold is then independently preprocessed and fitted at that lambda. Active predictors are ranked by the L2 norm of their class coefficients multiplied by their training standard deviations. Retain all if at most ten, otherwise retain the first ten. Zero active predictors trigger a class-prevalence baseline. No fixed list or exact-ten search is used.

Five algorithms share each outer fold's prepared data. Their hyperparameters are fixed. Select by pooled OOF macro-F1, breaking ties by log loss. Repeat the same feature-selection procedure on all development data and evaluate the selected model once on the held-out test set. LOS, DEATH and APTT_CONTROL are excluded. No outcome is used for imputation. Preprocessing is shared across lambda candidates and downstream algorithms, not across independent training folds.

## Run

```r
source('install_packages.R')
Sys.setenv(SMOKE_TEST='1')
source('run.R')
```

For the full run restart R, set SMOKE_TEST to 0 and source run.R. Smoke mode reduces sample size, RF effort and lambda grid resolution. Results go to outputs_smoke/ or outputs/. The full run uses 36 preprocessing calls, each with up to five RF imputation iterations. No persistent fold cache is implemented.

## Interpretation and limitations

Inner CV tunes the uncapped LASSO, not the downstream capped model or algorithm-specific hyperparameters. The ten-feature cap is a prespecified complexity constraint; it is not a proven optimal feature count. Imputation can depend on other predictors. OOF scores are used for algorithm selection and may be optimistic for the winner; the held-out test set is the final assessment. AdaBoost vote-derived probabilities are not independently calibrated. Multiclass Brier is the average sum of squared class errors. Bootstrap intervals condition on the fitted model. Saved final models accept prepared predictors; a standalone raw-data deployment pipeline is not supplied. The fixed CSV is supplied, not its generator. The full analysis was executed in Posit Cloud with R 4.5.3. The supplied aggregate results are from that run. Supplemental ROC and class summaries were calculated from its saved test probabilities without refitting. The standalone base-R visualization script was subsequently executed in Posit Cloud on the saved full-run results. Confirm distribution rights before publishing. No clinical conclusions are intended.

## Example results

The development and held-out test sets contain 4,648 and 1,992 observations. The five outer folds retained 27, 25, 30, 29 and 29 active LASSO predictors before ranking; the full development set retained 27. All six fits retained ten after ranking. Logistic regression was selected by pooled OOF macro-F1 (0.4255); the held-out macro-F1 was 0.4143 (95% bootstrap CI 0.3958–0.4330), accuracy 0.5452, log loss 1.1153 and multiclass Brier score 0.5790. The held-out macro-average one-vs-rest AUC was 0.7865 and micro-average AUC was 0.8401. No test observation was assigned to class 1 under the argmax rule (83 observed cases). This is a limitation, not evidence of clinical utility.

![Model comparison](figures/model_comparison.png)
![LASSO paths](figures/lasso_cv.png)
![Variable importance](figures/variable_importance.png)
![Selection stability](figures/selection_stability.png)
![Confusion matrix](figures/confusion_matrix.png)
![Class recall](figures/class_recall.png)
![Test ROC](figures/test_roc.png)
![Calibration](figures/calibration.png)

Selected aggregate tables and session information are in `example_results/`. Row-level predictions and fitted model binaries are intentionally omitted from the repository; the analysis recreates them. The updated run.R automatically sources 05_visualization.R to recreate eight figures and supplemental AUC and class metrics. To regenerate from existing results without refitting, set RESULT_DIR to outputs (or outputs_smoke) and source 05_visualization.R. All eight included figures and the supplemental AUC and class metrics are the actual outputs of that standalone R run. The updated end-to-end wrapper has not been rerun as a single job. No paired significance comparisons were performed.

To regenerate the figures from a completed full run without fitting models again:

```r
Sys.setenv(RESULT_DIR="outputs", FIGURE_DIR="outputs/figures")
source("05_visualization.R")
```

The script requires the saved test probabilities and fold summaries; the aggregate example tables alone are not sufficient.
