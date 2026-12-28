# TensorGrade: Exploratory stronger-model comparison

## Question

Would nonlinear models prioritize additional tests more effectively than the deployed L2 logistic model? We used the **existing task-disjoint DSCodeBench-derived candidate cohort** (4,484 train, 686 validation, 875 in-domain test, 1,336 held-out PyTorch OOD). The target is still late failure among candidates passing the first three released tests. Features and labels are identical to the main study. No final test outcomes are input features. The holdouts had been inspected for the original study, so this follow-up is exploratory, not a fresh confirmatory benchmark.

## Procedure

- Fit 6 random forests, 6 extremely randomized trees, 6 histogram gradient-boosting configurations, and the two original logistic baselines on train only; assert that task IDs do not overlap.
- Pick the best tree configuration on validation average precision (AP), then compare six predeclared probability blends with the two baselines. Choose the highest validation AP. Report the chosen blend, the best individual nonlinear model, and both original baselines.
- No hyperparameter fitting or selection on test/OOD. Select the fixed operating threshold at the validation top-20% risk quantile, then apply unchanged to holdouts. Also report exact top-20% budgets separately.
- For correlated candidates, resample entire task groups (1,000 deterministic paired bootstrap draws) for AP differences.

The validation-selected blend is **25% histogram gradient boosting + 75% length-only logistic**. The boosting configuration has 7 maximum leaf nodes, minimum leaf size 40, learning rate 0.05, 100 iterations, and L2 regularization 1.0. The strongest Random Forest validation AP was 0.4662.

## Results

| Model | Validation AP | Test AP | PyTorch OOD AP | Test late failures caught at top 20% | OOD late failures caught at top 20% |
|---|---:|---:|---:|---:|---:|
| Original L2 logistic | 0.2567 | 0.2218 | 0.1608 | 30/84 | **42/52** |
| Length-only logistic | 0.2242 | **0.2513** | 0.0507 | **50/84** | 10/52 |
| Individual HistGradientBoosting | 0.4957 | 0.1947 | **0.2037** | 33/84 | 36/52 |
| Validation-selected blend | **0.5253** | 0.2166 | 0.1451 | 39/84 | 35/52 |

The selected blend improved validation AP, but did not improve holdout AP relative to the deployed logistic model on either partition, and loses 7 OOD detections at the same 268-candidate review budget. The individual HistGB improves OOD AP, but catches fewer OOD late failures under the fixed budget and has worse in-domain AP. Neither warrants replacing the deployed model.

Paired 95% task-cluster bootstrap AP-difference interval (blend minus original logistic): **test [-0.267, +0.137]**; **PyTorch OOD [-0.154, +0.160]**. Both include zero. These are exploratory intervals and do not account for validation model selection or establish population-level superiority.

**Decision:** retain the lightweight deployed logistic risk classifier, with deterministic grader tests authoritative. Obtain a fresh task-grouped dataset before claiming that a more complex model generalizes. See the JSON report for ROC-AUC, Brier scores, validation-fixed thresholds, confusion counts, and every validation ranking.

## Reproduce

Use the repository's pinned training dependencies, then run the comparison from the root:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python research/compare_models.py --data . --out research/comparison_report.json
```

This executes only static numeric features and never arbitrary source code. The research script is not a production serving dependency. Public data provenance and original study limits remain in the root README.

