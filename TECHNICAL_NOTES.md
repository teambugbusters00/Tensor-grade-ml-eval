# TensorGrade — ML Challenge Quality Gate

**Independent AI/ML evaluation prototype** · CPU-only · no API keys · standard-library serving

## [Try the live application](https://tensorgrade-ml-eval.onrender.com)

Hosted on Render free tier. A cold start may take a little time. [Check/wake the API](https://tensorgrade-ml-eval.onrender.com/healthz), then open the application. [Trained-model API](https://tensorgrade-ml-eval.onrender.com/api/risk-model).

TensorGrade is a proposed author-side mutation audit for existing ML challenge graders. In a [public founder post](https://www.linkedin.com/posts/pratham-grover-428123147_we-give-all-our-users-free-gpus-to-run-kernels-activity-7487730236168523778-PeDW), Pratham Grover describes TensorTonic already using shape checks, invariants and seeded randomness, emphasizing the effort of authoring tests for individual problems. TensorGrade does **not** propose adding properties as though they were missing; it offers a reusable quality-audit experiment for test authors to quantify which realistic bug families their graders catch, then identify reproducible counterexamples. The illustrative fixed and random suites can accept plausible but incorrect algorithms. TensorGrade tests that weakness against an example contract-derived boundary/metamorphic suite at a matched **12 candidate invocation** budget. Each failing candidate produces a replayable counterexample and machine-readable binary and shaped rewards.

This is an original independent research prototype for a publicly described authoring workflow, not an official TensorTonic integration, an assertion of flaws in TensorTonic's proprietary tests, or a claim of validated market impact. None of the baseline suites represent TensorTonic's actual grader. 

## Documented historical regression class: invalid numerical answers

**First-party evidence:** TensorTonic's [changelog](https://www.tensortonic.com/changelog), Release 32 dated September 17, 2026, reports that non-finite answers previously accepted in Mean, Median and Mode, Sample Variance, and Linear Regression Closed Form were fixed. This is a historical resolved issue, not an allegation of a current flaw. Releases 73 and 76 also describe improvements to hidden test feedback and reporting erroneous tests. These public notes motivate an author-facing regression gate for numerical edge-case acceptance as the catalog grows; they do not establish that such a gate is missing internally.

The standalone `numerical_regression.py` reproduces a **general bug class** on independently authored sample variance and one-dimensional closed-form linear regression contracts. It computes known finite outputs, then injects NaN, positive/negative infinity, malformed shape/type, and finite wrong outputs. A simple difference-based predicate can accept NaN because IEEE-754 ordered comparisons with NaN are false. A symmetric relative discrepancy can additionally produce NaN from infinity divided by infinity. We compare both illustrative anti-patterns with a comparator that explicitly verifies shape, numeric type, finiteness and tolerance. These are **not** TensorTonic's prior or current comparator implementation. The historical fix is credited to TensorTonic.

```bash
python numerical_regression.py --output numerical_regression.json
```

**Actual 16-fixture execution** (2 tasks × 8 fixtures; 4 valid, 12 invalid):

| Comparator | Valid accepted | Invalid rejected | Invalid falsely accepted |
|---|---:|---:|---:|
| Illustrative naive absolute difference | 4/4 | 10/12 | 2/12 (NaN) |
| Illustrative naive symmetric ratio | 4/4 | 6/12 | 6/12 (NaN, ±Inf) |
| Finite-aware gate | 4/4 | 12/12 | 0/12 |

The live dashboard renders exact inputs, expected/actual outputs, comparator decisions and reasons; non-finite values are explicitly encoded as strings in JSON for interoperability. The numerical fixture study is separate from the main mutation benchmark, and does not alter its results. This small synthetic reproduction is evidence of the bug mechanism, not measured performance across real TensorTonic submissions.

## Real-dataset study: prioritize expensive extra tests with a trained model

### Dataset and provenance

The official challenge dataset was downloaded from the [DSCodeBench authors' repository](https://github.com/ShuyinOuyang/DSCodeBench) at commit `e75ef26fedea7415bdffd3e1cbff95ddad89e7e2` ([exact raw dataset](https://raw.githubusercontent.com/ShuyinOuyang/DSCodeBench/e75ef26fedea7415bdffd3e1cbff95ddad89e7e2/benchmark/DSCodeBench.json), 5,383,031 bytes, SHA-256 `5cf59cf14161016b2b50701db3ae77a186d597841e1777c47393ea78f3a6dc4c`). DSCodeBench is described by Ouyang et al. in [their paper](https://arxiv.org/abs/2505.15621), and the authors report AAAI 2026 acceptance.

The actual execution-label data used for training comes from a **separate secondary packaging**: [Samsoup/DSCodeBench](https://huggingface.co/datasets/Samsoup/DSCodeBench), revision `1579e4766c7502f0dde6b1ee57d693c7689c8c11`, config `seed_1234`. The pack declares the matching upstream commit and independently collected per-candidate 200-element correctness vectors. We downloaded all four verified Parquet partitions (23,628,894 bytes total), checked hashes, matched **999 of 1,000 official problem IDs**, and checked that no task ID appears in multiple partitions. The training labels are existing public execution outcomes; we did **not** re-execute arbitrary model-generated programs or claim that these are the official benchmark authors' original per-test results. The source pack and upstream repository do not visibly declare a reuse license, so the original code, instructions, test scripts, correctness vectors and Parquet files are not redistributed here. The committed CSV files contain non-text computed counts, identifiers and a derived binary label; reproduction retrieves the original data directly. They do not confer rights to the upstream data.

### Cohort, objective and leakage prevention

**Risk target:** among candidates passing the first three recorded tests, predict which would fail at least one of the remaining 197. The target is never supplied as a model input. All eligible candidates are retained; no class rebalancing or test subsampling. 
   
| Partition | Total source candidates | First-three-pass candidates | Later failures | Original tasks |
|---|---:|---:|---:|---:|
| Train | 17,198 | 4,484 | 328 | 699 |
| Validation | 2,406 | 686 | 38 | 99 |
| Held-out test | 2,425 | 875 | 84 | 100 |
| PyTorch out-of-domain (OOD) | 2,943 | 1,336 | 52 | 101 |
| **Total** | **24,972** | **7,381** | **502** | **999** |

Static-only features are code size, Python AST structural counts, numeric guard/shape/dtype token counts and known library indicators (33 features). Inference does not import/eval/execute candidate code. Task IDs and example IDs are used only for provenance and leakage checks, not features. Train-only standardization and L2 logistic regression; regularization C chosen by validation Average Precision, from pre-specified candidates [0.01, 0.1, 1, 10]. Selected C=0.01. The threshold is the highest-risk 20% of validation, frozen at 0.156821 for test/OOD. Exported JSON weights and independent stdlib inference were checked against sklearn across all 7,381 rows with maximum permitted probability discrepancy 1e-11. Training uses the CPU only.

### Actual local model fit and evaluation

| Held-out partition | Model AP | Prevalence AP | Length-only AP | Model ROC-AUC | Top-20% detections | Length-only detections |
|---|---:|---:|---:|---:|---:|---:|
| Test | 0.2218 | 0.0960 | **0.2513** | 0.7312 | 30/84 | **50/84** |
| PyTorch OOD | **0.1608** | 0.0389 | 0.0507 | 0.8660 | **42/52** | 10/52 |

At fixed 20% extra-test candidate budget, random ranking would catch an expected 16.8/84 held-out failures and 10.43/52 OOD failures. The learned model beats this expectation on both groups. However, the simpler length-only baseline is stronger **in-domain**, so this is not evidence for universal learned-model superiority. Validation AP was 0.2567 vs length 0.2242 and prevalence 0.0554. The frozen threshold selected 242/875 held-out examples (TP39, FP203, FN45, TN588; precision .1612, recall .4643) and 297/1,336 OOD examples (TP44, FP253, FN8, TN1031; precision .1481, recall .8462). It is an imperfect triage policy, not an acceptance criterion. A practical rollout would retain deterministic graders as authoritative; compare rankers prospectively and allocate extra tests to high-risk submissions within budget. The dashboard recomputes risk scores from the exported JSON model for five fixed held-out numeric records.

This study is separate from the original three-algorithm mutation and historical numerical fixture studies. It does not establish that TensorTonic currently lacks such a model, its actual learner failure rates, causally improved grading, or that the first three ordered tests are their public tests. Candidate sample groups are correlated by task, PyTorch is a specific out-of-domain holdout, and model-generated solutions are not a representative human learner cohort.

### Reproduce model locally

```bash
# Optional: install training-only dependencies. Runtime server needs Python stdlib only.
python -m pip install -r requirements-train.txt
# Downloads original challenge and execution datasets, verifies exact SHA-256,
# extracts derived numeric CSV features, trains, evaluates, and exports JSON.
python train_risk.py --data ../tensorgrade-data-private --out .
# Or re-train solely from the committed numerical feature tables.
python train_risk.py --from-features --out .
```

The original dataset and execution pack remain in the specified local private folder. All pinned URLs and expected file SHA-256 values are in the reproducible script and report.

## Run it

Requires **Python 3.11+**.

```bash
python -m unittest -v
python numerical_regression.py --output numerical_regression.json
python tensorgrade.py --output evaluation.json
python tensorgrade.py --split dev --output development.json
python tensorgrade.py --task softmax --seed 101
python server.py
```

Open http://localhost:8000. The verified production deployment is at [tensorgrade-ml-eval.onrender.com](https://tensorgrade-ml-eval.onrender.com). Both the CLI and dashboard invoke the same tested Python engine. The service is deployable using `render.yaml`; Render's PORT environment variable is supported.


### Follow-up model comparison (exploratory)

We evaluated 26 configurations of linear, random-forest, histogram gradient-boosting and blended rankers with selection on the same validation tasks only. The validation-selected blend reached AP **0.5253** (vs deployed logistic 0.2567), but fell to **0.2166** on held-out in-domain tasks (deployed 0.2218) and **0.1451** on PyTorch OOD (deployed 0.1608). HistGradientBoosting alone reached OOD AP 0.2037 but caught only 36 of 52 late failures at the 20% review budget, compared with 42 for logistic. Paired task-cluster intervals included zero. We retain the original transparent, low-compute logistic model; deterministic grading remains authoritative. The comparison is exploratory because the original holdout had already been inspected, not new confirmatory evidence.

[Comparison report](research/comparison.md) · [Complete measured JSON](research/comparison_report.json) · [Reproduction script](research/compare_models.py)


## Experiment Verifier — [open the second research page](https://tensorgrade-ml-eval.onrender.com/experiment-verifier)

A second independent experiment is motivated by [Pratham Grover's public research direction](https://in.linkedin.com/in/pratham-grover-428123147): verifying whether stochastic ML/RL improvements survive fresh training and evaluation seeds. This is not a reproduction of his paper or access to internal TensorTonic data.

- **RL study:** PPO versus REINFORCE in official Gymnasium CartPole-v1. Equal 8,192 environment transitions per training run; six exploratory and ten fresh confirmation seeds per policy, 32 actual trainings, 262,144 total training transitions and 640 evaluation episodes. The largest exploratory paired improvement was +322.45 return despite an exploratory mean of −2.05. Fresh confirmation mean +159.755, descriptive paired 95% bootstrap interval [102.52, 223.86], protocol practical margin +10.
- **Supervised study:** original UCI Optical Recognition of Handwritten Digits ([DOI](https://doi.org/10.24432/C50P49), CC BY 4.0) with the official writer-separated test set. Same 48-hidden MLP architecture and 20 epochs, comparing two learning rates (.001, .003), six exploratory and ten fresh confirmation seeds per configuration. 32 actual trainings, confirmation accuracy difference +1.029 percentage points; 95% paired interval [0.874, 1.185], practical margin +0.5 pp. The reported split is the official 3,823 training and 1,797 test examples.
- **Verification:** server recomputes paired statistics from checksummed, measured local training logs. Fresh training seeds are distinct from discovery, and CartPole evaluation episodes use disjoint seed lists. The fixed protocol, raw 64 training runs, per-episode scores, actor weights, model checkpoints, official dataset attribution, and scripts are in the repo. No GPU training or GRPO is claimed. PPO is an appropriate sequential-control baseline; GRPO is not an automatic upgrade for this task.

[Methodology and limitations](experiment_verifier.md) · [Frozen protocol](experiment_protocol.json) · [Raw training records](experiment_raw.json) · [Training script](experiment_train.py) · [UCI dataset attribution](experiment_data/README.md) · [Live analysis API](https://tensorgrade-ml-eval.onrender.com/api/experiment-verifier)

The gradient-boosted risk ranker is also available as a labeled experiment, with dependency-free JSON inference parity on all 7,381 cohort rows. [Advanced model API](https://tensorgrade-ml-eval.onrender.com/api/advanced-model). The primary deterministic grading and original logistic baseline are unchanged. Repeated numerical regression runs show a unique server execution ID and measured runtime while preserving deterministic fixture verdicts.

## Research question

Can replacing half of a seeded random test budget with mathematically motivated probes increase rejection of plausible incorrect implementations without rejecting known-correct implementations?

### Method

- **Three challenge contracts**: row-wise numerically stable softmax; per-row layer normalization with population variance and epsilon 1e-5 inside the square root; scaled dot-product attention with Boolean keep-mask and zero vector for fully masked rows.
- **Fixed baseline:** 3 conventional examples per algorithm, included as a descriptive low-budget baseline, not a budget-matched comparison.
- **Random baseline:** 12 ordinary independently seeded cases with non-square and singleton shapes, variable scales and masks.
- **Property-enhanced:** first 6 cases identical to the random baseline; replace its final 6 with boundary and metamorphic cases. For fairness, each suite calls each candidate exactly 12 times. A metamorphic expected result is derived from the reference on an untransformed input (not another invocation of the candidate).
- **Development:** 6 hand-authored mutation families across 3 fixed dev seeds (18 mutant trials). **Evaluation:** 12 other mutation families across 8 other fixed seeds (96 mutant trials). Every suite also executes one known-correct candidate per algorithm and seed. Distinct splits are not independently blinded; the probe and mutation authors are the same.
- All candidates execute each probe (no early stop). Output must have the correct nested-list shape and finite numbers; comparisons use relative tolerance 1e-6, absolute 1e-8. A candidate passes only if all probes pass.
- Mutation score = rejected mutant trials / all mutant trials. Binary reward is 1 only on full acceptance; shaped reward = passed probes / total probes. These rewards are experimental structured signals; no RL policy training is claimed.

### Actual local evaluation (Python 3.12, CPU)

| Suite | Candidate invocations per trial | Mutant trials rejected | Mutation score | Known-correct trials accepted |
|---|---:|---:|---:|---:|
| 3 fixed examples | 3 | 48 / 96 | 50.00% | 24 / 24 |
| 12 seeded random | 12 | 80 / 96 | 83.33% | 24 / 24 |
| 6 random + 6 property | 12 | 96 / 96 | 100.00% | 24 / 24 |

The budget-matched comparison is **+16.67 percentage points** on these synthetic evaluation trials (16 additional rejections); the test suite accepted every known-correct trial. This is not 100% accuracy on real submissions. Mutation trials share variants across seeds, so observations are correlated. The raw report includes per-seed scores and an exact paired family analysis: two of twelve evaluation families improve (clipped logits and clipped attention scores, each 0/8 to 8/8 detected), ten unchanged, none regress. A deterministic 2,000-draw family-cluster bootstrap gives a descriptive 95% percentile interval of 0 to +41.67 percentage points; this conditional interval includes zero and does not establish population-level superiority. Each random/property suite invokes candidates 1,440 times in the evaluation protocol, including correct trials; oracle construction overhead is not included in the candidate timings.

Development: fixed 15/18, random 15/18, property-enhanced 18/18; all 9/9 correct trials passed each suite. Raw per-probe data and elapsed microseconds are provided in the committed reports; timings depend on machine and concurrent load.

### Failure examples

- Softmax: large positive or negative translations, wrong axis, near ties, underflow-sized tails and logits clipping. 
- Layer normalization: epsilon-sensitive near constants, singleton features, translation/permutation equivariance and population-vs-sample variance.
- Masked attention: all-masked contract, extreme scores, masked-token inertness, query/key length mismatch and aligned key/value/mask permutation.

The dashboard surfaces first failure details: seed, probe, numerical mismatch, exact input arrays and expected arrays. To replay the same case use the same task and seed. A secondary independently coded decimal oracle (50-digit precision, second-moment variance formula, explicit mask) is cross-checked against every fixed/random/property probe over the eight evaluation seeds. This is a numerical consistency check, not independent framework validation; NumPy/PyTorch framework cross-checks remain future work.

## Architecture

```mermaid
flowchart TD
  A[Challenge contract] --> B[Seeded probe generators]
  B --> C[Fixed examples]
  B --> D[Matched random suite]
  B --> E[Matched property suite]
  C --> F[Trusted candidate fixtures]
  D --> F
  E --> F
  F --> G[Shape and numeric oracle checks]
  G --> H[Mutation score and counterexample]
  H --> I[CLI report JSON]
  H --> J[Read-only HTTP dashboard]
  H --> K[Structured reward trace]
```

### API

| Endpoint | Description |
|---|---|
| GET `/healthz` | readiness for hosting |
| GET `/api/risk-model` | trained risk model metrics and live scoring of held-out numeric records |
| GET `/api/numerical-regression` | independently executed historical numerical case-class comparators |
| GET `/api/benchmark?split=evaluation` | live summary and task breakdown |
| GET `/api/benchmark?split=evaluation&full=1` | raw replayable per-test report |
| GET `/api/trial?task=masked_attention&seed=101` | fixture comparison and counterexamples |

Public server deliberately accepts **only trusted built-in fixtures** and bounded seeds. No upload, eval, exec, subprocess, or arbitrary candidate execution endpoint. For real user submissions, use a separately audited isolated worker with network denied, memory/time/output limits and vetted adapters; a public endpoint executing Python directly is not safe.

### Suggested next experiment

Collect de-identified real incorrect solutions or independent mutation operators (with permission), pre-register probe families and budgets, hold out problem families entirely, compare random, property, differential and adversarial tests with matched CPU budgets, and validate across multiple frameworks and dtypes. Include false rejections of independently written valid alternatives, reward-hacking rates, retries and compute cost. Integrate a sandbox boundary before evaluating untrusted code. The current scope is 3 CPU list-math problems, not CUDA kernels, GPU inference, training, TensorTonic telemetry or private repository analysis.

## Public motivation and related work

- [Founder on TensorTonic test authoring](https://www.linkedin.com/posts/pratham-grover-428123147_we-give-all-our-users-free-gpus-to-run-kernels-activity-7487730236168523778-PeDW) — describes their existing shape/invariant/random testing and the associated authoring effort. Our experiment audits illustrative graders, not those internal tests.
- [TensorTonic product](https://www.tensortonic.com/) — machine learning coding challenges, diverse study plans, real test cases and cloud GPU practice.
- [TensorTonic PyTorch practice guide](https://www.tensortonic.com/guides/pytorch-practice-problems) — shape and wrong-axis test design motivation.
- [TensorTonic RL learning guide](https://www.tensortonic.com/guides/how-to-learn-reinforcement-learning) — context for potential environment evaluation, not proof of an integration gap.
- [Pratham Grover's founder page](https://www.tensortonic.com/authors/pratham-grover) and [public GitHub](https://github.com/PrathamLearnsToCode).
- Liu et al., [Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation](https://proceedings.neurips.cc/paper_files/paper/2023/hash/43e9d647ccd3e4b7b5baab53f0368686-Abstract.html), NeurIPS 2023 — a motivating example of expanded test suites for generated code.
- [Code RL reward false positives preprint](https://arxiv.org/abs/2608.24135), arXiv (2026) — related discussion, preprint not peer-reviewed.

## Files

- `risk_model.py`, `train_risk.py`, `risk_weights.json`, `risk_report.json`, `risk_features_*.csv`, `test_risk_model.py`, `requirements-train.txt`: public-data provenance, genuine CPU model training, derived numeric dataset, exported weights, exact report and parity tests.
- `numerical_regression.py`, `test_numerical_regression.py`, `numerical_regression.json`: regression-class reproduction, tests and exact 16-fixture output.
- `tensorgrade.py`: contracts, independent mathematical oracle paths, candidates, generator, scorer, evaluation.
- `server.py` / `index.html`: read-only API and responsive browser dashboard.
- `test_tensorgrade.py`: automated correctness, seed reproducibility, matched budget, metamorphic consistency, and failure replay checks.
- `evaluation.json`, `development.json`: complete actual run outputs with per-probe records.
- `render.yaml`: free Render service blueprint configuration.

AI assistance was used in implementation and documentation. The hand-authored challenge fixtures and mutation experiments are synthetic; the risk-feature CSVs contain numerical data derived from the public DSCodeBench execution pack. No proprietary TensorTonic problem bank or user submissions are included.
