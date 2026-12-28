# TensorGrade

**A research workbench for testing ML code and verifying experimental results.**

How do we know a solution that passes a few tests is actually correct? And when a model improves after training, how do we know the change was real rather than a lucky seed?

TensorGrade explores both questions. It runs numerical tests against faulty and correct ML implementations, ranks candidates that may need extra tests, and verifies training improvements on independent seeds. The goal is to make ML evaluation easier to reproduce and inspect, with raw measurements available instead of just a final score.

**[Open the application](https://tensorgrade-ml-eval.onrender.com)** · **[Experiment Verifier](https://tensorgrade-ml-eval.onrender.com/experiment-verifier)** · [Complete methodology](TECHNICAL_NOTES.md)

> The app is hosted on Render's free tier. If the service has been idle, [check the health endpoint](https://tensorgrade-ml-eval.onrender.com/healthz) and allow it to wake up.

## What's inside

| Module | What it does |
| --- | --- |
| **ML grading lab** | Compares fixed, random, and property-based tests for softmax, layer normalization, and masked attention. |
| **Numerical regression** | Checks NaN, infinity, shape, and tolerance failures using reproducible fixtures. |
| **Risk ranking** | Uses static code features to prioritize additional tests after a candidate passes initial checks. |
| **Experiment verifier** | Compares training results across discovery and fresh confirmation seeds, with paired statistical analysis and inspectable raw runs. |

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline research and training"]
        direction TB
        A["DSCodeBench execution records"] --> B["Static feature extraction"]
        B --> C["Logistic and gradient-boosted models"]
        C --> D["JSON weights and evaluation reports"]
        E["Gymnasium CartPole and UCI Optdigits"] --> F["PPO, REINFORCE and MLP training"]
        F --> G["Frozen protocol and raw training logs"]
    end
    subgraph Render["Render web service"]
        direction TB
        H["HTTP server (Python standard library)"]
        I["Seeded mutation and numerical tests"]
        J["Risk model inference"]
        K["Paired statistical verification"]
        H --> I
        H --> J
        H --> K
    end
    D --> J
    G --> K
    L["Browser workbench"] <--> H
    M["Experiment verifier page"] <--> H
```

Model fitting runs locally on CPU. The hosted service loads verified artifacts, runs trusted test fixtures, performs model inference and recomputes statistics. It never executes arbitrary visitor-submitted code.

### How a training result is verified

```mermaid
flowchart TD
    P["Freeze experiment protocol"] --> Q["Train baseline and candidate on six discovery seeds"]
    Q --> R["Record best and mean discovery effects"]
    P --> S["Train both on ten fresh confirmation seeds"]
    S --> T["Evaluate the matched pairs"]
    T --> U["Compute paired effects, bootstrap interval and sign-flip test"]
    U --> V{"Confidence interval relative to practical margin"}
    V -->|Lower bound above| W["Supported at the margin"]
    V -->|Upper bound at or below| X["Rejected at the margin"]
    V -->|Interval crosses margin| Y["Inconclusive"]
    R --> Z["Compare discovery and confirmation"]
    U --> Z
```

For the coding grader, the execution path is:

```mermaid
flowchart LR
    A["ML operation and mathematical contract"] --> B["Seeded inputs and boundary cases"]
    B --> C["Reference and faulty implementations"]
    C --> D["Shape, finiteness and tolerance checks"]
    D --> E["Pass or reject"]
    E --> F["Mutation score"]
    D --> G["Counterexample with seed, input and expected output"]
```

## Results

### 1. Mutation testing

| Test suite | Tests per candidate | Faulty trials rejected | Correct trials accepted |
| --- | ---: | ---: | ---: |
| Fixed examples | 3 | 48/96 | 24/24 |
| Seeded random | 12 | 80/96 | 24/24 |
| Random + property-based | 12 | 96/96 | 24/24 |

The last two suites have equal candidate-call budgets. The property-based mix caught 16 additional faulty trials in this controlled experiment. These are hand-authored mutation cases, not accuracy on real users. [Raw evaluation](evaluation.json) · [Test implementation](tensorgrade.py).

The numerical regression lab also tested 4 valid and 12 invalid outputs. A finite-aware comparator rejected all 12 invalid fixtures, while two naive comparators falsely accepted 2 and 6 respectively. Repeated runs keep the same verdicts but generate a new run ID and measured execution time.

### 2. Risk ranking on public execution data

DSCodeBench-derived execution records provide 24,972 candidate solutions from 999 tasks. The model studies the 7,381 candidates that pass their first three recorded tests; it estimates risk of a later failure. Train, validation, test and PyTorch out-of-domain tasks do not overlap.

| Ranker | Held-out AP | PyTorch OOD AP | OOD failures caught at 20% review budget |
| --- | ---: | ---: | ---: |
| Length-only | 0.2513 | 0.0507 | 10/52 |
| L2 logistic regression | 0.2218 | 0.1608 | **42/52** |
| Experimental histogram gradient boosting | 0.1947 | **0.2037** | 36/52 |

The original logistic ranker remains the primary model. The gradient-boosted model is a live experimental comparator, not a replacement chosen from test results. Length alone is stronger on the in-domain holdout, and neither model determines whether a submission is correct.

[Model evaluation](risk_report.json) · [Model comparison](research/comparison.md) · [Advanced model results](advanced_report.json)

### 3. Experiment verification

There are 64 measured local training runs: 32 for the RL experiment and 32 for the supervised experiment. Each task has six discovery-seed pairs and ten independent confirmation-seed pairs.

| Experiment | Mean confirmation effect | 95% paired bootstrap interval |
| --- | ---: | ---: |
| PPO vs REINFORCE, CartPole-v1 | +159.755 mean return | [102.52, 223.86] |
| MLP learning rate .003 vs .001, UCI Optdigits | +1.029 percentage points | [0.874, 1.185] |

The RL comparison matches **8,192 environment transitions per training run**, not FLOPs or optimizer steps. The supervised study uses the official writer-separated test set, the same architecture and 20 epochs for each configuration. Both results support their prespecified practical margins on these tasks and budgets; they are not a general claim of model superiority.

[Protocol](experiment_protocol.json) · [Complete results](experiment_raw.json) · [Experiment report](experiment_verifier.md) · [Live experiment page](https://tensorgrade-ml-eval.onrender.com/experiment-verifier)

## Run locally

The serving layer uses Python 3.11+ and the standard library. Training dependencies are only needed when reproducing the fits.

```bash
git clone https://github.com/teambugbusters00/Tensor-grade-ml-eval.git
cd Tensor-grade-ml-eval
python -m unittest -v
python server.py
```

Open http://localhost:8000. The current suite has **26 automated tests**.

Reproduce grading and numerical checks:

```bash
python tensorgrade.py --output evaluation.json
python tensorgrade.py --task softmax --seed 101
python numerical_regression.py --output numerical_regression.json
```

Reproduce the risk model:

```bash
python -m pip install -r requirements-train.txt
python train_risk.py --from-features --out .
python research/compare_models.py --data . --out research/comparison_report.json
python train_advanced.py --data . --comparison research/comparison_report.json --out .
```

For RL and UCI training, use the instructions in [experiment_verifier.md](experiment_verifier.md), including the frozen protocol, dependencies, exact dataset hashes and the full training command.

## Data and code

- [DSCodeBench authors' dataset](https://github.com/ShuyinOuyang/DSCodeBench) and [public execution data](https://huggingface.co/datasets/Samsoup/DSCodeBench): 200 recorded test outcomes per candidate. The repo contains derived numeric features, not redistributed third-party code or proprietary submissions.
- [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49): original 3,823 training and 1,797 test records. The [data directory](experiment_data/README.md) specifies its separate CC BY 4.0 license and checksums.
- [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/): online RL environment with recorded training and evaluation seeds.

| Area | Files |
| --- | --- |
| Grading engine | [tensorgrade.py](tensorgrade.py), [numerical_regression.py](numerical_regression.py) |
| Risk models | [train_risk.py](train_risk.py), [risk_model.py](risk_model.py), [advanced_model.py](advanced_model.py) |
| Experiment research | [experiment_train.py](experiment_train.py), [experiment_stats.py](experiment_stats.py), [experiment_verifier.md](experiment_verifier.md) |
| Web application | [server.py](server.py), [index.html](index.html), [experiment_verifier.html](experiment_verifier.html), [render.yaml](render.yaml) |

### HTTP API

| Route | Purpose |
| --- | --- |
| [/healthz](https://tensorgrade-ml-eval.onrender.com/healthz) | Service health |
| [/api/benchmark](https://tensorgrade-ml-eval.onrender.com/api/benchmark?split=evaluation) | Mutation scores |
| [/api/trial](https://tensorgrade-ml-eval.onrender.com/api/trial?task=masked_attention&seed=101) | Seeded counterexamples |
| [/api/numerical-regression](https://tensorgrade-ml-eval.onrender.com/api/numerical-regression) | Regression execution |
| [/api/risk-model](https://tensorgrade-ml-eval.onrender.com/api/risk-model) | Primary trained ranker |
| [/api/advanced-model](https://tensorgrade-ml-eval.onrender.com/api/advanced-model) | Experimental gradient-boosted ranker |
| [/api/experiment-verifier](https://tensorgrade-ml-eval.onrender.com/api/experiment-verifier) | Measured runs and recomputed statistical analysis |

## Motivation and limitations

This project grew out of research into TensorTonic's [ML coding platform](https://www.tensortonic.com/), its [engineering work on property-based graders](https://www.linkedin.com/posts/pratham-grover-428123147_we-give-all-our-users-free-gpus-to-run-kernels-activity-7487730236168523778-PeDW), and Pratham Grover's [discussion of lucky runs in ML research](https://in.linkedin.com/in/pratham-grover-428123147). Related work includes [EvalPlus](https://proceedings.neurips.cc/paper_files/paper/2023/hash/43e9d647ccd3e4b7b5baab53f0368686-Abstract.html) and the [PPO paper](https://arxiv.org/abs/1707.06347).

This is an independent project, not an official TensorTonic integration or reproduction of its internal evaluations. The mutation test families are synthetic, the risk labels come from public model-generated candidates, and the small CPU training studies do not establish GPU or LLM performance. Full limitations and methods are in [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md) and [experiment_verifier.md](experiment_verifier.md).

Code is Apache-2.0. AI assistance was used in implementation and documentation. Third-party datasets retain their original terms.

**Vijay Ramdev** · [GitHub](https://github.com/teambugbusters00)
