# Experiment verification: independent training seeds, not lucky runs

This second TensorGrade component is an independent response to the research direction publicly discussed by TensorTonic's founder, Pratham Grover: noisy RL rewards and stochastic learning outcomes require independent verification before declaring an improvement. [Founder discussion](https://in.linkedin.com/in/pratham-grover-428123147). It is neither an exact replication of his research paper nor evidence about any current proprietary TensorTonic system.

## Research question and frozen design

Does the largest apparent improvement on discovery seeds persist when rerunning the same model configurations on independent training seeds? The protocol was frozen before the first training run at SHA-256 04075d49994ad37f7245ae1687fb4ec62aea15a3258eab3ee7a0ab96986c493f. Six discovery pairs and ten confirmation pairs per task, fixed budgets and practical margins. Each pair has two separately trained models; training seed IDs and evaluation episode reset seeds are distinct between phases. The deliberately naive comparison selects the most favorable discovery seed, then compares its effect magnitude with fresh-seed mean paired differences.

### Measured results

64 actual CPU training runs completed: 32 RL (16 seeds × 2 algorithms) and 32 supervised (16 seeds × 2 configurations). Fit-loop wall times summed to 30.67 seconds in the measured environment; data fetching, package setup and evaluation time are excluded. These deliberately small-budget experiments are not large-scale LLM benchmarks.

| Measured experiment | Discovery mean paired delta | Maximum discovery delta | Fresh-seed mean | 95% paired bootstrap interval | Pre-specified margin | Decision |
|---|---:|---:|---:|---:|---:|---|
| CartPole PPO − REINFORCE (return) | −2.05 | +322.45 | +159.755 | [102.51975, 223.855] | +10 | Supported |
| UCI Optdigits MLP LR .003 − .001 (accuracy pp) | +1.2854 | +1.8301 | +1.0295 | [0.87368, 1.18531] | +0.5 | Supported |

Both two-sided exact sign-flip p-values: 0.001953125 under symmetric paired errors. The pre-defined decision is based on a confidence interval versus the practical margin, not just the p-value. A “supported” outcome means evidence for improvement within this particular limited experimental protocol. The selected discovery maximum exceeds the confirmation mean by 162.695 return points and 0.80057 accuracy points respectively; this is not a causal estimate of selection bias (ordinary run variation also contributes, and Optdigits uses a different heldout split).

PPO discovery averaged 252.15 vs 254.2 for REINFORCE, while confirmation averaged 252.81 vs 93.055. This is a particularly instructive example: one spectacular paired discovery run substantially overstates the fresh-seed effect, while the discovery average alone also misses the improvement. Optdigits confirmation accuracy averages 95.6761% vs 94.6466%.

## Real RL training

- Standard [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/), version 1.1.1. This is an official simulation environment, not a downloaded offline dataset.
- NumPy implementation of [Proximal Policy Optimization (PPO)](https://arxiv.org/abs/1707.06347), discrete Bernoulli actor, separate value network, clipped likelihood-ratio objective, entropy bonus, GAE, minibatch Adam. Baseline is complete-episode Monte Carlo REINFORCE with reward-to-go standardization and the same actor architecture. Both actors are 24-unit tanh MLPs; 8,192 environment transitions each. REINFORCE's uncompleted final episode is counted in the budget but excluded from updates, explicitly logged. PPO bootstraps value at time truncation and stops GAE recurrence across reset boundaries.
- 262,144 total training transitions, with 640 evaluation episodes. Each trained policy evaluated greedily on a disjoint stream of 20 environment reset seeds. Evaluation seeds are paired between algorithms within each training seed. The entire policy weights, episode returns, training logs and budgets are saved.
- Environment-step budgets are matched, **not optimizer steps, FLOPs, or wall-clock time**. The PPO actor has more update steps and a separate critic. This trade-off is part of the study's scope, not a claim of algorithm-wide superiority. No GPU benchmarks or GRPO/LLM training are claimed.
- Mean confirmation fit-loop times: PPO 0.716 s, REINFORCE 0.402 s per policy in the measured environment. Timing is descriptive only; no inference of speed advantage.

## Real supervised training

[UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), Alpaydin & Kaynak (1998), CC BY 4.0. The official 3,823 training examples and 1,797 test examples were downloaded and SHA-256 checked. The original data description reports 30 training writers and 13 disjoint test writers. A fixed stratified development split (3058 train, 765 validation) is used; test set is not scored during discovery. Both paired classifiers are 48-hidden-unit scikit-learn MLPs with 20 epochs, Adam, identical data order and initialization seed, varying only learning rate (.001 vs .003). Prediction vectors and per-example correctness on phase evaluation split, training logs and checkpoint hashes are saved; both first confirmation-seed model weights are also included. The same 3,058 training examples are used in confirmation, rather than tuning or re-fitting on the development validation set.

The two original source data files in experiment_data/ are separately CC BY 4.0, with attribution and file hashes. They are **not covered by the surrounding source-code license**.

## Statistical scope

The paired bootstrap resamples training seed differences (20,000 replicates, fixed statistical RNG), not individual evaluation episodes or images, which would produce pseudoreplication. Ten confirmation seed pairs produce limited precision; percentile bootstrap intervals are approximate. The exact sign-flip test assumes symmetric paired errors. No multiple-comparison adjustment or population claim is made. The Optdigits interval quantifies stochastic model variation conditional on this official split, not sample uncertainty across all writers. There is one task per domain, no large benchmark suite; a fresh data domain is necessary before generalizing.

Decision: lower bound above practical margin ⇒ supported; upper bound at/below margin ⇒ rejected at margin; otherwise inconclusive. The protocol, measured data and code are provided to make the claim auditable rather than marketing the strongest number.

## Reproduce

    python -m pip install -r experiment_requirements.txt
    # Official CC BY 4.0 split is included, or independently download/verify it:
    python experiment_download.py --data experiment_data
    # Use a separate directory to preserve the checksummed published artifact.
    mkdir -p reproduction
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiment_train.py --data experiment_data --out reproduction/experiment_raw.json
    python experiment_stats.py --raw reproduction/experiment_raw.json --out reproduction/report.json
    # Wall times and timestamps can vary; compare paired effects, not raw file hashes.
    python -S -m unittest -v test_experiment_verifier

Original measured raw artifact SHA-256: b84eac507c8089d2280d81faece4b790dfac9e839d5cfb43e7941e9cc76296ee. Runtime code uses only Python stdlib to verify protocol/artifact checksums and recompute paired statistics; no heavy model training or fake live metrics in Render. GET /api/experiment-verifier returns the raw observations and independently recomputed report with a per-request run ID and actual analysis elapsed time. /experiment-verifier provides the separate evidence page.
