# Gate 2 v2 — Candidate B frozen acceptance protocol

**Status:** Candidate B is the sole candidate eligible after the registered development selection screen. This document freezes the method and acceptance contract before any acceptance-partition data are generated or inspected.

## 1. Selection evidence

- Development selection workflow: [run #49999693975](https://github.com/MMIR-DS/ecomopti/actions/runs/49999693975).
- Selection source commit: `230b3130f60d11e74e319166ad90a5917bd36470`.
- All 78 immutable shards aggregated to 7,800 mechanism/replicate units with unique evaluation/bootstrap seeds and intact development-only boundaries.
- Candidate B conditional moments passed all six coverage components and both exact-null false-action components. It is the only eligible candidate. Candidate A HC0 and Candidate A wild bootstrap failed the registered selection screen.
- Full results and source hashes are recorded in the EcomOpti Notion remediation log and PR #63.

## 2. Frozen inference method

Selected method: `candidate_b_conditional_moments` only.

1. On the outer training sample, generate out-of-fold AIPW residual components using five-fold shuffled KFold (seed derived from the replicate's moment-model seed).
2. Fit separate `HistGradientBoostingRegressor` models for the conditional residual mean and second moment. Both use learning_rate=0.06, max_iter=100, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=false; min_samples_leaf=30 for moment models.
3. For each fixed evaluation row, predict both moments and compute `vhat_i = max(M2hat_R(X_i) - muhat_R(X_i)^2, 0)`.
4. For policy k, use `SE_k^2 = V^2 / n^2 * sum_i(w_ik^2 * vhat_i)`.
5. Construct one-sided 95% Student-t lower bounds with df=n-1 and Bonferroni adjustment across five nonzero policies (per-policy quantile 0.99). Preserve the frozen point estimate, policy weights, economic assumptions, clipping, policy family, and no-action exact-zero behavior.
6. Apply the unchanged selector to Candidate B's own five lower bounds: choose the largest lower bound and abstain unless it is strictly positive.

Candidate A HC0, Candidate A wild bootstrap, and oracle variance are not part of this acceptance study. No wild bootstrap is executed (zero draws). The Candidate B training/evaluation residual transport assumption remains a stated limitation; the study does not remove possible AIPW conditional bias or training-stage uncertainty beyond what the registered repeated-replicate design captures.

## 3. Frozen experiment partition and inputs

- Six registered development mechanisms only: randomized null/constant/smooth and observed null/constant/smooth.
- Acceptance replicate indices: **1850–3149 inclusive**, exactly 1,300 per mechanism and 7,800 total units.
- Root seed and covariate split seed: 20261215; evaluation stream ID: 2. Training seed streams: training 0, calibration 2, nuisance 3, moment model 300, learner random-state base 100.
- Fixed Phase 1 covariate population and deterministic 65/35 training/evaluation split; no evaluation-covariate resampling.
- Six-month binary churn outcome; generic baseline-risk design; treatment value and treatment cost remain separate; five policies S/T/X/R/DR; 10% capacity; no-action value and LCB exactly zero.
- All four locked mechanisms remain untouched. This acceptance run is not the later fresh-family independent confirmation.

The companion JSON manifest `configs/phase3_gate2_v2_method_freeze_candidate_b.json` records exact source/config/data hashes from the selection run and the runtime contract. The acceptance report must additionally record its own source commit SHA and acceptance-runner SHA-256. No inference source, configuration, seed rule, threshold, or protocol field may be altered after the workflow is triggered.

## 4. Final acceptance criteria (intersection-union gate)

Every component must pass separately; no pooling across mechanisms.

- **Six joint-coverage components:** one-sided 95% Clopper–Pearson lower limit at least 90%, equivalent to at least 1,189 successes out of 1,300 per mechanism.
- **Two exact-null false-action components:** one-sided 95% Clopper–Pearson upper limit at most 5%, equivalent to at most 51 false actions out of 1,300 per null mechanism.
- **G2-C integrity/reproducibility:** all 78 shards present; source, config, covariate and runtime fingerprints match; all replicate units and evaluation seeds unique; training/evaluation customer IDs disjoint; no oracle training leakage; no validation or locked data generated; acceptance partition exactly 1850–3149; locked mechanisms untouched.

The 3% false-action threshold used in development was a candidate-feasibility screen, not the final acceptance limit. The final acceptance limit remains 5% and is not changed by the development result.

## 5. Operating characteristics and power assumptions

At n=1,300 and the frozen cutoffs:

| Component | Assumed true rate | Probability of passing its component |
|---|---:|---:|
| Coverage | 92% | 78.02% |
| Coverage | 94% | 99.989% |
| False action | 5% | 3.92% |
| False action | 4% | 48.04% |
| False action | 3% | 97.52% |
| False action | 2.5% | 99.92% |

Using the development Candidate B false-action rates as plug-in planning values (24/1,300 randomized null; 38/1,300 observed null), the component pass probabilities are approximately 99.99996% and 98.364%, respectively; their product is approximately 98.364% **if** the two mechanism-specific counts are independent. This is not a guarantee: the estimates are noisy, the acceptance experiment is a new replicate partition, and the independence assumption is stated explicitly. Each of the six coverage components has near-certain plug-in pass probability using its observed selection coverage rate, but those estimates are also noisy.

## 6. Frozen runtime and provenance contract

- Python 3.11.18; NumPy 1.26.4; pandas 2.2.3; SciPy 1.13.1; scikit-learn 1.5.2.
- Linux x86_64, glibc 2.35; Haswell OpenBLAS (0.3.23.dev and 0.3.27), pthreads, one thread; libgomp OpenMP, one thread.
- Environment: OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1, OPENBLAS_CORETYPE=Haswell, PYTHONHASHSEED=0.
- Normalize only the ephemeral Ubuntu Azure kernel build ID when comparing shards. Continue exact matching of OS, architecture, libc, Python and numerical-library versions, BLAS/OpenMP implementation/version, architecture, threading layer and thread counts.
- The acceptance runner and aggregator must validate all input hashes against the companion manifest before producing an acceptance verdict.

## 7. Decision boundary

A complete pass validates the Candidate B method only for the six registered synthetic mechanisms and this fixed-cohort experiment. It does not validate real-customer causal effects, authorize CRM export, targeting, production deployment, or use of the four locked mechanisms. PR #62 and PR #63 remain unmerged. No acceptance indices are accessed until this freeze commit and its workflow are complete and immutable.
