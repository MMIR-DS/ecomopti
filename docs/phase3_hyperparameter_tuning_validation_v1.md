# Phase 3 frozen validation mechanism diagnostic v1

**Workflow:** [GitHub Actions 49087652449](https://github.com/MMIR-DS/ecomopti/actions/runs/49087652449)  
**Commit evaluated:** `2c558a78bcb149ceb503e5cd73dddb40b262eb86`  
**Configuration manifest:** `configs/phase3_tuning_selected_v1.json`  
**Protocol:** development tuning protocol v1.0.0  
**Status:** completed one-time exploratory diagnostic; not confirmatory, not decision-grade.

## 1. Execution and evidence boundary

- Compared fixed baseline and frozen PEHE-selected configurations for S/T/X/R/DR on the same generated development and validation draws.
- Validation mechanisms: `val_poor_overlap_sparse` and `val_nonlinear_piecewise_harm`.
- 10 paired scenario/learner comparisons; paired-generation equality verified.
- Data seed: 20261213. Model seed: 20261214. Capacity: 10%.
- Development training pool: 29,580 rows. Each validation mechanism: 1,056 rows.
- Factual X/A/Y only for fitting; predictions frozen before oracle truth reads.
- Validation generated/evaluated only for the two registered validation mechanisms.
- Locked-test generated/evaluated: false/false.
- Model selection/tuning on validation: false/false.
- Acceptance thresholds frozen: false. This is a diagnostic, not a formal acceptance test.
- Full report JSON SHA-256: `b7b50388820fcebd6fcf78c76a93184f7110e982ed1f6065f213aacd10a7f256`.
- Artifact ZIP SHA-256: `fbd4b43a19fd7130f1bf4c67ba2091c86756e35e6c57077c383ead1d73f4cf76`.

## 2. CATE estimation results

Tuned-minus-baseline PEHE; negative means lower error. The DR row is unchanged because its selected configuration is the fixed baseline.

| Validation mechanism | S | T | X | R | DR |
|---|---:|---:|---:|---:|---:|
| Poor overlap / sparse benefit | -0.00054 | -0.00653 | -0.00740 | -0.00770 | 0 |
| Nonlinear confounding / piecewise benefit-harm | -0.00263 | -0.00436 | -0.00402 | -0.00660 | 0 |

All four non-baseline selected configurations improved PEHE on both validation mechanisms. This is a useful but narrow mechanism-transfer signal: one fixed data seed, one model seed, two validation mechanisms, and one supplied covariate split. It is not a precision-based estimate of generalization.

Effect-ranking correlation remains a concern. In the nonlinear piecewise benefit-harm mechanism, baseline → tuned Spearman correlations were:
- S: -0.418 → -0.719
- T: -0.231 → -0.256
- X: -0.296 → -0.446
- R: -0.191 → -0.161
- DR: -0.217 → -0.217

Thus lower PEHE did not repair treatment-effect ranking under this mechanism shift; for S and X the ranking correlation became more negative.

## 3. Policy consequences at 10% nominal capacity

The no-action policy has synthetic incremental net value 0 in every mechanism. Values below are total synthetic net value for baseline → tuned.

| Validation mechanism | S | T | X | R | DR |
|---|---:|---:|---:|---:|---:|
| Poor overlap / sparse benefit | +30 → +28 | -58 → -54 | -34 → -6 | -2 → +2 | -18 → -18 |
| Nonlinear confounding / piecewise benefit-harm | -426 → -84 | -250 → -262 | -290 → -366 | -334 → -366 | -282 → -282 |

### Interpretation

- In the poor-overlap/sparse-benefit mechanism, S and R have small positive synthetic values; T/X/DR remain below no-action. Tuning moves X and R closer to or slightly above zero, but this is one fixed draw and not a stable policy claim.
- In the nonlinear confounding/piecewise benefit-harm mechanism, **all five tuned configurations have negative net value**, so no-action (0) is superior for every learner.
- Tuning improves S's net value from -426 to -84, but the tuned S policy selects only 1.3% of eligible customers and all selected customers are harmful in this scenario. Lower total harm exposure is not the same as identifying beneficial customers.
- T/X/R tuned policies have more negative net value than their baselines in this harm mechanism. Lower PEHE is therefore not a reliable proxy for improved policy decisions.
- The nonlinear mechanism's true harmful fraction is 28.4%; every learner has negative effect-ranking correlation there.

## 4. Decision

- Frozen validation diagnostic execution: **PASS** (10/10 paired comparisons; matching simulator draws; evidence-boundary assertions passed).
- CATE PEHE transfer to these two validation mechanisms: **encouraging but narrow**.
- Policy quality: **NO-GO**. No-action dominates every learner in the nonlinear piecewise harm mechanism.
- Policy safety / real-customer targeting: **NO-GO**.
- Scientific validity and real-customer causal validity: **NOT ESTABLISHED**.
- Locked-test mechanisms: remain untouched.
- No retuning or policy-threshold selection was performed on validation.

This validation result must not be reused as an untouched final test. Any new tuning, abstention threshold, policy redesign, or model selection based on these outcomes requires a new exploratory protocol version and new independent validation mechanisms. Before a confirmatory study, define the target estimand, minimum effect of interest, false-action and harmful-action tolerances, independent parameter/assignment/outcome/model seed axes, and a precision-based replicate plan. Do not invent those thresholds from this single run.

## 5. Next research priority

The highest-priority follow-up is not another learner search. It is a separately versioned **abstention and policy decision study**:
- Compare no-action, positive-net-value selection, and uncertainty-aware/robust abstention rules.
- Keep the current validation outcomes sealed; use new development mechanisms for policy-rule design.
- Predeclare a null false-action criterion and a harmful-action tolerance before any new validation.
- Preserve estimation metrics and policy metrics as separate decision dimensions.
- Do not claim real-customer safety or campaign ROI from simulator-only evidence.

The existing Phase 3 real-customer targeting verdict remains NO-GO.
