# Phase 3 optional foundation-model integration

## Scope

This research extension adds an optional CausalPFN adapter to the existing Phase 3
estimator contract. It does not replace S/T/X/R/DR, change the benchmark's
scientific verdict, or enable real-customer targeting.

CausalPFN is a pretrained in-context CATE estimator. EcomOpti passes the observed
training covariates, binary treatment assignment, and binary churn outcome to its
native CATEEstimator.fit(X, T, Y) method, then calls
estimate_cate(X_validation). Its effect convention is
E[Y(1)-Y(0)|X]; negative values are beneficial when Y=1 denotes churn.

## Installation

CausalPFN requires Python 3.10+ and PyTorch. Install the optional integration:

    python -m pip install -e ".[phase3-causal]"

The first model fit may download pretrained weights from the Hugging Face model
repository vdblm/causalpfn. Use device="cpu" for CPU inference or
device="cuda:0" when a compatible CUDA runtime is available. The adapter
chooses CUDA when available unless a device is explicitly supplied.

## Minimal use

    from ecomopti.phase3.research.foundation import CausalPFNAdapter

    model = CausalPFNAdapter(device="cpu")
    model.fit(X_train, A_train, Y_train)
    tau_hat = model.effect(X_validation)

The adapter is intentionally isolated in its own module and imports the optional
package lazily. Core EcomOpti installation and existing learners do not require
PyTorch or CausalPFN.

## Evaluation protocol

- Keep the existing S/T/X/R/DR estimators as mandatory comparators.
- Use only the existing training split for fitting and validation split for
  exploratory evaluation. Do not access the contaminated Phase 1 test split.
- Reuse the same DGP scenarios, parameter/assignment seeds, feature contract,
  and policy/economic metrics when the model is benchmarked.
- Record model version, package version, device, weight source, runtime, and
  failures. Pretrained weights and their download/cache state must be recorded
  for reproducibility.
- Do not interpret a CATE accuracy improvement as evidence of improved policy
  value. Compare policy value, regret, harmful-action fraction, and no-action.
- Keep the Phase 3 deployment verdict at NO-GO unless a separately designed
  confirmatory study supplies independent evidence.

## Current implementation status

The adapter and dependency isolation are implemented as a first integration
slice. This does not yet constitute a completed benchmark, validated
uncertainty interval, production integration, or deployment approval.

## Upstream reference

- Balazadeh et al., *CausalPFN: Amortized Causal Effect Estimation via In-Context
  Learning*, NeurIPS 2025:
  https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3d3db07c1bfb63e1d0b998996de1d12-Abstract-Conference.html
- Source and Apache-2.0 license: https://github.com/vdblm/CausalPFN
- Pretrained weights: https://huggingface.co/vdblm/causalpfn
