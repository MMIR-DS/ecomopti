# Phase 3 optional foundation-model integration

## Scope

This research extension adds an optional CausalPFN adapter and a validation-only
benchmark path to the existing Phase 3 estimator and policy metric contracts.
It does not replace S/T/X/R/DR, change the scientific verdict, or enable
real-customer targeting.

CausalPFN is a pretrained in-context CATE estimator. EcomOpti passes observed
training covariates, binary treatment assignment, and binary churn outcome to
its native CATEEstimator.fit(X, T, Y) method, then calls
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

## Validation-only benchmark

The one-run benchmark reuses the existing effect and policy metrics and rejects
any input that includes a test split:

    from ecomopti.phase3.research.foundation_benchmark import run_causalpfn_benchmark

    report = run_causalpfn_benchmark(
        {"train": train_frame, "val": validation_frame},
        historical_train,
        feature_names,
        capacity_fractions=[0.05, 0.10, 0.20],
        device="cpu",
    )

The repeated suite varies DGP parameter and treatment/outcome seeds. It does not
create a model-seed axis: CausalPFN is a fixed pretrained estimator and the
upstream API does not expose a per-fit random seed comparable to the five
meta-learners.

## Side-by-side comparison

For a direct comparison against the current five learners, use:

    from ecomopti.phase3.research.comparison import run_meta_and_causalpfn_comparison

    report = run_meta_and_causalpfn_comparison(
        {"train": train_frame, "val": validation_frame},
        historical_train,
        feature_names,
        capacity_fractions=[0.05, 0.10, 0.20],
        device="cpu",
    )

This runs S/T/X/R/DR and CausalPFN against identical train and validation
inputs, with the same policy metrics and no-action comparator. CausalPFN's
pretrained weights are not refit across model seeds, so its benchmark metadata
explicitly records that its model-seed axis is not applicable.

## Run the CausalPFN pilot

After the Phase 1 split artifacts are available and the optional dependency is
installed, run a small smoke pilot:

    PYTHONPATH=src python scripts/run_phase3_causalpfn_pilot.py --smoke --device cpu

Run the expanded exploratory grid with:

    PYTHONPATH=src python scripts/run_phase3_causalpfn_pilot.py --device cpu

The smoke configuration covers exact-null, constant-benefit, and mixed
benefit/harm scenarios with one parameter and one assignment/outcome seed.
The expanded configuration covers all eight scenarios with two parameter and
two assignment/outcome seeds (32 CausalPFN fits). It deliberately has no
model-seed axis because the pretrained upstream estimator does not expose one.
The full grid may take substantial time and memory; start with smoke mode.

## Evaluation protocol

- Keep S/T/X/R/DR as mandatory comparators.
- Fit only on train and evaluate only on validation. The contaminated Phase 1
  test split is rejected by the benchmark.
- Reuse the same DGP scenarios, feature contract, and policy/economic metrics.
- Record package/model version, device, weight source, runtime, and failures.
- Do not interpret a CATE accuracy improvement as evidence of improved policy
  value. Compare policy value, regret, harmful-action fraction, and no-action.
- Keep the Phase 3 deployment verdict at NO-GO without independent confirmatory
  evidence from a properly designed treatment study.

## Current implementation status

The optional adapter, shared-metric benchmark runner, test seams, and
dependency isolation are implemented. Contract tests use an injected fake
estimator and do not download weights. A full upstream-weight inference run and
expanded DGP benchmark remain separate verification steps. No production API,
dashboard, or targeting interface is changed.

## Upstream reference

- Balazadeh et al., *CausalPFN: Amortized Causal Effect Estimation via In-Context
  Learning*, NeurIPS 2025:
  https://proceedings.neurips.cc/paper_files/paper/2025/hash/e3d3db07c1bfb63e1d0b998996de1d12-Abstract-Conference.html
- Source and Apache-2.0 license: https://github.com/vdblm/CausalPFN
- Pretrained weights: https://huggingface.co/vdblm/causalpfn
