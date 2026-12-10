# Phase 3 DGP v2 (isolated experiment)

DGP v2 is a separately versioned causal simulation and validation path. It preserves historical Phase 3 artifacts and metrics.

Prerequisite: Phase 1 train/validation/test CSVs in `data/splits/`.

Generate and evaluate:
```bash
python -m ecomopti.phase3.dgp_v2
python -m ecomopti.phase3.benchmark_v2 --seeds 30 --bootstrap-replicates 500 --random-draws 1000
```

The benchmark compares S-Learner and cross-fitted DR-Learner with risk-only, 1,000 random allocations, and oracle targeting. All economic values are explicitly synthetic.
