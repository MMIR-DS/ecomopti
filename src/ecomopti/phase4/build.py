"""Phase 4 CLI and workflow entry point.

This workflow accepts only an explicit, ID-keyed six-month synthetic p0/p1
artifact. It does not consume legacy Phase 3 uplift arrays while Phase 3 is
scientifically NO-GO.
"""
import argparse
import logging

from .engine import run_phase4

logger = logging.getLogger("phase4.build")


def run_optimization_workflow(
    split: str = "val",
    model_hint: str = None,
    budget: float = None,
    run_sweep: bool = False,
    run_scenarios: bool = False,
    run_comparison: bool = False,
    prediction_artifact: str = None,
    margin_rate: float = None,
    max_customers: int = None,
    report_dir: str = None,
    selection_dir: str = None,
):
    """Run the approved synthetic economic workflow.

    Legacy model, sweep and scenario options are rejected rather than silently
    ignored; a model hint cannot substitute for a p0/p1 artifact.
    """
    if model_hint is not None:
        raise ValueError("model_hint is not accepted while Phase 3 remains NO-GO")
    if run_sweep or run_scenarios or run_comparison:
        raise ValueError("legacy sweep/scenario flags are disabled until separately specified")
    if not prediction_artifact:
        raise ValueError(
            "Phase 4 requires --predictions-artifact with explicit ID-keyed "
            "six-month p0/p1 values. Legacy Phase 3 uplift files are not accepted."
        )
    if margin_rate is None:
        raise ValueError("--margin-rate is required; no margin assumption is inferred")
    if budget is None:
        raise ValueError("--budget is required; no implicit business budget is assumed")
    return run_phase4(
        prediction_artifact=prediction_artifact,
        split=split,
        budget=budget,
        margin_rate=margin_rate,
        max_customers=max_customers,
        report_dir=report_dir,
        selection_dir=selection_dir,
    )


def main():
    parser = argparse.ArgumentParser(description="Phase 4 synthetic economic optimization")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--predictions-artifact", required=True)
    parser.add_argument("--margin-rate", type=float, required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--max-customers", type=int, default=None)
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--selection-dir", default=None)
    args = parser.parse_args()
    report = run_optimization_workflow(
        split=args.split,
        prediction_artifact=args.predictions_artifact,
        margin_rate=args.margin_rate,
        budget=args.budget,
        max_customers=args.max_customers,
        report_dir=args.report_dir,
        selection_dir=args.selection_dir,
    )
    logger.info("Phase 4 simulation completed; decision_grade=%s", report["decision_grade"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
