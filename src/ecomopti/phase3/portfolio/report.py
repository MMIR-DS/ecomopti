"""Human-readable and machine-readable Phase 3 portfolio reporting."""
from __future__ import annotations
import csv
import json
from pathlib import Path

def write_portfolio_report(report: dict, output_dir: str | Path) -> dict:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path, csv_path, markdown_path = (
        root / "portfolio_report.json", root / "policy_comparison.csv", root / "README.md"
    )
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    rows = []
    for scenario, learners in report["scenarios"].items():
        for learner, result in learners.items():
            for policy, metrics in result["policies"].items():
                rows.append({"scenario": scenario, "learner": learner, "policy": policy, **metrics})
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            fieldnames = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Phase 3 synthetic retention decision demonstration", "",
        "> **Synthetic portfolio exercise only.** Results are conditional on the simulator and fixed Telco covariate rows. They are not measured campaign effects, actual customer value, real ROI, or deployment recommendations.", "",
        "## Design", "",
        f"- Scenarios: {', '.join(report['scenario_names'])}.",
        f"- Evaluation cohort: illustrative synthetic validation split (n={report['validation_rows']}).",
        f"- Capacity limit: {report['capacity_fraction']:.1%}; synthetic budget: {report['budget_fraction']:.1%} of treating the full cohort.",
        "- Estimand: tau(x) = E[Y(1)-Y(0)|X=x]; negative tau means treatment reduces churn.",
        "- Historical risk comparator: ranking from a classifier trained on historical snapshot churn label E, not prospective churn probability.",
        "- S/T learners use synthetic training treatment/outcome data. Simulator truth is evaluation-only and used by the oracle.", "",
        "## Policy results", "",
        "| Scenario | Learner | Policy | Selected | Spend | Expected net value (synthetic truth) | Harmful share |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scenario']} | {row['learner']} | {row['policy']} | {row['selected_count']} | "
            f"{row['spend']:.2f} | {row['true_expected_incremental_net_value']:.2f} | {row['harmful_action_share']:.1%} |"
        )
    lines.extend([
        "", "## Interpretation limits", "",
        "- Historical churn risk is not treatment benefit.",
        "- Treatment effects, outcomes, assignment, costs, and value-at-risk are synthetic.",
        "- The uplift policy is a greedy value-per-cost heuristic, not an exact optimizer.",
        "- The synthetic oracle is an exact upper bound only within this simulator, cohort, budget, and capacity.",
        "- Exact-null false actions and associated synthetic spend are diagnostics, not a statistical false-positive rate.",
        "- Validation was previously used in exploratory work and is not a pristine confirmatory holdout; the original test split is excluded.",
        "- No Phase 3 estimate is passed into Phase 4.", "",
        "## Files", "",
        "- portfolio_report.json: full configuration, scenario summaries, and limitations.",
        "- policy_comparison.csv: one row per scenario, learner, and policy.", "",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(markdown_path)}
