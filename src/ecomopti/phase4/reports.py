"""Phase 4 report writer for synthetic engineering simulations."""
import json
from pathlib import Path
from .config import REPORTS_DIR


def save_report(report, split):
    if report.get("decision_grade") is not False:
        raise ValueError("Phase 4 reports must explicitly mark decision_grade=false")
    if report.get("value_unit") != "synthetic_value_unit":
        raise ValueError("Phase 4 report must use synthetic_value_unit")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "economic_optimization_{}.json".format(split)
    markdown_path = REPORTS_DIR / "economic_optimization_{}.md".format(split)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write("# Phase 4 synthetic economic simulation\n\n")
        handle.write("- Decision grade: **No**\n")
        handle.write("- Value unit: **synthetic_value_unit**\n")
        handle.write("- Phase 3 policy status: **NO-GO**\n")
        handle.write("- Solver results and assumptions are detailed in the JSON report.\n")
    return json_path, markdown_path


def generate_optimization_report(*args, **kwargs):
    raise RuntimeError(
        "Legacy CLV/ROI report generation is disabled. Use engine.run_phase4."
    )


def generate_segment_deep_dive(*args, **kwargs):
    raise RuntimeError(
        "Legacy segment report is disabled until rebuilt from canonical synthetic economics."
    )


def export_selection_for_crm(*args, **kwargs):
    raise RuntimeError(
        "CRM export is disabled while Phase 3 policy remains NO-GO."
    )
