"""Phase 4 loader compatibility facade.

Legacy Phase 2 CLV / Phase 3 uplift positional loading is intentionally disabled.
Use the explicit, ID-keyed known-synthetic-truth contract in engine.py.
"""
from .engine import Phase4Error, load_economic_population


DataLoadingError = Phase4Error


def load_data_for_optimization(
    split: str = "val",
    model_hint: str = None,
    prediction_artifact: str = None,
    margin_rate: float = None,
):
    if not prediction_artifact:
        raise DataLoadingError(
            "Legacy Phase 3 uplift loading is disabled. Supply prediction_artifact "
            "and margin_rate to load_economic_population."
        )
    if margin_rate is None:
        raise DataLoadingError("An explicit synthetic margin_rate is required.")
    return load_economic_population(prediction_artifact, split, margin_rate)


def load_phase3_uplift_with_base_churn(*args, **kwargs):
    raise DataLoadingError(
        "Legacy Phase 3 uplift arrays are not accepted: current Phase 3 policy status is NO-GO."
    )


def load_phase3_uplift_uncertainty(*args, **kwargs):
    raise DataLoadingError(
        "Uncertainty is unavailable under the current Phase 3 NO-GO boundary; no generic SE is imputed."
    )
