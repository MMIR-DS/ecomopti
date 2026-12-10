"""Legacy Phase 4 plots are disabled.

The previous charts labeled synthetic proxy values as profit, ROI, and realized
campaign value. Reintroduce visualizations only after they use the canonical
six-month synthetic contract and explicitly label all value units.
"""


def __getattr__(name):
    raise RuntimeError(
        "Legacy Phase 4 plot {!r} is disabled; rebuild it using synthetic_value_unit "
        "and the canonical p0/p1 economic fields.".format(name)
    )
