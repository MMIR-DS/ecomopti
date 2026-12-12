import pytest

from ecomopti.phase3 import build, generate_semi_synthetic


def test_legacy_phase3_build_entrypoint_is_quarantined():
    with pytest.raises(RuntimeError, match="quarantined"):
        build.main()


def test_legacy_phase3_generator_entrypoint_is_quarantined():
    with pytest.raises(RuntimeError, match="quarantined"):
        generate_semi_synthetic.main()


def test_legacy_generator_documents_relative_not_absolute_effect():
    documentation = generate_semi_synthetic.generate_treatment_effects.__doc__
    assert "relative churn reduction" in documentation
    assert "p1-p0" in documentation
