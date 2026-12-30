"""Check that predictor labels correspond to the underlying financial series."""

import numpy as np

from attribution.estimators.synth import _prepare_data
from attribution.generator import generate_panel


def test_revenue_predictor_uses_donor_revenue():
    panel, truth = generate_panel(seed=42)
    treated = truth["treated_id"]
    month = truth["treatment_month"]
    baseline = _prepare_data(panel, treated, month)[5]
    changed = panel.copy()
    changed.loc[changed.company_id != treated, "ebitda"] *= 1.01 ** changed.month
    updated = _prepare_data(changed, treated, month)[5]
    np.testing.assert_allclose(baseline.loc["revenue_growth"], updated.loc["revenue_growth"])
    assert not np.allclose(baseline.loc["ebitda_growth"], updated.loc["ebitda_growth"])
