"""Validation tests against the ground-truth generator.

These tests assert that the estimator recovers known treatment effects and
behaves sensibly under null, backdating, and noisy settings.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from attribution.estimators.selector import select_method
from attribution.estimators.synth import fit_synthetic_control
from attribution.generator import EffectShape, GeneratorConfig, generate_panel
from attribution.refutation import in_space_placebo, run_refutation

if TYPE_CHECKING:
    import pandas as pd


def _estimate_total_effect(
    panel: pd.DataFrame, treated_id: str, treatment_month: int
) -> tuple[float, float]:
    """Return total effect and placebo pseudo p-value using synthetic control."""
    result = fit_synthetic_control(panel, treated_id, treatment_month)
    post = result.effect.index >= treatment_month
    total_effect = float(result.effect[post].sum())

    refutation = run_refutation(
        panel, treated_id, treatment_month, select_method(panel, treated_id, treatment_month)
    )
    return total_effect, refutation.placebo_pseudo_pvalue


def _step_config() -> GeneratorConfig:
    return GeneratorConfig(
        n_companies=25,
        n_months=72,
        treatment_month=49,
        effect_shape=EffectShape.STEP,
        effect_size=0.10,
        noise_scale=1.0,
    )


def test_recovery_step_effect() -> None:
    """Check recovery when the donors share the untreated trend."""
    config = replace(_step_config(), matched_peers=True)
    successes = 0
    for seed in range(5):
        panel, truth = generate_panel(seed=seed, config=config)
        effect, pvalue = _estimate_total_effect(panel, truth["treated_id"], config.treatment_month)
        # A step scales each month's untreated EBITDA, not the historic mean.
        actual = sum(truth["true_effect_ebitda"])
        error = abs(effect - actual) / abs(actual)
        print(f"matched seed={seed} relative_error={error:.3f} p={pvalue:.3f}")
        if error <= 0.30 and pvalue <= 0.1:
            successes += 1

    assert successes >= 4, f"Recovery test passed {successes}/5 seeds"


@pytest.mark.parametrize("seed", range(5))
def test_divergent_paths_stress(seed: int) -> None:
    """Track recovery under independent drift and detect post-treatment leakage."""
    config = _step_config()
    panel, truth = generate_panel(seed=seed, config=config)
    untreated, _ = generate_panel(seed=seed, config=replace(config, effect_size=0.0))
    treated_id = truth["treated_id"]
    start = config.treatment_month
    fitted = fit_synthetic_control(panel, treated_id, start)
    baseline = fit_synthetic_control(untreated, treated_id, start)

    # The only change between the two runs is the intervention. Even with
    # poor absolute fit, it must not change weights or the estimated baseline.
    actual = np.asarray(truth["true_effect_ebitda"])
    np.testing.assert_allclose(actual[: start - 1], 0.0)
    np.testing.assert_allclose(
        actual[start - 1 :], baseline.treated.loc[start:] * config.effect_size
    )
    np.testing.assert_allclose(fitted.weights, baseline.weights, atol=1e-9)
    np.testing.assert_allclose(fitted.effect - baseline.effect, actual, atol=1e-9)

    pvalue, placebos = in_space_placebo(panel, treated_id, start)
    assert len(placebos) == config.n_companies - 1
    assert 0 < pvalue <= 1
    estimate = fitted.effect.loc[start:].sum()
    error = abs(estimate - actual.sum()) / abs(actual.sum())
    print(f"divergent seed={seed} relative_error={error:.3f} p={pvalue:.3f}")


@pytest.mark.parametrize("matched_peers", [False, True])
def test_null_calibration(matched_peers: bool) -> None:
    """Null calibration: no true effect should rarely be flagged."""
    non_significant = 0
    n_seeds = 5
    effects = []
    for seed in range(n_seeds):
        panel, truth = generate_panel(
            seed=seed + 100,
            config=GeneratorConfig(
                n_companies=25,
                n_months=72,
                treatment_month=49,
                effect_shape=EffectShape.STEP,
                effect_size=0.0,
                matched_peers=matched_peers,
                noise_scale=1.0,
            ),
        )
        total_effect, pvalue = _estimate_total_effect(
            panel, truth["treated_id"], truth["treatment_month"]
        )
        effects.append(total_effect)
        if pvalue > 0.1:
            non_significant += 1

    assert non_significant >= 4, (
        f"Only {non_significant}/5 null seeds were non-significant; effects: {effects}"
    )


def test_backdating_sanity() -> None:
    """Backdating placebo should not find a significant effect at the fake date."""
    panel, truth = generate_panel(
        seed=200,
        config=GeneratorConfig(
            n_companies=25,
            n_months=72,
            treatment_month=49,
            effect_shape=EffectShape.STEP,
            effect_size=0.10,
        ),
    )
    method = select_method(panel, truth["treated_id"], truth["treatment_month"])
    refutation = run_refutation(panel, truth["treated_id"], truth["treatment_month"], method)

    assert refutation.backdating_pseudo_pvalue is not None
    assert refutation.backdating_pseudo_pvalue > 0.1, "Backdating should not be flagged significant"
    assert abs(refutation.backdating_effect) < 0.5 * 25, "Backdated effect should be small"


def test_selector_behaviour() -> None:
    """Selector chooses ITS with few donors and SC with many donors + long pre-period."""
    panel_few, truth_few = generate_panel(
        seed=300,
        config=GeneratorConfig(n_companies=6, n_months=60, treatment_month=37),
    )
    sel_few = select_method(panel_few, truth_few["treated_id"], truth_few["treatment_month"])
    assert sel_few.method == "its"

    panel_many, truth_many = generate_panel(
        seed=301,
        config=GeneratorConfig(n_companies=25, n_months=60, treatment_month=37),
    )
    sel_many = select_method(panel_many, truth_many["treated_id"], truth_many["treatment_month"])
    assert sel_many.method == "synthetic_control"


def test_poor_fit_honesty() -> None:
    """With extreme noise the report flags unreliability."""
    panel, truth = generate_panel(
        seed=400,
        config=GeneratorConfig(
            n_companies=25,
            n_months=72,
            treatment_month=49,
            effect_shape=EffectShape.STEP,
            effect_size=0.10,
            noise_scale=5.0,
        ),
    )
    refutation = run_refutation(
        panel,
        truth["treated_id"],
        truth["treatment_month"],
        select_method(panel, truth["treated_id"], truth["treatment_month"]),
    )
    assert refutation.reliability_flag in {"weak", "unreliable"}
