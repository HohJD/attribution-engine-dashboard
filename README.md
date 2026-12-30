# Attribution Engine

A Python library and CLI for private-equity portfolio value-creation attribution.

Given the monthly financial history of a PE-backed company (the "treated" portco),
a pool of comparable public or private companies (the "donors"), and an
intervention date (e.g. acquisition or a specific operational initiative), the
tool decomposes post-intervention EBITDA growth into:

1. **Market beta** — what would have happened because of broad market moves.
2. **Sector effect** — the component explained by the treated company's sector.
3. **Company-specific alpha** — the estimated treatment effect attributable to the
   intervention.

The core methods are **synthetic control** (primary) and **interrupted time
series** (fallback when the donor pool is thin).

[Dashboard setup](HOSTING.md) · [Streamlit entry point](dashboard.py) · [Validation tests](tests/test_validation.py)

## Quickstart

Install the package and development dependencies.

```bash
# With uv
uv venv
uv pip install -e ".[dev]"

# Or with pip in a virtual environment
pip install -e ".[dev]"
```

Generate a synthetic panel and run the full pipeline.

```bash
attribution generate --seed 42 --out panel.csv
treated=$(python -c 'import json; print(json.load(open("panel.truth.json"))["treated_id"])')
attribution run panel.csv --treated "$treated" --treatment-month 61
```

Outputs are written to `./output/`:

- `result.json` — full JSON result.
- `treated_vs_synthetic.png` — treated vs synthetic counterfactual.
- `placebo_spaghetti.png` — donor spaghetti plot.
- `decomposition.png` — market / sector / alpha / unexplained bar chart.

## Worked example

```python
from attribution.generator import EffectShape, GeneratorConfig, generate_panel
from attribution.estimators.selector import select_method
from attribution.estimators.synth import fit_synthetic_control
from attribution.decomposition import decompose
from attribution.refutation import run_refutation

# Generate a synthetic panel with a known +10% step effect at month 49
panel, truth = generate_panel(
    seed=42,
    config=GeneratorConfig(
        n_companies=30,
        n_months=72,
        treatment_month=49,
        effect_shape=EffectShape.STEP,
        effect_size=0.10,
    ),
)

method = select_method(panel, truth["treated_id"], truth["treatment_month"])
print(method.method, method.reason)

# Run the chosen estimator
if method.method == "synthetic_control":
    result = fit_synthetic_control(panel, truth["treated_id"], truth["treatment_month"])
else:
    from attribution.estimators.its import fit_its
    result = fit_its(panel, truth["treated_id"], truth["treatment_month"])

effect = result.effect
post = effect.index >= truth["treatment_month"]
print("Total effect:", effect[post].sum())

# Decompose growth
decomp = decompose(panel, truth["treated_id"], truth["treatment_month"], effect)
print(decomp.to_table())

# Refutation tests
refutation = run_refutation(panel, truth["treated_id"], truth["treatment_month"], method)
print("Pseudo p-value:", refutation.placebo_pseudo_pvalue)
```

## Methodology

### Synthetic control

Synthetic control constructs a weighted combination of donor companies that best
matches the treated company *before* the intervention. The weights are
non-negative and sum to one, so the counterfactual is an interpretable
"synthetic twin" of the portco. The treatment effect in each post-intervention
month is the gap between the treated company and its synthetic twin.

This method is preferred when the donor pool is deep (at least 8 usable donors)
and the pre-treatment period is long (at least 24 months). With enough donors,
we can match the portco's pre-trend, margin, and revenue growth, which makes the
counterfactual more credible.

### Interrupted time series (ITS)

When the donor pool is too thin for synthetic control, we fall back to an
interrupted time series model. ITS models the treated company's own history as a
trend with a potential level shift and trend change at the intervention date. We
use Newey-West standard errors to account for autocorrelation. Optionally, a
market or sector index can be added as a covariate.

### Method choice

The selector is rule-based:

- **Synthetic control** when donors >= 8 and pre-intervention months >= 24.
- **ITS** otherwise.

The chosen method and the reason are always reported in the output.

## Development

Run the tests with:

```bash
pytest
```

Lint with:

```bash
ruff check src tests
```

## Project status

This dashboard is experimental. The choice of comparable companies matters.
Run `pytest -s tests/test_validation.py` to see the error and placebo p-value
for each reference seed. Both scenarios use 25 companies, 72 months and a
10% increase in EBITDA from month 49. The benchmark is the sum of the actual
monthly increases, measured against the simulated untreated path.

| Scenario | Result on seeds 0–4 | Interpretation |
| --- | --- | --- |
| Comparable companies (`matched_peers=True`) | 5/5 within 30% of the injected amount with placebo p ≤ 0.10 | Companies share a trend and have independent temporary shocks. At least four seeds must meet both thresholds. |
| Independent drift (default) | 0/5 meet both thresholds | Different growth paths can swamp the intervention. The stress check reports recovery and verifies that injecting an effect leaves pre-treatment weights and the estimated baseline unchanged. |

The second check can pass even when absolute recovery is poor. The controlled
result does not establish accuracy on a real company. Inspect the fit and
placebo results before interpreting an estimate. The simulator keeps the
fractional effects in `true_effect` and the amounts in `true_effect_ebitda`.
Neither series is provided to the estimator.
