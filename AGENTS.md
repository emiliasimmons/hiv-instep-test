HIV-INSTEP: agent-based HIV + STI transmission model built on `stisim`.

## Commands
- **Test all**: `pytest`
- **Test one**: `pytest tests/test_hiv_core.py::test_sim_builds_and_runs`

## Testing
Tests run actual simulations (slow). Use small populations in new tests:
```python
pars = sim_pars(sim=dict(n_agents=500, dur=1))
```
Tests double as scripts: `python tests/test_hiv_core.py`

## Architecture pointers
- Project goals and key questions: `concept_note.md`
- Deferred work and open design questions: `TODO.md`
- Simulation builder and all custom modules: `hiv_core.py`
- Experiment definitions and entry point: `basic.py`
- Reference code (read-only): `~/Projects/{starsim,stisim,enroute,parsimmon}`

## Boundaries
- **Never** run the simulation (`python basic.py`) unless the user specifically asks -> answer questions from code reading instead.
- **Never** edit sibling reference projects (`~/Projects/{starsim,stisim,enroute,parsimmon}`) -> read them for API patterns.
- **Ask first**: new runtime dependencies, changes to `sim_pars()` defaults, changes to intervention ordering.

## Design principles
- **Trackers gather, plots compute.** Analyzers/trackers record raw events and state — never pre-filter, window, decompose, or compute derived quantities for a specific plot. All windowing, aggregation, and decomposition belongs in `plotlib.py`, parameterized by the plot function.

## Gotchas
- No `pyproject.toml`; deps managed ad-hoc via `uv pip install`. `parsimmon` and `enroute` are unpublished local packages from sibling dirs.
- Intervention order in `setup_sim()` matters: condoms -> testing -> treatment -> diagnosis tracking -> PrEP -> HIV test -> ART.
- `data/` and `plots/` are gitignored output directories, not source.
