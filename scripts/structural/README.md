# Structural analysis (project S, pass 1)

Design: `docs/projects/S_structural/design.md` · plan: `docs/projects/S_structural/plan.md`.

```
cd scripts/structural
uv run pytest                        # tests
uv run python -m lyskamm_s.report    # run the analysis, write report tables/figures
```
Internal units are SI (m, kg, N, Pa, s). Every input in `lyskamm_s/inputs.py` carries its source and confidence.
