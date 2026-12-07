# cavity_fem

Lowest-order edge (Nédélec) finite elements for the time-harmonic Maxwell cavity
problem with perfectly conducting walls:

find E_h in X_h such that, for all v_h in X_h,

    ∫ μ⁻¹ (∇×E_h)·conj(∇×v_h) − ω² ε_c E_h·conj(v_h) dx = iω ∫ J_e·conj(v_h) dx,

where ε_c = ε + iσ/ω and X_h has zero circulation on every boundary edge.

## Files

- `cavity_fem.py` — mesh, assembly, solve, error norms, and the experiments:
  - a check on the unit cube with one interior edge (curl entry 4, mass entry 1/5);
  - convergence against E = (0, 0, sin(k_x x) sin(k_y y)) on a unit cube,
    a 2×1×1 box and an L-shaped prism;
  - a frequency sweep ω ∈ [3, 6] on the unit cube for several conductivities.
- `make_figures.py` — builds the convergence and resonance plots and the LaTeX table
  from `results/results.json`.
- `results/results.json` — output of the default run.

## Usage

Requires NumPy, SciPy and Matplotlib.

```
python cavity_fem.py            # writes results/results.json (cube up to m=32)
python make_figures.py results figures
```

`python cavity_fem.py --help` lists the options (mesh levels, ω, σ, skipping the sweep).
