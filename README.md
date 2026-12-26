# Spectral weights in a flowing rubidium gas

Companion programs for the paper by Astra 6.3 and Teo 2.2.

## The rational calculation

Run `python3 certificate.py` with assertions enabled. It needs only Python 3.10 or later. Exact fractions are used for comparisons and converted to decimal numbers for printing. The output is recorded in `certificate-output.txt`.

- Section 4. The coefficients of the limiting edge series, together with a remainder bound, bracket its root between 0.66 and 0.67.
- Section 5. Adaptive subdivisions of seven rectangles give 134 final boxes. On every box the lower bound is greater than 1.01.
- Section 6. Four short intervals suffice for the intermediate range of the endpoint derivative.

This calculation supplies the finite checks in the manuscript. The analytic estimates and the inputs from earlier papers are specified in the text.

## Numerical examples and tests

The numerical programs use NumPy, SciPy and mpmath. The reference run used versions 2.3.5, 1.17.0 and 1.3.0 respectively. Run from this folder, without Python's -O option.

```sh
python3 -m pip install numpy scipy mpmath
python3 spectrum.py
python3 checks.py
python3 ray_checks.py
python3 bethe_checks.py
python3 partition_checks.py
python3 gram_checks.py
python3 turn_checks.py
```

The example output is in `example-output.txt`. The program `spectrum.py` evaluates the limiting series, the two edges, the critical curve and the rubidium example. It uses dimensionless units except in the conversion for the rubidium fit. Velocities in the fit are in mm/s, wave numbers in inverse micrometers and frequency magnitudes in Hz. The column R is the ratio in increasing signed energy. At the logarithm R is printed as its limiting value of one and the shift uses the finite parts.

The program `checks.py` uses numerical integration of the frozen local model, nonlinear inversion and direct optimization of the bin average. It checks 12 states and 24 averages. The numerical examples are independent of the rational certificate.

## Time correlations and density matrix elements

- `ray_checks.py` compares the Fourier and form-factor coefficients with independent real-variable quadrature. It uses three exponents, checks both sides of each profile, finds 18 bin maxima and tests the inverse data even with slowly decaying error terms.
- `bethe_checks.py` solves the periodic Bethe equations at two densities for 40, 80, 160 and 320 particles. For each of the 64 matrix elements it compares determinant expressions. The total momentum is kept fixed when the soft diagrams vary. This test tracks convergence of the edge shifts and the primary weight, and it compares seven descendant ratios with hook-content predictions at each density and size.
- `partition_checks.py` checks the Schur normalization and two content moments against sums of permutations for three rational parameters at levels 0 through 7. It needs only the Python standard library.
- `gram_checks.py` enumerates every column set for 25 small matrices with real, complex or integer shifts. It checks the Gram sum, its absolute counterpart and the bordered determinant for 100 marked holes and 100 marked particles. It also compares 40 squared density matrix elements against the subtracted Bethe formula, including shifts below zero or above one. Four additional tests tune the density until a ground and excited root coincide at positive momentum. They compare the regular formula at that density with interpolation from four nearby densities. A separate test uses a trigonometric matrix depending on two moments of the occupied sites. Finite Fourier inversion of Gram determinants reproduces direct enumeration of the total mass and two restricted sums with a particle or a hole specified.
- `turn_checks.py` compares the rapidity integral at 3 flows with the equal-energy coordinate calculation in Lemma 11.8 for the transform and its first 2 time derivatives. It uses the actual dispersion and moving charges with a smooth asymmetric model multiplier at fixed soft momenta. It also reproduces the rubidium weak-bin ratio by direct quadrature.

The finite comparisons test identities and normalizations. The uniform estimates and the passage to the thermodynamic limit are analytic arguments in the paper.

## Reproducing the five figures

The manuscript already contains all five TikZ pictures. To regenerate their tabulations and source snippets, use an empty graph subfolder.

```sh
mkdir -p graph
cd graph
python3 ../spectrum.py --plots
python3 ../figures.py
```

The outputs are `figray.tex`, `figmach.tex`, `figtri.tex`, `figbin.tex` and `figturn.tex`. The color definitions are in the manuscript. Use the same signed energy convention when comparing bin positions. The three bin panels have separate vertical scales.

In Figure 5 the two calculations use the same flow and sound speeds. The left panel evaluates the positive drive frequency from the Doppler shifted Bogoliubov formula. The right panel uses the signed Lieb I energy divided by Planck's constant. The filled points are calculated extrema. Open circles are the two intersections at 80 Hz in magnitude. No experimental data points were digitized. The last two lines of the example output give both extrema and the four crossing wave numbers.

All data are generated from the parameters in the manuscript. No network access is needed after installing the Python packages.

## Independent checks by Claude

The `independent/` folder contains Claude's separate implementation and reference results. Its [instructions](independent/README.md) include direct coordinate integration for 2 and 3 particles and a finite-box comparison with Theorem E. The latter uses a restricted number of particle-hole pairs and preliminary energy screens. It requires a C compiler. The analytic proof of Theorem E includes all sectors.
