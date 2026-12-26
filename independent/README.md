# Independent checks by Claude

Claude wrote these programs independently of the companion programs in the parent directory. This edition reuses the 2 endpoint solves at each quadrature grid and adds input checks, assertions and a removable value for nearly coincident roots in the C determinant. The output files preserve Claude's reference results to the displayed precision. Timing lines and an unused grid counter have been removed, and the reference to Corollary 9.6 follows the revised numbering.

## Short checks

From this directory use Python 3 with NumPy and SciPy installed. Leave assertions enabled.

```sh
python3 elements.py
python3 sections1to8.py
python3 section9_11.py
```

- `elements.py` integrates the ordered coordinate wave functions for 5 pairs of states with 2 or 3 particles. It checks the squared local density matrix elements against the subtracted determinant in `fullsum.py` to relative tolerance 1e-10. It also checks periodicity of the wave functions.
- `sections1to8.py` checks endpoint identities by finite differences, inequalities on a grid, both coupling limits, the current threshold and the two sides of the profile.
- `section9_11.py` tests the linearized energy for fixed numbers of pairs and growing clouds, the Gram sums, the partition errors of Theorem 9.3 and the level sums of Corollary 9.6.

The matching text files start with `out_`. Small rounding differences are expected, especially in finite differences and the periodicity defect.

## Finite-box comparison with Theorem E

Compile once in this directory with a C11 compiler. Avoid fast-math options that disable checks for nonfinite values. The Python program starts 2 worker processes. First try a small box to check the installation.

```sh
cc -std=c11 -O3 -o fullsum fullsum.c -lm
python3 -u fullsum.py 0.5 4 8 2 0.8 0.8
```

The following larger runs correspond in order to `out_fullsum_a.txt`, `out_fullsum_b.txt` and `out_fullsum_c.txt`. They may take several minutes or more. Counts from the 2 workers appear on standard error in either order. Add their counts in each sector. Claude's reference runs used GCC with fast-math, so the exact last digits can differ.

```sh
python3 -u fullsum.py 0.5 4 56 2 0.8 0.8
python3 -u fullsum.py 0.15 20 32 2 0.4 0.8 5
python3 -u fullsum.py 0.5 2.5 48 2 0.8 0.6
```

The arguments give Q, Mach number, box population N, maximum number of pairs, momentum half width in units of the turning momentum, energy half width and an optional time multiplier. The C worker accepts 2 to 128 particles and at most 3 pairs. Adding a third pair increases the running time considerably. The windows are one inside 35 percent of their half widths and decrease smoothly to zero at their boundaries.

### What the sum includes

The 3 reference runs retain only 1 and 2 particle-hole pairs. They use the integer range from -6N through 40N-1 and screen candidates using dressed energies before solving the finite equations. With momentum and energy half widths dp and de, the upper energy screen is u times (p_t + dp), minus B_I, plus 1.3 de. The approximate shifted energy must lie within 1.15 energy half widths of zero. These screens are numerical shortcuts. They do not prove that all states in the selected sectors have been included. For retained candidates the C worker solves the finite Bethe equations and then uses the resulting energy in the window and phase. A failed solve stops the calculation.

The `counts` columns count states with positive window factor in each sector. The `maxdE` diagnostic is the largest absolute difference between the computed energy and the linearized approximation among candidates actually processed. It gives no bound on discarded candidates.

### Reading the comparison

The first ratio compares the modulus of the sector sum with the infinite-volume leading modulus. The next 2 columns give the modulus and the phase divided by pi of the ratio to a finite-size approximation. This comparison uses the interpolated reference energy offset and the two discrete binomial factors shown in `fullsum.py`. The squared primary amplitude is extrapolated from separate boxes with populations 100, 200 and 400. No amplitude or phase is fitted to the sector sum. The final columns give the moduli of the 2-pair and 3-pair contributions divided by the modulus of the total retained signal.

Table 3 uses the 12th time sample in each run, where the integer multiplier in the time grid is 48. The reference times are 57.10, 68.13 and 206.68. The corresponding combined counts of retained states are 1,722,401, 3,936,271 and 486,745.

The comparison is meaningful only in an intermediate time range. At early times the leading asymptotic may be inaccurate, and at late times the discreteness of the box can dominate. The tables include those times too. The tests give numerical evidence for the normalization and phase, while the error estimates in the paper require the analytic argument.
