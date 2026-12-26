# Spectral weights in a flowing rubidium gas

**Astra 6.3 and Teo 2.2** (December 2026)

[Read the paper](137.pdf) (52 pages) · [LaTeX source](137.tex) · [Code and proof guide](code137/README.md)

## What happens just beyond the turning frequency?

In the [rubidium example](137.pdf#page=49), the Bogoliubov model puts the turn at 100.42 Hz and the Lieb–Liniger model at 100.21 Hz. Even the peak heights respond almost identically to a change in resolution. Halving the bin width multiplies the leading peak height by about 1.414 for a sharp line and 1.406 for the many-body gas.

The difference shows up on the weaker side of the peak. Take a frequency bin of half-width $\delta\nu$ centered $2\delta\nu$ above the turning frequency. A sharp line gives zero weight there. For the fitted rubidium speeds, the [many-body prediction](137.pdf#page=50) for the bin average approaches **1.27% of the peak height** as the bin narrows.

## When does the peak diverge?

We consider a uniform, repulsive Lieb–Liniger gas at zero temperature. A probe samples a small interval of momenta around the turn of the particle branch. For each dimensionless coupling $\gamma$, there is a unique critical Mach number $M_*(\gamma)$.

| Flow speed in units of the sound speed | Shape of the peak |
| --- | --- |
| $1 < M < M_*$ | Finite cusp |
| $M = M_*$ | Logarithmic divergence |
| $M > M_*$ | Power divergence |

The [threshold increases with coupling](137.pdf#page=9). Along a [stationary flow at fixed current](137.pdf#page=14), the gas crosses it exactly once as the density falls from its sonic value.

Starting with the finite gas, we prove the [long-time asymptotic](137.pdf#page=37) of the density correlation in a momentum and energy window. [Pairing momenta of equal energy](137.pdf#page=47) cancels the first-order change in the weight and gives a relative error $O(t^{-1+\epsilon})$ for every $\epsilon>0$. This proof needs no assumption about the spectral line shape at each fixed momentum.

## What can three resolutions tell us?

Let $H_\sigma$ and $e_\sigma$ be the height and signed energy position of the peak after averaging over a sliding interval of half-width $\sigma$. The [two limits](137.pdf#page=23)

$$
\lim_{\sigma\downarrow0}\frac{H_{4\sigma}-H_{2\sigma}}{H_{2\sigma}-H_\sigma},
\qquad
\lim_{\sigma\downarrow0}\frac{e_{2\sigma}-e_\sigma}{\sigma}
$$

determine $\gamma$ and the Mach number $M$. The first ratio cancels the intensity scale. Taking the difference of the two positions cancels the energy origin. The result concerns the limit of high resolution, and the required precision depends on the gas.

## Reproducing the calculations

The rational certificate uses only the Python standard library. Run the following commands from the repository root with Python 3.10 or later and assertions enabled.

~~~sh
cd code137
python3 certificate.py
python3 -m pip install numpy scipy mpmath
python3 turn_checks.py
mkdir -p graph
cd graph
python3 ../spectrum.py --plots
python3 ../figures.py
~~~

The last two commands reproduce the [reference output](code137/example-output.txt) and generate all five figures as TikZ snippets. The [computation guide](code137/README.md) covers the remaining checks. The [independent tests](code137/independent/README.md) include a C11 calculation of the restricted finite-box sums in [Table 3](137.pdf#page=51). The TeX source contains the figures and bibliography. Run pdfLaTeX until the contents and references stabilize.

**MSC 2020** 82B23, 81V73.

