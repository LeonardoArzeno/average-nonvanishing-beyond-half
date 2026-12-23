# Unconditional Average Non-Vanishing Beyond 50% for Dirichlet $L$-Functions at the Central Point

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25574550.svg)](https://doi.org/10.5281/zenodo.25574550)

**Author:** Leonardo Arzeno ([ORCID: 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Date:** December 23, 2026  
**Zenodo:** [10.5281/zenodo.25574550](https://doi.org/10.5281/zenodo.25574550) (v1.0.0)  
**MSC 2020:** Primary 11M06, 11M20; Secondary 11L05, 11N36

## Main Unconditional Results

Closing the open problem left by the retraction of Pratt's balanced three-piece argument (`arXiv:1804.01445v2`; cf. Čech–Matomäki *GAFA* 2025 `arXiv:2501.12526` and Basak `arXiv:2409.12474v2`), we prove **unconditionally** (with no GRH, no RH, and—for our main theorem—no Deshouillers–Iwaniec spectral estimates) that strictly more than $50\%$ of central values $L(\frac12, \chi)$ do not vanish on average over primitive Dirichlet characters $\chi \pmod q$ ($q \asymp Q$), separately for each parity $j \in \{0, 1\}$:

- **Theorem 1.1 (Unconditional $> 50.022\%$ via Asymmetric Two-Piece Mollifier $M_1 + \psi_{\mathrm{B}}$):**
  For each parity $j \in \{0, 1\}$ and any fixed $\varepsilon > 0$,
  $$\kappa_{\mathrm{avg}}(Q; j) \;\ge\; \frac{4836810986875593}{9669233769577057} - \varepsilon \;=\; 0.5002269158\ldots - \varepsilon \;>\; 50.022\%$$
  (and $> 0.5002199 - o(1)$ at the explicit fixed-slack pair $(\theta_1, \theta_2) = (\frac{999999}{1000000}, \frac{9}{50})$).
  For linear polynomials $P_1, P_2$ at $(\theta_1, \theta_2) = (1 - \rho, \delta_0)$ ($0 < \delta_0 < \frac{2}{11}$), we obtain the exact closed-form lower bound
  $$\kappa_{\mathrm{avg}}(Q; j) \;\ge\; \frac{1}{2} + \frac{\delta_0^3}{36 - 15\delta_0 + 12\delta_0^2 - 2\delta_0^3} - O(\rho) - o(1),$$
  giving $\frac{11697}{23390} \approx 0.5000855$ at $\delta_0 = \frac17$ (elementary tail), $\frac{1827}{3653} \approx 0.5001369$ at $\delta_0 = \frac16$, and $\frac{22407}{44798} \approx 0.5001786$ at $\delta_0 = \frac{2}{11}$ (and $\frac{747273258743}{1493948933134} \approx 0.5002000016$ with quadratic $P_1, P_2$).

- **Theorem 1.2 (Asymmetric Asymptotic Large Sieve for $\Psi_{M_1, N}$):**
  Evaluates $\Psi_{M_1, N}^{(j)}$ asymptotically for $\theta_1 \in (\frac12, 1)$ and $\delta_0 = \theta_1 + \theta_3 - 1 < \frac{2}{11}$ (even though $X_A = Q^{1+\delta_0}$ exceeds $Q$!), by splitting $M_1$ smoothly at $r_1 = Q^{1/2}$ and $l_1$ at $L_0 = Q^{1-\delta_0-3\varepsilon}$: the extreme tail $l_1 \ge L_0$ has identically vanishing zero frequency $h_1 = 0$ under primitive-character Poisson summation and is bounded via multiplicative-character orthogonality, reciprocity, and Weil's bound; the bulk $l_1 \le 2L_0$ satisfies $m \ll Q^2 C^{-2}$ and closes via the Conrey–Iwaniec–Soundararajan asymptotic large sieve.

- **Theorem 1.3 (Unbalanced Seven-Channel Fock-Space MIMO Variant at $(\frac34, \frac14, \frac38)$):**
  Realizes on average over $q \asymp Q$ the unbalanced prediction of Čech–Matomäki (`arXiv:2501.12526`, §10), yielding the exact rational staircase from $\frac12$ through $\frac{267739}{535463} \approx 0.5000140$ (3 channels) to
  $$\frac{54579579080509666395719984205011834169}{109152182321745288403893620668520616253} - \varepsilon \;\approx\; 0.50003195 - \varepsilon \quad\text{(7 channels)}.$$

## Repository Contents

- `paper/average_nonvanishing_beyond_half.tex` & `.pdf` — Complete self-contained manuscript.
- `scripts/verify_average_nonvanishing_beyond_half.py` & `_output.txt` — Independent Python/SymPy + finite-$Q$ verification suite (`PY_EXIT=0`).
- `lean/AverageNonvanishingBeyondHalf.lean` & `_compile.log` — Lean 4 + Mathlib formal certification (`LEAN_EXIT=0`, 7 theorems, zero `sorry`, zero warnings, standard axioms only) of the algebraic identities, all analytic exponent inequalities, and exact rational Cauchy–Schwarz certificates.

## Reproduction

```bash
python scripts/verify_average_nonvanishing_beyond_half.py
pdflatex -interaction=nonstopmode paper/average_nonvanishing_beyond_half.tex
lake env lean lean/AverageNonvanishingBeyondHalf.lean
```
