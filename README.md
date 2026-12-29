# Quantum Transport Through Resonant Pairs in Critical Random Hopping Strips

**Preprint DOI:** [10.5281/zenodo.25645338](https://doi.org/10.5281/zenodo.25645338)

Self-contained mathematical proofs, exact rational and arbitrary-precision (`python-flint` ARB) certifications, numerical benchmarks, and disordered-waveguide experimental protocols for **Yitzchak Shmalo, *Quantum Transport Through Resonant Pairs in Critical Random Hopping Strips* (December 2026)**.

## Contents

- `tex/main.tex` — Complete LaTeX source (7 Theorems, 1 Corollary, 2 Propositions, 6 vector PDF figures, live-verified bibliography, and linked Table of Notation).
- [`tex/main.pdf`](tex/main.pdf) — Compiled manuscript.
- `tex/figures/fig1_strip_transport_and_moments.pdf` through `fig6_paired_boundary_and_parity_probe.pdf` — Publication-grade vector figures generated directly by `code/verify_and_plot.py`.
- `code/verify_and_plot.py` — Independent verification and figure-generation script using 50-digit `python-flint` ARB arithmetic, exact `fractions.Fraction` transfer/parity audits, LAPACK QR singular-value decompositions (`gesvd`), exact spectral time integration, vectorized inward elimination, direct reflected-Brownian Monte Carlo evaluation of Theorem 7, and Kondakci-geometry photonic waveguide simulations.
- `data/verified_refs.json` — Live-verified arXiv and Crossref citation records.
- `data/verification_summary.json` — Machine-readable outputs of all certified numerical and algebraic checks.

## Main Results

1. **Coupled-strip resonant-pair transport (Theorem 1):** On infinite and finite ($N \ge 2\lambda \log^2 T$) genuinely coupled $d$-channel chiral random hopping strips satisfying the QR-frame criticality condition, coherent time-averaged transfer into the shell $[0.1\lambda\log^2 T, \lambda\log^2 T]$ has exact order $(\log T)^{-2}$, filtered $q$-th moments have order $(\log T)^{2q-2}$, and the unfiltered marginal first moment grows at least as $c\log\log T$, refuting Eq.~(2.25) of Krapivsky and Luck (`arXiv:1101.2101`).
2. **Matching unfiltered scalar moments and ballistic strip obstruction (Theorem 2, Proposition 1):** For scalar i.i.d.\ bonds with bounded Lebesgue density, the unfiltered moments satisfy $M_q(T) \asymp 1$ ($q<1$), $1+\log L$ ($q=1$), and $L^{2q-2}$ ($q>1$) where $L = \min\{\log T, |\mu|^{-1}\}$ (infinite volume) or $\min\{\log T, \sqrt{N}\}$ (open chain), while Proposition 1 exhibits a two-channel strip with a decoupled second mode whose unfiltered first moment grows linearly ($m_1(t) \ge c t$).
3. **Density-free extension to atomic and binary disorder (Theorem 3):** Using finite-prefix projective angular dispersion and truncated characteristic-polynomial exceptional-set counting, all unfiltered bounds of Theorem 2 extend unconditionally to arbitrary compactly supported nonconstant bond distributions, including binary hopping.
4. **Quenched single-sample localization contrast (Theorem 4):** Almost surely for every fixed launch in an infinite critical scalar chain, all position moments remain uniformly bounded in time and the maximal shell amplitude decays as $\sup_{t\ge 0}\max_{R\le |j-i|\le 2R}|U(t)_{ji}| = \exp[-R^{1/2+o(1)}]$.
5. **Rare-sample power-law tails and sharp LIL envelopes (Theorems 5--6):** The time-supremum moment $Y_q$ obeys $\mathbb{P}(Y_q > x) \asymp x^{-1/q}$ ($\mathbb{E}Y_q^p < \infty \iff pq < 1$), the lower attenuation envelope satisfies $\liminf \log((-\log A_R)/\sqrt{R})/\log\log R = -1/2$, and the upper envelope satisfies $\limsup (-\log A_R)/\sqrt{R\log\log R} = \sigma$ almost surely.
6. **Reflected-Brownian square-root law, open-boundary cubic jump, and inward parity bound (Theorem 7, Corollary 1, Proposition 2):** Rescaled damped shell attenuation $Z_R$ converges jointly to a reflected Brownian functional on $[0, a]$ whose cubic lower-tail coefficient obeys $C_{\mathrm{open}} > C_\infty > 0$ for every $a, \sigma > 0$ (at $a=2, \sigma=\log 2$: $0.718666$ vs.\ $0.168006$), accompanied by a simultaneous shrinking-threshold cubic limit and exact inward Parseval and adjacent-neighbor parity bounds.
7. **Disordered photonic waveguide protocols:** Quantitative predictions directly matched to the 101-waveguide femtosecond-written photonic lattice of Kondakci et al.\ (`Phys. Rev. A 94, 021804(R) (2016)`, `arXiv:1609.07543`; $4.9\;\mathrm{cm}$, $780\;\mathrm{nm}$, $C = 1.1\;\mathrm{cm}^{-1}$).

## Reproduction

```bash
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## AI-Assisted Research Disclosure

Prepared within the Math Brain program (`https://github.com/yspennstate/math-brain-public`) and the Brain framework (`https://github.com/yspennstate/brain-framework-public`). See the *Declaration of generative AI and AI-assisted technologies* section of `tex/main.tex` for full model-by-model attribution.
