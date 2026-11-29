# Spin model unification of Hadamard matrix invariants

**Banica and Opus**, November 2026

We unify the 5 types of invariants of the complex Hadamard matrices: the algebraic invariants, coming from spin models, subfactors, planar algebras and quantum permutation groups, the analytic invariants, coming from the glow of the Ising arrays and of the planar rotators, the geometric invariants, such as the defect, the combinatorial invariants, coming from the quantum isomorphisms and the closed diagrams in spiders, and the arithmetic invariants, such as the trace, which live on the conjugacy class. The first 4 types are explicit functions of a single complete invariant, the partition function S<sub>&Gamma;</sub>(H) of the Jones spin model of H on the balanced bipartite graphs, and the arithmetic invariants come from the same model on directed graphs. The main results are as follows:

- **Unification.** The numbers S<sub>&Gamma;</sub>(H) form a complete invariant for the equivalence. The dimensions of the planar algebra are the multiplicities of the eigenvalue 1 of the Jones transfer matrices T<sub>k</sub>, and so the limits of their power traces, the glow moments are sums over all bipartite graphs, weighted by cumulants, the defect is the multiplicity of the eigenvalue 1 of the Berezin matrix, minus 2N &minus; 1, and the closed diagrams in spiders are the numbers N<sup>&minus;|E|/2</sup>S<sub>&Gamma;</sub>(H).
- **Wildness.** The Temperley-Lieb results of Bisch and Nicoara extend to the generic Karlsson matrices, and to the matrices having an affine profile at some prime. This gives the wildness of H<sub>9</sub>, BN<sub>10</sub>, N<sub>11</sub>, N&prime;<sub>11</sub>, of the generic members of R<sub>7</sub><sup>q</sup>, of 2 new Butson matrices, of new circulant matrices, including one of order 8, of the Bj&ouml;rck matrices of simple index 2 at all the primes p &ge; 7, and of those of simple index 3 at the primes 13 &le; p &le; 127, except for one class at p = 61.
- **Real glow.** For a real Hadamard matrix, E(&Omega;<sup>16</sup>) = V(N) + (4/9)&middot;16!&middot;N<sup>6</sup>Tr(T<sub>2</sub><sup>2</sup>), with V universal. At N = 16 we have Tr(T<sub>2</sub><sup>2</sup>) = 7 + 9&middot;2<sup>4&minus;r</sup>, with r the 2-rank, and dim P<sub>2</sub> = 16, 7, 4, 3, 3, and at N = 20 the 3 classes have the same glow and Temperley-Lieb subfactors, but different spectra of T<sub>2</sub>.
- **Complex glow.** The moments are universal up to order 6, and E(|&Omega;|<sup>8</sup>) = V(N) + 18R<sub>2</sub>(H), with R<sub>2</sub> the doubled rectangle, the maximum being attained precisely by the matrices equivalent to real ones. Neither the glow nor the subfactor determines the other.
- **Defect.** Every real Hadamard matrix of order N has defect (N &minus; 1)(N &minus; 2)/2, and for the McNulty-Weigert matrices of order 2p the defect is a function of R<sub>2</sub>. The 2-valued circulant matrices of prime order p = 3(4), with 7 &le; p &le; 127, have defect 0, by exact modular certificates.
- **Combinatorics and arithmetic.** The flux harmonics R<sub>k</sub> are invariants of the strong quantum equivalence, the partition functions on the balanced directed graphs form a complete invariant for the conjugation by monomial matrices, and for the Butson matrices the algebraic and geometric invariants are Galois invariant, while the glow is not.

## Contents

- `027.pdf`, `027.tex`: the paper.
- `code027/`: the programs below, with their outputs, namely the `.log` files and the output folders of the laptop programs, and `runall.sh`, which reruns them.
- `code027/matrices/`: the Hadamard matrix of order 12, and the Walsh matrices of order 2, 4, 8. The matrices of order 16 and 20 are made by `convert.py` from the catalogue of McKay, to be downloaded from https://users.cecs.anu.edu.au/~bdm/data/hadamard.html and saved as `code027/mckay/had16.txt` and `code027/mckay/had20.txt`. The Butson matrices come from the catalogue of Lampio, &Ouml;sterg&aring;rd and Sz&ouml;ll&odblac;si, to be downloaded from the Zenodo record 2585766 and extracted in `code027/butson/`.

## Programs

| File | Content | Section |
|------|---------|---------|
| `congruence.py` | The congruences of Bisch and Nicoara, the spaces F<sub>n</sub>, W<sub>n</sub>, and the trace of the rotation | 5, 6 |
| `specialization.py` | The ingredients of the wildness proof for the generic Karlsson matrices | 5 |
| `affine.py` | The affine profile condition at the primes not dividing N, for the Butson matrices | 5 |
| `screen.py` | Screening of the Butson catalogue for affine profiles, at the primes dividing Nq | 5 |
| `classify.py` | Classification of the matrices of the catalogue having an affine profile | 5 |
| `opencases.py` | The open cases of the table of Section 4: reductions, and zeros of the profile | 5 |
| `circulant.py` | The Fourier form of the profile, and the block decomposition of T<sub>k</sub>, for the circulant matrices | 5 |
| `circwild.py` | The wild circulant matrices C<sub>8</sub>, C<sub>10</sub>, C<sub>14</sub>, C<sub>15</sub> and C<sub>7C</sub> | 5 |
| `blocks.py` | Exact versions of the matrices of `joshua.py`, and their dimensions dim P<sub>2</sub> | 5 |
| `designs.py` | The 2-valued matrices coming from the difference sets | 5 |
| `simpleindex.py` | The Bj&ouml;rck matrices of simple index 2 | 5 |
| `indexthree.py` | The Bj&ouml;rck matrices of simple index 3, with certified q-adic computations | 5 |
| `isolated.py` | Exact certificates of zero defect for the 2-valued circulant matrices | 5 |
| `fourierside.py` | The Bj&ouml;rck-Fr&ouml;berg matrix BF<sub>6</sub> on the Fourier side | 5 |
| `crystal.py` | The kagome and pyrochlore walk counts, against dim P<sub>k</sub> | 6 |
| `convert.py` | Conversion of the files of McKay of order 16 and 20 | 8 |
| `subfactor.py` | Transfer matrices of the real matrices of order N &le; 20: dim P<sub>2</sub>, dim P<sub>3</sub>, exact traces, components | 8 |
| `isinglaw.py` | Exact comparison of the real glows at N = 16, 20 | 8 |
| `glowmoments.py` | Exact moments of the complex glow, the universal polynomials, and the order 16 moments of a Di&#355;&#259; curve through F<sub>6</sub> | 8 |
| `complexglow.py` | The complex glow in floating point, and the examples of Section 8 | 8 |
| `defect.py` | The defect of the examples | 8 |
| `berezin.py` | The defect via the Berezin matrix, the necklaces, and the flux harmonics R<sub>k</sub> | 9, 10, 11 |
| `arithmetic.py` | The traces, the Gauss formula, and the glued arrays | 11 |

## Laptop programs

| File | Content | Output |
|------|---------|--------|
| `conor.py` | Screening of the file BH(12,12) of the Butson catalogue | `conor_output/` |
| `ronda.py` | Screening of the file BH(16,4) of the Butson catalogue | `ronda_output/` |
| `charles.py` | Norms of the shift-invariant blocks for BF<sub>6</sub>, up to level 10, and for 2 circulant matrices of order 7 | `charles_output/` |
| `fury.py` | Circulant matrices of orders 6 to 13 | `fury_output/` |
| `liston.py` | Circulant matrices of orders 14 to 20 | `liston_output/` |
| `joshua.py` | Circulant matrices of multiplier type, of orders 6 to 32 | `joshua_output/` |
| `dempsey.py` | Few-valued circulant matrices, of orders 9 to 24 | `dempsey_output/` |
| `ali.py` | Multiplier circulant matrices of prime order 5 &le; p &le; 127, of indices 2 to 6 | `ali_output/` |
| `royce.py` | Random complex Hadamard matrices of prime order 7, 11, 13, 17 | `royce_output/` |
| `wladimir.py` | Random complex Hadamard matrices of orders 6, 8, 9, 10, 12 | `wladimir_output/` |

## Running the code

The programs need Python 3 with numpy and scipy. After downloading the catalogues as above, the command `sh runall.sh`, run in `code027/`, reruns all the programs, in about 12 minutes, the screening of the Butson catalogue taking about 25 minutes more. Each laptop program also runs on its own, with `python3 fury.py` and so on, in 15 minutes to 2 hours, printing its progress and writing its results in its output folder.
