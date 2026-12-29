# Exact Ternary Fast Matrix Multiplication World Records

Four verified, non-decomposable, non-commutative fast matrix multiplication bilinear schemes over exact ternary coefficients `Z_T = {-1, 0, 1}` (valid simultaneously over `Z_T`, `Z`, `Q`, `R`, `C`, and every finite field `F_p`, including `F_2`):

- **Three undefeated all-ring global world records:** `7x7x14` (rank **462**), `7x7x13` (rank **437**), and `3x7x15` (rank **234**).
- **One `Z_T / Z / F_2` world record:** `6x6x13` (rank **319**; prior rational `Q` schemes of rank `315`/`316` use even denominators `{2, 4, 8}` and are therefore invalid over `Z` and `F_2`).

![Exact Ternary FMM World Records Diagnostic](figures/diagnostic.png)

## Summary of Verified Records

All exponent values use the exact definition `omega = 3 * log(R) / log(n * m * p)`. Every scheme is strictly non-decomposable (`comps = (1, 1, 1)` across all three tensor axes) and strictly beats recursive direct-sum, Kronecker, and restriction floors over its record class.

| Format `<n,m,p>` | Record Class | New `Z_T` Rank | Prior `Q` SOTA | Prior `Z_T / Z / F_2` SOTA | Direct-Sum / Kronecker Floor | Improvement | Exact `omega` (Prior -> New) | `nnz` | Comps | Tensor Entries (0 err) | Witness File |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`7x7x14`** | **All-Ring Global WR** | **462** | 471 | 475 | 477 / 492 | **-9 vs Q, -13 vs Z_T/Z/F_2, -15 vs DS** | `2.827273 -> 2.818411` | 11,800 | `(1,1,1)` | 470,596 | [`witnesses/7x7x14_m462_ZT.json`](witnesses/7x7x14_m462_ZT.json) |
| **`7x7x13`** | **All-Ring Global WR** | **437** | 439 | 443 | 450 / 492 | **-2 vs Q, -6 vs Z_T/Z/F_2, -13 vs DS** | `2.827033 -> 2.824911` | 10,705 | `(1,1,1)` | 405,769 | [`witnesses/7x7x13_m437_ZT.json`](witnesses/7x7x13_m437_ZT.json) |
| **`3x7x15`** | **All-Ring Global WR** | **234** | 235 | 236 | 235 / 237 | **-1 vs Q & DS, -2 vs Z_T/Z/F_2** | `2.847206 -> 2.844982` | 5,100 | `(1,1,1)` | 99,225 | [`witnesses/3x7x15_m234_ZT.json`](witnesses/3x7x15_m234_ZT.json) |
| **`6x6x13`** | **`Z_T / Z / F_2` WR** | **319** | 315* | 322 | 330 (`Z_T`) / 343 | **-3 vs Z_T/Z/F_2** | `2.817556 -> 2.812989`** | 6,923 | `(1,1,1)` | 219,024 | [`witnesses/6x6x13_m319_ZT.json`](witnesses/6x6x13_m319_ZT.json) |

*\*Prior `6x6x13` rational schemes of rank `315` and `316` contain even denominators `{2, 4, 8}`, so they do not reduce modulo 2 and are invalid over `Z` and `F_2`.*
*\*\*For `6x6x13`, `omega` compares prior `Z_T / Z / F_2` rank `322` against new `Z_T` rank `319` (`Q = 315` gives `2.806832`).*

### Exact SHA-256 Checksums

Verify all four witness files via `shasum -a 256 -c SHA256SUMS`:

| File | SHA-256 |
| :--- | :--- |
| `witnesses/7x7x14_m462_ZT.json` | `a372c90abfe42faa38a9394b89361778a116b06c1680926678520a3e1c404aa6` |
| `witnesses/7x7x13_m437_ZT.json` | `03635eee2b7cdf4c55c9799e973f9d8996e69b4360bf97939a7bf580ca3607af` |
| `witnesses/3x7x15_m234_ZT.json` | `1217f77fc30ec6de39927c17eeaebddfb3bbf951c481fed26729daf78a78f646` |
| `witnesses/6x6x13_m319_ZT.json` | `0e7331e140452b49a9a6ceaf39cd7ee93b305b9f24fb5837bc1c012cc59ec9eb` |

## Tensor Convention

Each JSON file stores `dimension: [n, m, p]`, `rank: R`, `nnz`, and dense `R`-row ternary factor matrices `u` (`R x nm`), `v` (`R x mp`), and `w` (`R x pn`) with entries strictly in `{-1, 0, 1}`. Using standard row-major indexing for `A` and `B` and column-major (`C^T`) indexing for `C`:

- `a = i * m + j` for `0 <= i < n`, `0 <= j < m`
- `b = j' * p + k` for `0 <= j' < m`, `0 <= k < p`
- `c = k' * n + i'` for `0 <= k' < p`, `0 <= i' < n`

Every witness satisfies the exact bilinear matrix multiplication trace-tensor identity over `Z`:

```text
sum_{r=0}^{R-1} u[r][i*m + j] * v[r][j'*p + k] * w[r][k'*n + i'] = delta(i, i') * delta(j, j') * delta(k, k')
```

Because this tensor identity holds identically over `Z` with coefficients in `{-1, 0, 1}`, each algorithm computes `C = A * B` identically over any unital (not necessarily commutative) ring, including matrix rings `M_d(Z)` and all finite fields `F_p`.

## Methodology

All four schemes were discovered using [`solver/fmm_flip.cpp`](solver/fmm_flip.cpp), a portable C++20 bitboard ternary meta-flip-graph engine combining:

1. **Slice projection seeding:** Projecting high-leverage ternary parent schemes along one slice axis to seed dense, strongly coupled starting points instead of disjoint direct-sum blocks:
   - `7x7x15` (rank `483`) -> slice projection -> ternary meta-flip-graph -> **`7x7x14` (rank `462`)**
   - **`7x7x14` (rank `462`)** -> slice projection -> ternary meta-flip-graph -> **`7x7x13` (rank `437`)**
   - `3x7x16` (rank `240`) -> slice projection -> ternary meta-flip-graph -> **`3x7x15` (rank `234`)**
   - `6x6x14` (rank `329`) -> slice projection -> ternary meta-flip-graph -> **`6x6x13` (rank `319`)**
2. **O(1) equal-axis multi-bucket flip walks** with reduction lookahead across all four flip orientations and anti-involution checks.
3. **Barrier-crossing exact ternary plus-transitions and splits** keeping all intermediate tensors strictly inside `Z_T = {-1, 0, 1}`, with full exact verification over `Z` before saving any improved rank.

## Independent Verification

Two completely orthogonal exact verifiers are included in `verification/`:

### 1. Pure-Python Arbitrary-Precision Verifier

Checks strict integer domain (`{-1, 0, 1}`, rejecting floats/booleans), 0 zero terms, exact `nnz`, exhaustive 3-way tensor contraction across all `1,194,614` entries, non-commutative `M_2(Z)` block-matrix ring multiplication (5 trials per witness confirming `A*B != B*A`), axis connected-component decomposition (`comps = (1, 1, 1)`), and negative controls (1-entry flip, 1-sign flip, 1-dropped term, and multiplication-order sensitivity):

```bash
python3 verification/independent_verify.py witnesses/*.json
```

### 2. Orthogonal C++ Dense `int64_t` Verifier

Computes every single entry of `T[a, b, c]` via unoptimized dense inner products with zero sparse shortcuts:

```bash
clang++ -O3 -std=c++20 verification/dense_verify.cpp -o verification/dense_verify
./verification/dense_verify witnesses/*.json
```

### 3. Checksum Verification & Solver Build

```bash
shasum -a 256 -c SHA256SUMS
clang++ -O3 -std=c++20 solver/fmm_flip.cpp -o solver/fmm_flip
```

To regenerate the diagnostic figure (requires Pillow):

```bash
python3 figures/make_diagnostic.py
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Wayde Lyle.
