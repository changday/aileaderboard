# AIL-BT v2.0 Methodology & Mathematical Specification

This document specifies the exact statistical model, benchmark taxonomy, exclusions, and numerical algorithms implemented in [`algorithm/ail-bt.ts`](algorithm/ail-bt.ts) and [`algorithm/domains.ts`](algorithm/domains.ts).

---

## 1. Core Principles

1. **Source Traceability** — Scores are collected from public primary sources (independent third-party leaderboards, academic papers, official lab reports, system cards, and open repositories). Source URLs are retained directly in `data/scores.json`, `data/scores.csv`, and `data/benchmarks.json`.
2. **No Zero-Imputation** — A missing score means no public result exists; it is never replaced with `0` or imputed. Every pairwise comparison edge is constructed exclusively from shared atomic benchmarks where both models have observed scores.
3. **Atomic Benchmarks Only** — Third-party composite indices, embedding/retrieval suites, and non-capability efficiency metrics are automatically excluded to prevent double counting and circular weighting.
4. **Editorial Independence** — Rankings depend solely on observed benchmark scores and the deterministic algorithm below.

---

## 2. Benchmark Taxonomy & Exclusions

### 2.1 Eleven Ranking Domains

Six **core domains** combine to form the **AIL Overall Index** (weights sum to `1.00`):

| Domain | Slug | Default Weight | Core? |
| --- | --- | ---: | :---: |
| Reasoning | `reasoning` | `0.20` | Yes |
| Coding & SWE | `coding` | `0.25` | Yes |
| Agentic Work | `agentic` | `0.25` | Yes |
| Mathematics | `math` | `0.10` | Yes |
| Knowledge | `knowledge` | `0.10` | Yes |
| Science | `science` | `0.10` | Yes |

Five **extended/specialist domains** are solved independently outside the overall index:

| Domain | Slug | Core? |
| --- | --- | :---: |
| Multimodal | `multimodal` | No |
| Long Context | `long-context` | No |
| Writing & IF | `writing` | No |
| Professional | `professional` | No |
| Cybersecurity | `cybersecurity` | No |

Benchmarks are mapped to domains with soft membership weights `m_{b,d} ∈ [0, 1]` defined in `getBenchmarkDomainMemberships` (`algorithm/domains.ts`). For example:
- `terminal-bench-science*` → `{ science: 0.85, agentic: 0.35 }`
- `terminal-bench*` → `{ coding: 0.8, agentic: 0.8 }`
- `swe-bench-multimodal*` → `{ coding: 0.75, multimodal: 0.5 }`
- `swe-bench*`, `frontierswe*`, `deepswe*`, `apex-swe*`, `swe-marathon*`, `swe-sweep*`, `swe-rebench` → `{ coding: 1.0, agentic: 0.35 }`
- `hle-with-tools` / `hle-w-tools` → `{ reasoning: 0.75, knowledge: 0.5, agentic: 0.4 }`
- `hle*` → `{ reasoning: 0.9, knowledge: 0.75 }`
- `livebench*` (generic) → `{ reasoning: 0.5, coding: 0.25, math: 0.25 }`
- `vending-bench-2` → `{ agentic: 1.0 }`
- `scicode` → `{ science: 0.7, coding: 0.3 }`

A benchmark must have at least `minModelsPerBenchmark = 4` observed models to enter the solver.

### 2.2 Excluded Subcategories & Slugs

Benchmarks in any of the following subcategories are excluded:
- `Capability Indices`
- `Coding Indices`
- `Embedding Suites`
- `Multimodal Retrieval`

The following explicit slugs are also excluded (composite indices, efficiency/time/cost metrics, ASR WER, or media generation arenas):
- `aa-coding-v1-4-codex-time-per-task`, `aa-coding-v1-4-codex-cost-per-task`
- `aa-coding-index`, `aa-agentic-index`, `artificial-analysis-intelligence-index`, `hermes-index`, `agent-arena-index`
- `aa-wer`, `fleurs-asr-wer`, `open-asr-leaderboard`
- `aa-image-to-video-arena`, `aa-text-to-video-arena`, `aa-image-to-video-arena-audio`, `aa-text-to-video-arena-audio`

### 2.3 Benchmark Family Grouping

To prevent multiple versions or subsets of the same benchmark from dominating a domain, `inferBenchmarkFamily(slug)` (`algorithm/domains.ts`) groups variants into a canonical family (e.g., `swe-bench-*` → `swe-bench`, `terminal-bench-*` → `terminal-bench`, `aime-*` / `otis-mock-aime*` → `aime`, `gpqa*` → `gpqa`, `mmlu*` / `global-mmlu*` → `mmlu`, `arc-agi*` → `arc-agi`, etc.). Unmatched slugs form singleton families.

---

## 3. Six-Stage Ranking Pipeline

Before Stage 1, duplicate `(model, benchmark)` entries are deduplicated by retaining the best score according to `metricDirection` (`min` for `"lower"`, `max` for `"higher"`).

### Stage 1: Score Normalization & Monotone Saturation Compression

For each active benchmark `b` with raw scores `{r_i}`:

1. **Direction orientation:** `v_i = -r_i` if `metricDirection === "lower"`, else `r_i`.
2. **Bounded scales (`higher` in `[0, 100.5]` with `max > 1.5`, or `[0, 1.05]`):**
   - Let `scale = 100` for percentage-like metrics or `1` for unit-interval metrics.
   - Auto-detect ceiling saturation using empirical quantiles `q85`, `q95`, `q98`:
     ```text
     autoSat = (q95 >= 0.90 && q98 - q85 <= 0.08) ? min(1, (q95 - 0.85) / 0.12) : 0
     s_sat   = (benchmarkStatus === "saturated") ? max(0.65, autoSat) : autoSat
     ```
   - Clamp `x = clamp(r_i / scale, 0, 1)`. For saturated benchmarks and `x > 0.8`, apply strictly increasing **log-concave compression** (no parabolic inversion):
     ```text
     c = 6.0 * s_sat
     x' = 0.8 + ln(1 + c * (x - 0.8)) / c
     ```
3. **Unbounded or lower-is-better scales (e.g., Elo, error rates, latency):**
   - Compute median `med`, `IQR = q75 - q25`, `span = max(1.8 * IQR, q95 - q05, 1e-6)`.
   - Apply Logistic mapping:
     ```text
     x' = 1 / (1 + exp(-(v_i - med) / (0.45 * span)))
     ```
4. **Adaptive Top-15 soft win-rate temperature (`tanhScale`):**
   - Let `topSd` be the population standard deviation of the top `min(15, |b|)` normalized scores:
     ```text
     tanhScale = clamp(0.45 * topSd, 0.008, 0.04)
     ```
   - This prevents large tables with weak zero-score tails from flattening differences among frontier models into ties. (Falls back to `0.1` if fewer than 4 scores or zero spread.)

### Stage 2: Tie-Aware Pairwise Soft Win-Rate Graph

For each model pair `(u, v)` (`u < v`) sharing benchmark `b`, with normalized scores `s_u, s_v`, `diff = s_u - s_v`, and `hi = max(s_u, s_v)`:

```text
t       = tanh(diff / tanhScale)
ceilSat = (s_sat > 0 && hi > 0.85) ? s_sat : 0
epsTie  = 0.20 * (1 - 0.85 * ceilSat)
mass    = epsTie + (1 - epsTie) * |t|
y       = 0.5 * (1 + t)
```

- When scores are close (`diff ≈ 0`), `mass` remains positive (`epsTie`), preserving tie evidence.
- Near saturated ceilings (`hi > 0.85`), tie mass decays by up to `85%` so small genuine improvements at the top still register.

### Stage 3: Geometric-Mean Model-Family Budget Allocation

Let `c_{u, f}` be the number of benchmarks in family `f` that model `u` participates in within domain `d`. Each pair `(u, v)` on benchmark `b ∈ f` with domain membership `m_{b,d}` receives family budget:

```text
famBudget = m_{b,d} / sqrt(c_{u,f} * c_{v,f})
```

Each pair's contribution to the aggregated graph edge `(u, v)` with effective weight `w = famBudget * relW_b * sizeNorm_{u,v,b}` is:

```text
ea_{u,v} += w * mass
ep_{u,v} += w * mass * y
```

The regularized Bradley–Terry negative log-likelihood objective is:

```text
L(θ) = (λ_prior / 2) * ||θ||² + Σ_{(u,v)} [ ep_{u,v} * softplus(-d_{u,v}) + (ea_{u,v} - ep_{u,v}) * softplus(d_{u,v}) ]
```

where `d_{u,v} = θ_u - θ_v` and `λ_prior = 0.06`. The MAP optimum is computed via damped Newton steps solved with Jacobi-preconditioned Conjugate Gradient (PCG) to gradient infinity-norm `< 2e-8` (max 55 Newton iterations).

### Stage 4: Two-Pass Solve, Local-Kernel Fisher Normalization & Dual-Tier Reliability

**Pass 1:** Run the BT solver with uniform reliability (`relW_b = 1`) and uniform table scaling `sizeNorm = 12.0 / (M_b - 1)`, obtaining baseline latent abilities `θ^(1)`.

**Dual-tier reliability weighting:**
- Identify the Top-20 frontier cohort cut `θ_cut` among active models with `≥ 2` families.
- For each benchmark `b`, compute full-table Spearman correlation `ρ_all` between normalized scores and `θ^(1)`.
- Compute frontier Spearman correlation `ρ_top`:
  - If `≥ 6` benchmark participants lie at or above `θ_cut`, use Spearman correlation on that frontier cohort (stored as `frontierSpearmanRho`).
  - Else if `≥ 12` participants exist, use the top `max(6, floor(0.30 * |b|))` participants by `θ^(1)`.
  - Else fall back to `ρ_all`.
- Blend and map to reliability weight:
  ```text
  ρ_eff = 0.4 * ρ_all + 0.6 * ρ_top
  relW_b = (ρ_eff < 0.05) ? 0.05 : clamp(0.15 + 1.10 * max(0, (ρ_eff - 0.10) / 0.85), 0.15, 1.25)
  ```

**Local-kernel Fisher effective-degree normalization (Pass 2):**
- For each participant `a` in benchmark `b`, compute its effective peer degree from `θ^(1)`:
  ```text
  p_{a,c} = σ(θ^(1)_a - θ^(1)_c)
  effDeg_a = max(4.0, Σ_{c ≠ a} 4 * p_{a,c} * (1 - p_{a,c}))
  smallTableFactor = min(1, sqrt((M_b - 1) / 16.0))
  ```
- For each pair `(u, v)` in `b`, apply a local proximity kernel:
  ```text
  pPrior = σ(θ^(1)_u - θ^(1)_v)
  kern   = 0.06 + (1 - 0.06) * (4 * pPrior * (1 - pPrior))
  sizeNorm_{u,v,b} = min(12.0 / 6.0, (12.0 * smallTableFactor * kern) / sqrt(effDeg_u * effDeg_v))
  ```

**Pass 2:** Re-solve the BT MAP estimate warm-started from `θ^(1)` using `relW_b` and local-kernel `sizeNorm_{u,v,b}` to obtain `θ^(2)`.

### Stage 5: Projected Laplace 95% CIs, Display Scale & Dynamic Thresholds

Define the reference set `R` as models with `≥ 2` families in the domain (or all models if `|R| < 15`). Let `e_R` be the uniform indicator vector over `R` (`e_R[i] = 1/|R|` for `i ∈ R`, else `0`).

Using the exact Hessian `H` at `θ^(2)`:
- Solve `H * c = e_R` via PCG.
- For `n ≤ 450`, compute the exact Cholesky inverse diagonal `diag(H⁻¹)_j` and project out the global shift reference:
  ```text
  se_j = sqrt(max(1e-9, diag(H⁻¹)_j - 2 * c_j + e_R^T * c))
  ```
  (For `n > 450`, fall back to `1 / sqrt(max(1e-6, H_{j,j}))`.)

Standardize relative to `R` (mean `μ`, population std `σ_R`):

```text
z_j     = (θ^(2)_j - μ) / σ_R
zSe_j   = se_j / σ_R
Score_j = 100 * σ(0.85 * z_j - 0.85)
CI95_j  = 1.96 * 0.85 * Score_j * (1 - Score_j / 100) * zSe_j
```

**Dynamic family qualification threshold:**
- Domains with `≥ 18` distinct benchmark families default to `≥ 3` families required for main ranking (`activeRankedCount` / `rankedModelCount`).
- Smaller domains (`< 18` families) default to `≥ 2` families.
- Retired and deprecated models are excluded from active rank numbering by default.

### Stage 6: Overall Index Synthesis & Preference Calibration

For each model covering at least `minCoveredDomains` core domains (default strict **`6/6`** for the main leaderboard; `5/6` or `4/6` optional):

```text
w_norm_d = w_d / Σ_{k ∈ core} w_k
z_overall = Σ_{d ∈ present} (w_norm_d / Σ_{k ∈ present} w_norm_k) * z_d
Var_overall = Σ_{d ∈ present} (w_norm_d / Σ_{k ∈ present} w_norm_k)² * zSe_d²
            + Σ_{d ∉ present} w_norm_d² * 1.0
Score_overall = 100 * σ(0.85 * z_overall - 0.85)
CI95_overall  = 1.96 * 0.85 * Score_overall * (1 - Score_overall / 100) * sqrt(Var_overall)
```

Unobserved domains are never imputed as `0`—instead they contribute empirical prior variance (`1.0` standard unit) to widen the confidence interval when `minCoveredDomains < 6`.

**Preference calibration (`fitDomainRuler` and `fitOverallDomainRuler`):**
- Given user-supplied pairwise preferences (`a stronger than b`, optional target score gap, or `tie`), weights are parameterized as a prior-anchored softmax `p_k ∝ prior_k * exp(x_k / sqrt(prior_k))`.
- The solver minimizes `preferenceLoss + λ * KL(prior || p)` with L-BFGS (history size 8, backtracking Armijo line search).
- For single-domain family-weight calibration, gradients flow exactly through the Bradley–Terry MAP fixed point via adjoint implicit differentiation solved with PCG.

---

## 4. Hyperparameter Reference

| Constant | Value | Purpose |
| --- | ---: | --- |
| `AIL_BT_ALGORITHM_VERSION` | `"AIL-BT v2.0"` | Algorithm version tag |
| `AIL_PAIR_SCALE` | `12.0` | Base table scale factor |
| `AIL_BT_PRIOR` | `0.06` | Gaussian L2 prior precision on `θ` |
| `AIL_TANH_SCALE` | `0.1` | Fallback soft-win temperature |
| `AIL_TIE_BASE_MASS` | `0.2` | Base tie evidence mass |
| `AIL_SIGMOID_A` | `0.85` | Display Sigmoid slope |
| `AIL_SIGMOID_B` | `0.85` | Display Sigmoid shift |
| `AIL_SATURATION_LOG_K` | `6.0` | Log-concave saturation compression strength |
| `AIL_TOP_SPREAD_K` | `15` | Cohort size for adaptive `tanhScale` |
| `AIL_ADAPTIVE_TANH_MULT` | `0.45` | Multiplier from Top-15 SD to `tanhScale` |
| `AIL_ADAPTIVE_TANH_MIN` | `0.008` | Lower clamp for adaptive `tanhScale` |
| `AIL_ADAPTIVE_TANH_MAX` | `0.04` | Upper clamp for adaptive `tanhScale` |
| `AIL_FISHER_DEG_FLOOR` | `4.0` | Minimum effective peer degree |
| `AIL_SMALL_TABLE_REF` | `16.0` | Reference table size for `smallTableFactor` |
| `AIL_FISHER_MAX_DIVISOR` | `6.0` | Caps `sizeNorm` at `AIL_PAIR_SCALE / 6.0 = 2.0` |
| `AIL_LOCAL_KERNEL_BASE` | `0.06` | Floor of local proximity kernel |
| `AIL_FRONTIER_COHORT_SIZE` | `20` | Frontier cohort size for dual-tier reliability |
| `AIL_LARGE_DOMAIN_FAMILY_THRESHOLD` | `18` | Family threshold switching default floor 2 → 3 |

---

## License

This specification document is licensed under the **[Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)** (see [LICENSE-DATA](LICENSE-DATA)). The reference implementation in [`algorithm/`](algorithm/) is licensed under the **[GNU General Public License v3.0 (GPL-3.0-only)](https://www.gnu.org/licenses/gpl-3.0.html)** (see [LICENSE-CODE](LICENSE-CODE)). See [LICENSE](LICENSE) for the repository-wide summary.

