# AI Leaderboard — Methodology, Data & Algorithm

Open specification, benchmark score dataset, and standalone **`AIL-BT v2.0`** ranking engine powering [AI Leaderboard](https://aileaderboard.io).

[简体中文说明](README.zh-CN.md) · [Full Mathematical Specification](METHODOLOGY.md)

## Scope

This repository is published strictly for **transparency, auditability, and independent reproduction** of the AI Leaderboard rankings.

- **Included:**
  - Factual benchmark scores (`data/scores.json` and `data/scores.csv`) with direct source URLs where available.
  - Minimal structural metadata for models (`data/models.json`) and benchmarks (`data/benchmarks.json`) required to run the ranking algorithm (identifiers, provider labels, lifecycle/access flags, units, metric direction, family grouping, and domain memberships).
  - The standalone, zero-dependency TypeScript implementation of **`AIL-BT v2.0`** (`algorithm/`).
  - Documentation explaining our data sources, exclusion rules, and statistical methodology (`METHODOLOGY.md`).
- **Not included:**
  - Model summaries, benchmark descriptions, editorial commentary, analysis HTML, pricing notes, or any other descriptive prose from the website.
  - Provider profiles, images/logos, SEO copy, or proprietary heat/traffic telemetry.

## Current Dataset Snapshot

From `data/metadata.json` (algorithm `AIL-BT v2.0`):

| Metric | Count |
| --- | ---: |
| Models with ≥ 1 exported score | 626 |
| Referenced benchmarks | 402 |
| Active atomic benchmarks (≥ 4 models, non-excluded) | 283 |
| Excluded benchmarks (composite indices / non-capability metrics) | 41 |
| Sparse benchmarks (< 4 models, retained for audit) | 78 |
| Deduplicated `(model, benchmark)` score pairs | 15,410 |
| Models evaluated in `AIL-BT v2.0` | 594 |
| Benchmark families used | 191 |
| Active observations used by solver | 14,576 |
| Models with strict 6/6 core domain coverage (active) | 180 |
| Models with ≥ 5/6 core domain coverage | 325 |
| Models with ≥ 4/6 core domain coverage | 378 |

## Repository Structure

```text
.
├── README.md                  # Repository overview & quick start (English)
├── README.zh-CN.md            # Repository overview & quick start (Chinese)
├── METHODOLOGY.md             # Full AIL-BT v2.0 mathematical specification
├── package.json               # Zero-dependency Node.js scripts (compute, test)
├── tsconfig.json              # Strict TypeScript config (erasable syntax)
├── algorithm/
│   ├── types.ts               # Dataset & ranking output type definitions
│   ├── domains.ts             # 11 ranking domains, soft memberships, families, exclusions
│   ├── ail-bt.ts              # AIL-BT v2.0 solver, Laplace CIs, preference calibration
│   ├── index.ts               # Public module re-exports
│   ├── compute.ts             # Zero-dependency CLI to reproduce leaderboards
│   └── ail-bt.test.ts         # Unit tests + live dataset integrity & reproduction tests
└── data/
    ├── models.json            # Minimal model structural metadata
    ├── benchmarks.json        # Minimal benchmark structural & domain metadata
    ├── scores.json            # Deduplicated score records with sourceUrl
    ├── scores.csv             # Tabular CSV mirror of scores.json
    └── metadata.json          # Schema version, export timestamp, and counts
```

## Data Sources & Attribution

We do not run closed, proprietary evaluations or claim to independently re-execute every model. All exported benchmark scores are compiled from two categories of public sources:

1. **Independent Third-Party Evaluation Organizations & Leaderboards** — public academic benchmark leaderboards, open evaluation communities, and open-source repositories publishing test results and benchmark metadata.
2. **Official Model Provider Disclosures** — official launch announcements, technical reports, research papers, system cards, model cards, and official Hugging Face / GitHub repositories.

Whenever a public source link is recorded, it is preserved directly on the record via:
- `sourceUrl` on individual score entries (`data/scores.json` / `data/scores.csv`)
- `paperUrl` and `leaderboardUrl` on benchmark entries (`data/benchmarks.json`)

> **Note on data updates & errata:** Each `(modelSlug, benchmarkSlug)` pair is deduplicated by keeping the best reported score according to `metricDirection` (`higher` or `lower`). If you notice an outdated or incorrect score, or wish to request a correction, please contact [contact@aileaderboard.io](mailto:contact@aileaderboard.io) with the primary source link.

## Data Schemas

### `data/models.json`
```json
{
  "slug": "example-model",
  "name": "Example Model",
  "providerSlug": "example-lab",
  "providerName": "Example Lab",
  "lifecycleStatus": "active",
  "accessType": "api-only",
  "releaseDate": "2026-12-01"
}
```
- `lifecycleStatus`: `"active" | "preview" | "retired" | "deprecated"`
- `accessType`: `"open-weights" | "restricted-weights" | "open-pending" | "api-only"`
- `releaseDate` (optional): `YYYY-MM-DD`

### `data/benchmarks.json`
```json
{
  "slug": "swe-bench-verified",
  "shortName": "SWE-bench Verified",
  "family": "swe-bench",
  "category": "Coding",
  "subcategory": "Repository Engineering",
  "metricUnit": "%",
  "metricDirection": "higher",
  "benchmarkStatus": "frontier",
  "domains": { "coding": 1, "agentic": 0.35 },
  "excluded": false,
  "paperUrl": "https://...",
  "leaderboardUrl": "https://..."
}
```
- `metricDirection`: `"higher" | "lower"`
- `benchmarkStatus`: `"frontier" | "saturated" | "niche"`
- `excluded`: `true` if the benchmark is filtered out as a composite index, embedding/retrieval suite, or non-capability efficiency metric.

### `data/scores.json` & `data/scores.csv`
```json
{
  "modelSlug": "example-model",
  "benchmarkSlug": "swe-bench-verified",
  "score": 72.4,
  "sourceUrl": "https://..."
}
```
CSV columns: `model_slug,benchmark_slug,score,source_url`.

## Quick Start (Zero Dependencies)

Requires **Node.js ≥ 22.18.0** (uses native TypeScript execution and `node:test`, with zero npm packages to install).

```bash
# Print the strict 6/6 core-domain AIL Overall Index (Top 20 active models)
node algorithm/compute.ts

# Print a specific domain leaderboard (e.g., coding, agentic, reasoning, math, science)
node algorithm/compute.ts --domain coding --top 15

# Relax overall core-domain coverage threshold or include retired models
node algorithm/compute.ts --min-domains 5 --top 30 --include-retired

# Export the complete computed snapshot (all 11 domains + audits + sparse matrices)
node algorithm/compute.ts --out snapshot.json

# Run unit tests + dataset schema integrity & reproduction tests
node --test algorithm/ail-bt.test.ts
```

You can also run via npm scripts: `npm run compute` and `npm test`.

## Algorithm Overview (`AIL-BT v2.0`)

`AIL-BT v2.0` builds a multi-source capability index directly from shared atomic benchmarks with **zero missing-score imputation**:

1. **Scale Normalization & Monotone Saturation** — Flips lower-is-better metrics, maps unbounded scales via IQR-Logistic transforms, applies strictly monotone log-concave compression (`k = 6.0`) to ceiling-saturated benchmarks, and adapts soft win-rate temperature to Top-15 spread.
2. **Tie-Aware Pairwise Bradley–Terry Graph** — Compares models strictly on shared atomic benchmarks using smooth soft win probabilities and saturation-decayed tie mass.
3. **Geometric-Mean Family Budget Allocation** — Splits voting budget inside each benchmark family by `1 / sqrt(c_a · c_b)` so variant suites cannot crowd out independent evaluations.
4. **Two-Pass Solver & Local-Kernel Fisher Normalization** — Normalizes each table's Fisher information using Pass 1 effective neighbor degree and a local proximity kernel, weighting benchmarks by `0.4 · ρ_all + 0.6 · ρ_top20` before Pass 2.
5. **Laplace 95% CIs & Dynamic Thresholds** — Computes exact Hessian-inverse null-space-projected 95% confidence intervals (±CI); domains with ≥ 18 families default to ≥ 3 families (smaller domains ≥ 2).
6. **Standardized Domain Synthesis & Calibration** — Combines z-scores across six core domains before mapping to `0–100` via Sigmoid, with optional pairwise preference calibration via adjoint implicit differentiation and KL-regularized L-BFGS.

### Default Core Domain Weights

| Core Domain | Slug | Default Weight |
| --- | --- | ---: |
| Coding & SWE | `coding` | 25% |
| Agentic Work | `agentic` | 25% |
| Reasoning | `reasoning` | 20% |
| Mathematics | `math` | 10% |
| Knowledge | `knowledge` | 10% |
| Science | `science` | 10% |

Five extended/specialist domains (`multimodal`, `long-context`, `writing`, `professional`, `cybersecurity`) are solved independently outside the core overall index.

See [METHODOLOGY.md](METHODOLOGY.md) for full equations, hyperparameters, and domain routing rules.

## License

This repository uses a dual-license structure (see [LICENSE](LICENSE) for the summary):

- **Algorithm Code (`algorithm/`):** **[GNU General Public License v3.0 (GPL-3.0-only)](https://www.gnu.org/licenses/gpl-3.0.html)** — full legal text in [LICENSE-CODE](LICENSE-CODE).
- **Data & Documentation (`data/`, `README.md`, `README.zh-CN.md`, `METHODOLOGY.md`):** **[Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)** — full legal text in [LICENSE-DATA](LICENSE-DATA).

Key terms:
- **Compatibility:** Creative Commons officially recognizes **GPL-3.0** as one-way compatible with **CC BY-SA 4.0** (adaptations of CC BY-SA 4.0 material may be licensed under GPL-3.0, though not vice versa).
- **Attribution:** Please credit [AI Leaderboard](https://aileaderboard.io) when reusing, citing, or redistributing this methodology, code, or compiled dataset.
- **ShareAlike / Copyleft:** Publicly distributed modifications or derivatives of the algorithm code must be released under GPL-3.0, and adapted data compilations or documentation under CC BY-SA 4.0 (or a compatible license).
- **Third-Party Sources:** Individual benchmark names, model names, and primary source evaluation results remain the property of their respective authors, laboratories, and evaluation organizations.

