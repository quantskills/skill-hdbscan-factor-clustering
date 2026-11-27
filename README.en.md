# HDBSCAN Factor Clustering

[Simplified Chinese](README.md) | English

`skill-hdbscan-factor-clustering` is an independent QuantSkills Community Project. Find train-only density-based factor clusters and explicitly retain or reject outlier factors.

## Scope

- Use when an agent needs variable-density factor clusters with an explicit noise class.
- Do not force every factor into a cluster or silently discard factors labeled as noise.
- Valid and OOS or holdout data must follow the freeze and leakage rules in `SKILL.md`.

## Method

HDBSCAN is a density-clustering method that does not require a fixed cluster count and can label factors outside stable high-density regions as noise. This implementation concatenates Train-period IC, layer spread, and optional layer curves, applies feature-wise standardization, PCA capped at 96 components, and row normalization before fitting sklearn HDBSCAN.

The fit uses `cluster_selection_method=eom`, `allow_single_cluster=False`, `n_jobs=1`, and `copy=True`. Noise remains explicitly assigned to cluster `-1` and never receives a representative. An all-noise result keeps audit artifacts but fails rather than emitting an empty ranked factor set.

## Train-only preprocessing and representatives

1. Input requires `date`, `factor`, `ic`, and `layer_spread`, with optional `layer_N` columns.
2. Reorientation, imputation, standardization, and PCA use only the declared Train interval.
3. `min_cluster_size` controls minimum cluster size; `min_samples` controls density conservatism.
4. Each non-noise cluster selects a real factor using `0.80 × robust quality + 0.20 × embedding centrality`.
5. Membership probability, noise status, assignments, and representatives are all persisted.

## Key parameters

| Parameter | Meaning |
|---|---|
| `--min-cluster-size` | Minimum cluster size, between 2 and the usable factor count |
| `--min-samples` | Core-density threshold; larger values usually create more noise |
| `--random-state` | Train-only PCA seed and audit field |
| `--manifest` | Optional frozen factor universe |
| `--impute-missing` | Explicit Train-median imputation |

## Main outputs

| File | Contents |
|---|---|
| `ranked_factor_set.json` | Standard output containing non-noise representatives |
| `cluster_assignments.csv` | Labels, noise flags, membership probability, and representatives |
| `train_embedding.npy` | Train-only standardized PCA embedding |
| `method_metadata.json` | HDBSCAN parameters, noise policy, and curve audit |
| `audit_receipt.json` | Input/output hashes, factor counts, outliers, and time boundaries |

## Uses and limitations

- Useful when cluster count is unknown, density varies, and explicit outlier handling matters.
- Results are parameter-sensitive; larger `min_samples` can classify many factors as noise.
- Small or weakly structured samples may be all noise, which fails closed.
- PCA compresses the original curve space, so results depend on preprocessing and sample period.
- Train-density structure does not guarantee OOS stability or investment performance.

## Research disclosure

- Data source: use only public data, user-provided local data, or material the user has the right to use, and record provenance.
- Assumptions: state time semantics, universe construction, factor direction, missing-value handling, and label availability.
- Parameters: persist thresholds, seeds, split boundaries, preprocessing, and method settings.
- Limitations: disclose sample dependence, instability, approximations, missingness, and untested regimes.
- Risk boundary: all artifacts are for quantitative research and education only.

## Current status

- Catalog: `02.factor-selection`
- Workflow: `factor-screening`
- Validation: `runnable`
- License: `GPL-3.0-only`

The repository contains an execution-tested Python CLI, independent dependencies, a synthetic fixture generator, and pytest smoke tests.

## Runnable implementation

```bash
python -m pip install -r requirements.txt
python scripts/run_hdbscan.py \
  --curves /path/to/train_curves.csv \
  --min-cluster-size 5 \
  --min-samples 5 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
python -m pytest -q
```

The primary structured output is `ranked_factor_set.json` using the `ranked-factor-set` 1.0.0 profile. Additional artifacts provide method-specific audit evidence.

## Entrypoints

- `SKILL.md`: canonical Skill instructions and QuantSkills frontmatter.
- `references/protocol.md`: temporal boundary, input audit, and output acceptance contract.
- `references/source_boundary.md`: data, licensing, privacy, and research-risk boundary.

## Disclaimer

This project is for quantitative research and education only. It is not investment advice, a return guarantee, or production approval.
