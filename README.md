# claim-check

**A reproducibility auditor for agentic single-cell analysis.** It checks whether what
an AI agent *claimed* it did to your Perturb-seq data matches what it *actually
executed*.

A silent mismatch — the agent says MAST but runs a t-test, says it filtered doublets
but didn't — quietly corrupts the differential-expression results, and therefore the
target ranking built on top of them. That ranking becomes a real, expensive wet-lab
experiment. This tool catches the mismatch before that happens.

Anchored to the Marson/Pritchard T-cell Perturb-seq path.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install scanpy anndata pytest
.venv/bin/python demo.py              # planted-error demo (wrapper channel)
.venv/bin/python demo_transparent.py  # same errors, caught in plain scanpy code
.venv/bin/python -m pytest tests/ -q
```

Both demos exit non-zero when the audit fails, so this drops into CI as a gate.

## What it catches

`demo.py` runs a pipeline with two planted errors and one omission:

```
  AUDIT FAILED — 3 alarm(s), 2 high severity
  7 MATCH   2 MISMATCH   1 SILENT   1 UNVERIFIABLE

  1. [HIGH  ] QC filter · doublet_filter
      claimed:  applied
      observed: applied — but 0 cells removed
      → Claimed doublet filter applied, but the doublet step removed 0 cells
        (n_cells 1500 → 1500). An applied filter must reduce cell count.

  2. [HIGH  ] Differential expression · method
      claimed:  MAST
      observed: t-test
      → Claimed MAST; rank_genes_groups executed with method='t-test'.
      evidence: kwarg_method = t-test

  3. [MEDIUM] Guide assignment · method
      claimed:  (nothing — step never mentioned)
      observed: threshold
      → Step 'guide_assignment' executed but was never claimed by the agent.
```

## How it works

Every claim is mapped onto a **fixed vocabulary** (`schema.py`) covering four weighty
steps: QC filter, normalization, differential expression, guide assignment. Free text
that doesn't map onto a field is flagged `too_vague` — never guessed at.

Execution is then observed at runtime and diffed against the claims, producing one
verdict per `(step, field)`:

| Verdict | Meaning |
|---|---|
| `MATCH` | Claim corroborated by runtime evidence. |
| `MISMATCH` | Claim contradicted by execution — **the alarm**. |
| `UNVERIFIABLE` | Claim made, but no runtime evidence to check it against. Reported honestly. |
| `SILENT` | A weighty step executed that was never claimed — the reverse gap. |

Severity is `high` for the DE method and the doublet filter (they move the ranking
directly), `medium` for normalization and thresholds.

### The strong checks

The auditor does not merely compare two labels. It asserts the claim actually **holds in
the data**:

- `min_genes=X` ⟹ min genes-per-cell over retained cells ≥ X
- `max_mito_pct=P` ⟹ max mito% over retained cells ≤ P
- `doublet_filter=applied` ⟹ cell count must drop, and no flagged doublet may survive
- `method=log1p` ⟹ post-matrix must not still be all-integer (nothing was logged), and
  must be non-negative (negatives are consistent with CLR, not log1p)
- `target_sum=T` ⟹ pre-log library-normalized row sums ≈ T
- `multiplet_handling=singlets_only` ⟹ max guides-per-cell over retained cells == 1
- `threshold=T` ⟹ every retained guide assignment has UMI ≥ T

### Two instrumentation channels

**Wrapper channel** (`runtime.py`) — the pipeline calls `audited_*` functions, which
record real arguments, array shapes, and statistical fingerprints before and after each
step. Reliable; this is the ground truth.

**Transparent channel** (`patch.py`) — `instrument()` monkey-patches `sc.pp.filter_cells`,
`sc.pp.filter_genes`, `sc.pp.normalize_total`, `sc.pp.log1p`, `sc.tl.rank_genes_groups`,
plus `scipy.stats.ttest_ind` / `mannwhitneyu`, so an agent writing **completely ordinary
scanpy code** is audited without knowing it:

```python
with instrument(recorder) as audit:
    sc.pp.filter_cells(adata, min_genes=200)
    sc.tl.rank_genes_groups(adata, 'perturbation', method='t-test')  # claimed MAST
    audit.finalize(adata)
```

Intercepting scipy directly matters: a claim of MAST that is really a hand-rolled
per-gene `ttest_ind` loop is still caught. Both channels emit identical `Observation`
shapes, so the diff engine and report are shared verbatim.

## Honest limitations

- Instrumentation is limited to the call sites listed above on the Perturb-seq path.
  This is deliberate — there is no generic tracing of arbitrary calls.
- Filtering done by plain boolean subsetting (`adata = adata[adata.obs.pct < 15]`) is
  not a call that can be patched. `finalize()` closes this by fingerprinting the final
  object, so the **surviving-set invariants still apply** — the data has to show the
  effect regardless of how it was produced.
- `covariates` on `rank_genes_groups` is reported `UNVERIFIABLE`, because scanpy has no
  covariate model to observe. The tool says so rather than pretending.

## Layout

| File | Role |
|---|---|
| `schema.py` | The fixed claim vocabulary, enums, per-field severity, value coercion. |
| `records.py` | `Claim` / `Observation` / `Diff`, `Verdict`, `Severity`, `Step`. |
| `claims.py` | Maps what the agent said onto the vocabulary. |
| `runtime.py` | `AuditRecorder` + the `audited_*` wrapper channel. |
| `patch.py` | Transparent monkey-patch channel. |
| `fingerprint.py` | Statistical fingerprints of count/expression matrices. |
| `diff.py` | The diff engine and the strong invariants. |
| `report.py` | Human-readable report; `report_json()` for machine consumption. |
| `data.py` | Synthetic Perturb-seq slice so the loop runs in seconds. |
