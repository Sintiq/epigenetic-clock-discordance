# Epigenetic Clock Discordance on GSE40279

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21090237.svg)](https://doi.org/10.5281/zenodo.21090237)

Exploratory clock-discordance analysis on one public whole-blood DNA methylation
dataset: GSE40279, n = 656, ages 19-101, Illumina 450K.

This is not a replication study and not a validation of biological-age accuracy.
It asks a narrower question: when three common epigenetic clocks are run on the
same people, how much do their rankings and absolute age estimates differ?

## Headline Result

The safest result is a ranking result:

- Horvath (2013) and PhenoAge / Levine (2018) do not rank all samples the same.
- About 14.8% of sample pairs flip in who is ranked older between Horvath and
  PhenoAge: 31,718 discordant pairs out of 214,840.
- Horvath vs PhenoAge Spearman rho = 0.8836; Kendall tau = 0.7047.

The absolute-age result is real in this run but calibration-sensitive:

- Median spread across Horvath, Hannum, and PhenoAge = 13.24 years.
- Horvath vs PhenoAge mean absolute difference = 6.70 years.
- The Horvath-vs-PhenoAge gap is flagged as mostly offset-driven
  (`abs(mean signed difference) / mean absolute difference = 0.83`).

Plain version: these clocks mostly agree on who is older, but not on how old.
The "how old" gap is partly a scale/construct difference, especially when
comparing chronological-age clocks with PhenoAge's phenotypic/mortality-oriented
construct. The selected clock materially affects the reported absolute age.

## Validation Status

Internal validation verdict: `VALIDATED_RANKING_ONLY`.

This means ranking-discordance claims are better supported than absolute-age
spread claims. The absolute spread is reported, but it must carry a calibration
caveat.

Validated checks:

- Horvath implementation reproduces the prior replication on this exact dataset:
  Pearson r = 0.9183, median absolute error = 3.86 years.
- Per-clock chronological-age correlations are within expected sanity ranges:
  Horvath r = 0.918, Hannum r = 0.946, PhenoAge r = 0.852.
- CpG accounting reconciles: 889 union CpGs, no dataset-level missing CpGs.
- Sample-level missing beta values = 0 for all three clocks.
- Imputed and complete-observed metrics are identical in this run.
- Formula/intercept provenance checks pass.

Independent Biolearn model-gallery cross-check was skipped because the installed
Biolearn version used in this run (0.9.1) imports `torch` at `biolearn.model`
import time, and this project uses a no-torch rule. This is why the final
validation status is not simply `VALIDATED`.

See:

- `results/discordance_summary.json`
- `results/validation_report.json`
- `RESULTS.md`

## What This Does Not Show

- Not that epigenetic clocks are unreliable or noisy. The absolute-age gap is
  mostly systematic, not random scatter.
- Not that any clock is more correct. There is no ground-truth biological age in
  this analysis.
- Not that a consumer epigenetic-age estimate has a +/-13-year error bar. The
  13.24-year number is a spread between different clocks, not uncertainty around
  a single measurement.
- Not a validation or invalidation of any consumer test's health, longevity, or
  biological-age claims.
- Not generalizable beyond this setting: one cohort, one tissue, one array.
- Hannum's high chronological-age agreement here is expected and circular because
  Hannum was trained on GSE40279.

## Reproduce

Raw methylation data is not redistributed in this repository. Coefficient CSVs
from Biolearn are not redistributed either; the scripts read them from the
installed Biolearn package at runtime.

Set `GSE40279_DATA_ROOT` to a local directory containing:

- `GSE40279_average_beta_GSM*.txt.gz`
- `samples_metadata.parquet`

Example:

```powershell
conda activate <your-env>
cd C:\path\to\epigenetic-clock-discordance
$env:GSE40279_DATA_ROOT = "C:\path\to\GSE40279\data\raw"
python .\clock_discordance.py
python .\validate_clocks.py
```

Generated outputs:

- `results/per_sample_predictions.csv` (not committed)
- `results/discordance_summary.json` (committed)
- `results/validation_report.json` (committed)
- `results/discordance.png` (committed)

## Implementation

Primary implementation is direct coefficient multiplication from installed
Biolearn bundled model data.

Definitions inspected from the installed Biolearn version used in this run
(0.9.1):

- `Horvathv1`: `Horvath1.csv`, transform `anti_trafo(sum + 0.696)`
- `Hannum`: `Hannum.csv`, linear sum, no explicit transform
- `PhenoAge`: linear predictor, with intercept handling verified against the
  installed Biolearn definition and applied once.

The scripts do not install torch, do not download data, and do not make network
calls.

## Citations

- Horvath, S. (2013). DNA methylation age of human tissues and cell types.
  Genome Biology, 14(10), R115. https://doi.org/10.1186/gb-2013-14-10-r115
- Hannum, G., Guinney, J., Zhao, L., et al. (2013). Genome-wide methylation
  profiles reveal quantitative views of human aging rates. Molecular Cell,
  49(2), 359-367. https://doi.org/10.1016/j.molcel.2012.10.016
- Levine, M. E., Lu, A. T., Quach, A., et al. (2018). An epigenetic biomarker
  of aging for lifespan and healthspan. Aging, 10(4), 573-591.
  https://doi.org/10.18632/aging.101414
- Gene Expression Omnibus accession GSE40279.
- Biolearn 0.9.1 bundled model data was used at runtime. Coefficient files are
  not copied into this repository.

## License Scope

The MIT license in this repository covers this repository's code and
documentation only. It does not license the original epigenetic clocks,
Biolearn, Biolearn bundled model data, or any third-party coefficient files.
