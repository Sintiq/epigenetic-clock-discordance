# Results

## Headline Result

On one public whole-blood DNA methylation dataset (GSE40279, n = 656, ages
19-101, Illumina 450K), three widely used epigenetic clocks were run on the same
samples and compared:

- Horvath (2013)
- Hannum (2013)
- PhenoAge / Levine (2018)

They agree on most pairwise age rankings but disagree on a meaningful minority.
Between Horvath and PhenoAge, 31,718 out of 214,840 person-pairs flip in who is
ranked older. That is about 14.8% of pairs.

Rank metrics:

- Horvath vs PhenoAge Spearman rho: 0.8836
- Horvath vs PhenoAge Kendall tau: 0.7047
- Concordant pairs: 183,122
- Discordant pairs: 31,718

They also report different absolute ages for the same person:

- Median spread across the three clocks: 13.24 years
- 90th percentile spread: 19.96 years
- Horvath vs PhenoAge mean absolute difference: 6.70 years

However, the absolute-age gap is mostly systematic offset/scale difference, not
random scatter:

- `abs(mean signed difference) / mean absolute difference = 0.8295`
- Validation flag: `mostly_offset_absolute_spread_likely_calibration_driven`

Plain version: the clocks mostly agree on who is older, but not on how old. The
"how old" gap is partly driven by clock scale and construct differences, so the
absolute-age spread should not be framed as measurement error.

## Validation Gate

The internal validation script reports:

```text
OVERALL_VERDICT: VALIDATED_RANKING_ONLY
```

That status is intentional. It means:

- Ranking-discordance claims are the safest claim.
- Absolute-age differences are reported, but with a calibration caveat.
- This is not a full independent validation of Hannum and PhenoAge numerical
  calibration.

Key gate results:

| Check | Result |
| --- | --- |
| Horvath regression vs prior replication | PASS |
| Horvath Pearson r vs chronological age | 0.9183 |
| Horvath median absolute error | 3.8563 years |
| Hannum Pearson r vs chronological age | 0.9461 |
| PhenoAge Pearson r vs chronological age | 0.8521 |
| CpG union accounting | PASS |
| Formula/intercept provenance | PASS |
| Independent Biolearn gallery cross-check | SKIPPED: requires torch |

Note: Hannum's chronological-age correlation is shown with a circularity caveat
because Hannum was trained on GSE40279.

## CpG and Missingness Accounting

Biolearn coefficient files were read from the installed package at runtime.
Coefficient files are not committed to this repository.

| Clock | Required CpGs | Present CpGs | Dataset-level missing CpGs | Sample-level missing beta values |
| --- | ---: | ---: | ---: | ---: |
| Horvath | 353 | 353 | 0 | 0 |
| Hannum | 71 | 71 | 0 | 0 |
| PhenoAge | 513 | 513 | 0 | 0 |

The union across the three clocks is 889 CpGs. Imputed metrics and
complete-observed metrics matched because there were no missing beta values in
the extracted union-CpG matrix.

## What This Does Not Show

- Not that epigenetic clocks are unreliable or noisy.
- Not that any clock is more correct.
- No ground-truth biological age is available here, so this is not an accuracy
  study.
- Not that your epigenetic age has a +/-13-year error bar.
- Not a validation or invalidation of consumer health, longevity, or biological
  age claims.
- Not generalizable beyond GSE40279 whole blood on the 450K array.
- Not independent evidence for Hannum's accuracy on this dataset, because Hannum
  was trained on GSE40279.

## Limitations

- Single dataset, tissue, and platform: GSE40279 whole blood on Illumina 450K.
- Hannum circularity: Hannum was trained on GSE40279, so its behavior here is
  not independent of the data.
- Independent numerical cross-check skipped: the installed Biolearn version used
  in this run (0.9.1) imports torch through `biolearn.model`, and this project
  intentionally does not install or use torch.
- Absolute spread is calibration-sensitive: Horvath vs PhenoAge is flagged as
  mostly offset-driven.
- Exploratory, not clinical: this is a sensitivity check on model disagreement,
  not a clinical or behavioral claim.

## Files

- `clock_discordance.py`: computes predictions and discordance metrics.
- `validate_clocks.py`: validates implementation assumptions and reports
  `VALIDATED_RANKING_ONLY`.
- `results/discordance_summary.json`: machine-readable analysis summary.
- `results/validation_report.json`: machine-readable validation report.
- `results/discordance.png`: Horvath vs PhenoAge scatter.

## License Scope

The repository license covers this repository's code and documentation only. It
does not license the original epigenetic clocks, Biolearn, Biolearn bundled model
data, or any third-party coefficient files.
