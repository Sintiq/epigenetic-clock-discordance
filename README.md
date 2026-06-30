# Epigenetic Clock Discordance

Exploratory clock-discordance / sensitivity analysis on local GSE40279 blood methylation data.
This is not a replication study and not a validation of biological-age accuracy.

The script computes three clocks from Biolearn 0.9.1 bundled coefficient data without redistributing those coefficients:

- Horvathv1, Horvath 2013 353-CpG pan-tissue clock
- Hannum, Hannum 2013 blood clock
- PhenoAge, Levine 2018 clock

Important caveats:

- Hannum was trained on GSE40279, so its chronological-age comparison is circular and its discordance here is dataset-specific.
- Horvath training-set independence from GSE40279 is unverified here; do not assert it.
- This analysis reports agreement/disagreement among clocks on one dataset. It does not decide which clock is biologically correct.

## Inputs

The script reads local raw files from `GSE40279_DATA_ROOT`.
It does not download data and does not copy raw data into this repo.

Expected local files include:

- `GSE40279_average_beta_GSM*.txt.gz`
- `samples_metadata.parquet` from the existing replication repo data preparation

Current local example:

```powershell
$env:GSE40279_DATA_ROOT = "C:\Users\tipan\Desktop\epigenetic-clock-replication\data\raw"
```

## Run

Use the existing conda environment from the replication work:

```powershell
conda activate epi-clock-replication
cd C:\Users\tipan\Desktop\epigenetic-clock-discordance
$env:GSE40279_DATA_ROOT = "C:\Users\tipan\Desktop\epigenetic-clock-replication\data\raw"
python .\clock_discordance.py
```

Generated outputs:

- `results/per_sample_predictions.csv`
- `results/discordance_summary.json`
- `results/discordance.png`

## Method

Primary implementation is direct coefficient multiplication from installed Biolearn bundled CSV files.
No coefficient files are committed here.

The optional Biolearn model-gallery cross-check is intentionally skipped in this environment:
installed `biolearn.model_gallery` imports `biolearn.model`, and installed `biolearn.model.py`
imports `torch` at module import time. The project rule is no torch.

Definitions inspected from installed Biolearn 0.9.1:

- `Horvathv1`: `Horvath1.csv`, transform `anti_trafo(sum + 0.696)`
- `Hannum`: `Hannum.csv`, linear sum
- `PhenoAge`: `PhenoAge.csv`, linear sum with an `intercept` row in the CSV

Metrics are reported twice where possible:

- with per-CpG dataset-mean imputation for sample-level missing beta values;
- complete-observed samples only.

If a required CpG is absent from the raw files, the script stops rather than fabricating a dataset-wide missing value.
