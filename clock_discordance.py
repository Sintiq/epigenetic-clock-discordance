"""Exploratory clock-discordance analysis; Hannum was trained on GSE40279, so its chrono comparison is circular.

This is not a replication study and not a validation of biological-age accuracy.
The script uses installed Biolearn bundled coefficient data at runtime and does
not redistribute coefficient files.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
import importlib.util
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


RANDOM_SEED = 42
ACCESSION = "GSE40279"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class ClockSpec:
    output_name: str
    biolearn_key: str
    coefficient_file: str
    transform: str
    caveat: str | None = None


CLOCKS: tuple[ClockSpec, ...] = (
    ClockSpec(
        output_name="horvath",
        biolearn_key="Horvathv1",
        coefficient_file="Horvath1.csv",
        transform="horvathv1_anti_trafo_sum_plus_0_696",
        caveat="Horvath training-set independence from GSE40279 is unverified here.",
    ),
    ClockSpec(
        output_name="hannum",
        biolearn_key="Hannum",
        coefficient_file="Hannum.csv",
        transform="linear_sum",
        caveat="Hannum was trained on GSE40279; chronological comparison is circular.",
    ),
    ClockSpec(
        output_name="phenoage",
        biolearn_key="PhenoAge",
        coefficient_file="PhenoAge.csv",
        transform="linear_sum_with_intercept_row",
    ),
)


class StopGate(RuntimeError):
    """Raised when a preflight or scientific-integrity gate fails."""


def _json_float(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def resolve_data_root() -> Path:
    env_value = os.environ.get("GSE40279_DATA_ROOT")
    if not env_value:
        raise StopGate(
            "G1 failed: GSE40279_DATA_ROOT is not set. "
            "Set it to the local raw GSE40279 data directory."
        )
    root = Path(env_value)
    if not root.exists():
        raise StopGate(
            f"G1 failed: GSE40279_DATA_ROOT does not exist: {root}. "
            "Set the env var to the local raw GSE40279 data directory."
        )
    return root


def locate_biolearn_data_dir() -> tuple[str, Path]:
    try:
        import biolearn  # type: ignore
    except Exception as exc:  # pragma: no cover - environment gate
        raise StopGate(f"G2 failed: biolearn is not importable: {exc}") from exc

    version = getattr(biolearn, "__version__", "unknown")
    package_root = Path(biolearn.__file__).resolve().parent
    data_dir = package_root / "data"
    if not data_dir.exists():
        raise StopGate(f"G3 failed: Biolearn data directory not found: {data_dir}")
    return version, data_dir


def optional_gallery_crosscheck_status(biolearn_data_dir: Path) -> dict[str, Any]:
    """Explain whether Biolearn gallery cross-check can run under the no-torch rule.

    Biolearn 0.9.1 imports torch at module import time in biolearn.model, and
    model_gallery imports biolearn.model. The project rule is no torch, so this
    cross-check is intentionally skipped when that dependency path is present.
    """
    package_root = biolearn_data_dir.parent
    model_py = package_root / "model.py"
    torch_spec = importlib.util.find_spec("torch")
    model_source_imports_torch = False
    if model_py.exists():
        first_lines = model_py.read_text(encoding="utf-8", errors="replace").splitlines()[
            :30
        ]
        model_source_imports_torch = any(
            line.strip() == "import torch"
            or line.strip().startswith("from torch ")
            for line in first_lines
        )

    if model_source_imports_torch:
        return {
            "status": "skipped",
            "reason": (
                "installed biolearn.model imports torch at module import time; "
                "biolearn.model_gallery imports biolearn.model; project rule is no torch"
            ),
            "torch_installed": bool(torch_spec is not None),
            "biolearn_model_source": "installed biolearn/model.py",
            "biolearn_model_source_imports_torch": True,
        }

    return {
        "status": "not_attempted",
        "reason": (
            "biolearn.model source did not show a top-level torch import, but "
            "direct coefficient implementation is the primary registered method"
        ),
        "torch_installed": bool(torch_spec is not None),
        "biolearn_model_source": "installed biolearn/model.py",
        "biolearn_model_source_imports_torch": model_source_imports_torch,
    }


def relative_output_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(__file__).resolve().parent).as_posix()
    except ValueError:
        return path.name


def verify_offline_coefficients(data_dir: Path) -> None:
    missing = []
    for spec in CLOCKS:
        path = data_dir / spec.coefficient_file
        if not path.exists() or path.stat().st_size == 0:
            missing.append(str(path))
    if missing:
        raise StopGate(
            "G3 failed: required Biolearn coefficient files are not available offline: "
            + "; ".join(missing)
        )


def load_coefficients(data_dir: Path) -> dict[str, pd.Series]:
    coefficients: dict[str, pd.Series] = {}
    for spec in CLOCKS:
        path = data_dir / spec.coefficient_file
        table = pd.read_csv(path)
        required = {"CpGmarker", "CoefficientTraining"}
        missing_cols = required - set(table.columns)
        if missing_cols:
            raise StopGate(
                f"Coefficient file {path} missing columns: {sorted(missing_cols)}"
            )
        if table["CpGmarker"].duplicated().any():
            dupes = table.loc[table["CpGmarker"].duplicated(), "CpGmarker"].tolist()
            raise StopGate(f"{path.name} has duplicate CpG markers: {dupes[:10]}")
        series = table.set_index("CpGmarker")["CoefficientTraining"].astype("float64")
        coefficients[spec.output_name] = series
    return coefficients


def required_cpgs(coefficients: dict[str, pd.Series]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for spec in CLOCKS:
        for marker in coefficients[spec.output_name].index.astype(str):
            if marker.lower() == "intercept":
                continue
            if marker not in seen:
                seen.add(marker)
                ordered.append(marker)
    return ordered


def load_samples(data_root: Path) -> pd.DataFrame:
    path = data_root / "samples_metadata.parquet"
    if not path.exists() or path.stat().st_size == 0:
        raise StopGate(
            f"Missing local sample metadata cache: {path}. "
            "This script intentionally does not download or infer ages."
        )
    samples = pd.read_parquet(path)
    required = {"sample_id", "age", "source_name"}
    missing = required - set(samples.columns)
    if missing:
        raise StopGate(f"Sample metadata missing columns: {sorted(missing)}")
    samples = samples.copy()
    samples["sample_id"] = samples["sample_id"].astype(str)
    samples["source_name"] = samples["source_name"].astype(str)
    samples["age"] = pd.to_numeric(samples["age"], errors="raise").astype("float64")
    samples = samples.sort_values("sample_id").reset_index(drop=True)
    if samples["sample_id"].duplicated().any():
        raise StopGate("Sample metadata has duplicate sample_id values")
    if samples["source_name"].duplicated().any():
        raise StopGate("Sample metadata has duplicate source_name values")
    return samples


def raw_beta_files(data_root: Path) -> list[Path]:
    files = sorted(data_root.glob(f"{ACCESSION}_average_beta_GSM*.txt.gz"))
    if not files:
        raise StopGate(
            f"G1 failed: no raw full split beta files found under {data_root}"
        )
    if len(files) < 2:
        raise StopGate(
            "G1 failed: found fewer split beta files than expected; "
            f"files={[p.name for p in files]}"
        )
    return files


def load_union_betas(
    data_root: Path,
    samples: pd.DataFrame,
    cpgs: list[str],
    chunksize: int = 50_000,
) -> pd.DataFrame:
    source_to_sample = dict(
        zip(samples["source_name"].astype(str), samples["sample_id"].astype(str))
    )
    wanted = set(cpgs)
    split_frames: list[pd.DataFrame] = []
    observed_sample_columns: set[str] = set()

    for raw_file in raw_beta_files(data_root):
        print(f"Reading {raw_file.name} for {len(wanted)} union CpGs...")
        matched_chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(
            raw_file,
            sep="\t",
            compression="gzip",
            chunksize=chunksize,
            low_memory=False,
        ):
            if "ID_REF" not in chunk.columns:
                raise StopGate(f"{raw_file} missing ID_REF column")
            matched = chunk[chunk["ID_REF"].isin(wanted)].copy()
            if not matched.empty:
                matched_chunks.append(matched)

        if not matched_chunks:
            raise StopGate(f"No required CpGs found in {raw_file.name}")

        split = pd.concat(matched_chunks, ignore_index=True)
        if split["ID_REF"].duplicated().any():
            dupes = split.loc[split["ID_REF"].duplicated(), "ID_REF"].tolist()
            raise StopGate(f"Duplicate CpGs in {raw_file.name}: {dupes[:10]}")

        sample_columns = [column for column in split.columns if column != "ID_REF"]
        unknown_columns = [col for col in sample_columns if col not in source_to_sample]
        if unknown_columns:
            raise StopGate(
                f"{raw_file.name} has beta columns missing from metadata: "
                f"{unknown_columns[:10]}"
            )

        rename_map = {"ID_REF": "cpg"}
        for column in sample_columns:
            rename_map[column] = source_to_sample[column]
            observed_sample_columns.add(source_to_sample[column])

        split = split.rename(columns=rename_map).set_index("cpg")
        split = split.apply(pd.to_numeric, errors="raise").astype("float64")
        split_frames.append(split)
        print(f"  matched_cpgs={len(split)} sample_columns={len(sample_columns)}")

    betas = pd.concat(split_frames, axis=1)
    if betas.columns.duplicated().any():
        dupes = betas.columns[betas.columns.duplicated()].tolist()
        raise StopGate(f"Duplicate sample columns after merge: {dupes[:10]}")

    expected_samples = samples["sample_id"].astype(str).tolist()
    missing_samples = sorted(set(expected_samples) - set(betas.columns.astype(str)))
    extra_samples = sorted(set(betas.columns.astype(str)) - set(expected_samples))
    if missing_samples or extra_samples:
        raise StopGate(
            "Beta/sample metadata mismatch: "
            f"missing_samples={missing_samples[:10]} extra_samples={extra_samples[:10]}"
        )

    betas = betas.reindex(index=cpgs, columns=expected_samples)
    absent_cpgs = [cpg for cpg in cpgs if cpg not in betas.index or betas.loc[cpg].isna().all()]
    if absent_cpgs:
        raise StopGate(
            "Required CpGs absent from raw beta files; refusing to fabricate "
            f"dataset-wide missing values. missing_count={len(absent_cpgs)} "
            f"preview={absent_cpgs[:10]}"
        )
    return betas


def anti_trafo(values: pd.Series | np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    x = np.asarray(values, dtype="float64")
    return np.where(
        x < 0.0,
        (1.0 + adult_age) * np.exp(x) - 1.0,
        (1.0 + adult_age) * x + adult_age,
    )


def clock_accounting(
    coefficients: dict[str, pd.Series], betas: pd.DataFrame
) -> dict[str, dict[str, Any]]:
    accounting: dict[str, dict[str, Any]] = {}
    available = set(betas.index.astype(str))
    for spec in CLOCKS:
        markers = [
            cpg
            for cpg in coefficients[spec.output_name].index.astype(str).tolist()
            if cpg.lower() != "intercept"
        ]
        missing = sorted(set(markers) - available)
        in_betas = betas.reindex(markers)
        sample_level_missing = int(in_betas.isna().sum().sum())
        accounting[spec.output_name] = {
            "biolearn_key": spec.biolearn_key,
            "coefficient_file": spec.coefficient_file,
            "required_cpgs": len(markers),
            "present_cpgs": len(markers) - len(missing),
            "missing_cpgs": missing,
            "missing_pct": (len(missing) / len(markers) * 100.0) if markers else 0.0,
            "sample_level_missing_beta_values": sample_level_missing,
            "imputation_method": (
                "per-CpG dataset mean for sample-level missing beta values; "
                "dataset-wide absent CpGs are not imputed"
            ),
            "transform": spec.transform,
            "caveat": spec.caveat,
        }
    return accounting


def predict_one_clock(
    betas: pd.DataFrame,
    coefficients: pd.Series,
    spec: ClockSpec,
    impute_sample_missing: bool,
) -> pd.Series:
    marker_coeffs = coefficients[
        [idx for idx in coefficients.index if str(idx).lower() != "intercept"]
    ]
    intercept = float(coefficients.get("intercept", 0.0))
    aligned = betas.reindex(marker_coeffs.index.astype(str)).astype("float64")

    absent = aligned.index[aligned.isna().all(axis=1)].tolist()
    if absent:
        raise StopGate(
            f"{spec.output_name}: required CpGs are absent; cannot compute honestly: "
            f"{absent[:10]}"
        )

    if impute_sample_missing:
        row_means = aligned.mean(axis=1, skipna=True)
        if row_means.isna().any():
            bad = row_means[row_means.isna()].index.tolist()
            raise StopGate(f"{spec.output_name}: cannot impute rows with no data: {bad[:10]}")
        aligned = aligned.T.fillna(row_means).T
    elif aligned.isna().any().any():
        raise StopGate(
            f"{spec.output_name}: complete-case path received missing beta values"
        )

    raw_sum = aligned.T.dot(marker_coeffs.astype("float64")) + intercept
    if spec.output_name == "horvath":
        predicted = anti_trafo(raw_sum + 0.696)
    else:
        predicted = raw_sum.to_numpy(dtype="float64")
    return pd.Series(predicted, index=aligned.columns, name=spec.output_name)


def predict_all(
    betas: pd.DataFrame,
    coefficients: dict[str, pd.Series],
    samples: pd.DataFrame,
    impute_sample_missing: bool,
) -> pd.DataFrame:
    predictions = [
        predict_one_clock(betas, coefficients[spec.output_name], spec, impute_sample_missing)
        for spec in CLOCKS
    ]
    frame = pd.concat(predictions, axis=1)
    ages = samples.set_index("sample_id")["age"].astype("float64")
    frame.insert(0, "chrono_age", ages.reindex(frame.index))
    if frame["chrono_age"].isna().any():
        missing = frame.index[frame["chrono_age"].isna()].tolist()
        raise StopGate(f"Predictions missing chronological age for samples: {missing[:10]}")
    frame.index.name = "sample_id"
    return frame.reset_index()


def pairwise_metrics(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    pairs = [("horvath", "hannum"), ("horvath", "phenoage"), ("hannum", "phenoage")]
    out: dict[str, dict[str, float]] = {}
    for left, right in pairs:
        diff = np.abs(frame[left].to_numpy(dtype="float64") - frame[right].to_numpy(dtype="float64"))
        spear = stats.spearmanr(frame[left], frame[right]).statistic
        out[f"{left}_vs_{right}"] = {
            "mean_absolute_difference_years": float(np.mean(diff)),
            "spearman_r": float(spear),
        }
    return out


def horvath_phenoage_rank_flips(frame: pd.DataFrame) -> dict[str, Any]:
    x = frame["horvath"].to_numpy(dtype="float64")
    y = frame["phenoage"].to_numpy(dtype="float64")
    i, j = np.triu_indices(len(frame), k=1)
    dx = x[i] - x[j]
    dy = y[i] - y[j]
    non_tie = (dx != 0.0) & (dy != 0.0)
    products = dx[non_tie] * dy[non_tie]
    concordant = int(np.sum(products > 0.0))
    discordant = int(np.sum(products < 0.0))
    non_tie_pairs = int(non_tie.sum())
    tau_manual = (
        (concordant - discordant) / non_tie_pairs if non_tie_pairs else float("nan")
    )
    tau_scipy = stats.kendalltau(frame["horvath"], frame["phenoage"]).statistic
    return {
        "comparison": "horvath_vs_phenoage",
        "total_pairs": int(len(i)),
        "non_tie_pairs": non_tie_pairs,
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "kendall_tau_manual_no_ties": float(tau_manual),
        "kendall_tau_scipy": float(tau_scipy),
    }


def summarize_mode(frame: pd.DataFrame) -> dict[str, Any]:
    clock_values = frame[["horvath", "hannum", "phenoage"]]
    spread = clock_values.max(axis=1) - clock_values.min(axis=1)
    summary = {
        "n_samples": int(len(frame)),
        "spread_median_years": float(np.median(spread)),
        "spread_p90_years": float(np.percentile(spread, 90)),
        "pairwise": pairwise_metrics(frame),
        "primary_rank_flips": horvath_phenoage_rank_flips(frame),
    }
    return summary


def verdict_from_summary(
    summary: dict[str, Any],
    accounting: dict[str, dict[str, Any]],
) -> str:
    if any(float(info["missing_pct"]) > 5.0 for info in accounting.values()):
        return "low_confidence_methodological"
    median_spread = float(summary["spread_median_years"])
    spearmans = [
        float(pair["spearman_r"]) for pair in summary["pairwise"].values()
    ]
    if median_spread > 5.0 and any(value < 0.90 for value in spearmans):
        return "clock_dependent"
    if median_spread < 2.0 and all(value > 0.95 for value in spearmans):
        return "largely_concordant"
    return "partial"


def write_figure(frame: pd.DataFrame, output_path: Path) -> None:
    h = frame["horvath"].to_numpy(dtype="float64")
    p = frame["phenoage"].to_numpy(dtype="float64")
    chrono = frame["chrono_age"].to_numpy(dtype="float64")

    plt.figure(figsize=(8, 6), dpi=160)
    scatter = plt.scatter(h, p, c=chrono, cmap="viridis", s=18, alpha=0.75, edgecolors="none")
    min_axis = float(np.nanmin([h.min(), p.min()]))
    max_axis = float(np.nanmax([h.max(), p.max()]))
    plt.plot([min_axis, max_axis], [min_axis, max_axis], color="black", linewidth=1, label="y=x")
    slope, intercept, r_value, _, _ = stats.linregress(h, p)
    xs = np.linspace(min_axis, max_axis, 100)
    plt.plot(xs, intercept + slope * xs, color="#b23a48", linewidth=1.2, label="linear fit")
    plt.xlabel("Horvathv1 predicted age")
    plt.ylabel("PhenoAge predicted age")
    plt.title("Clock discordance: Horvathv1 vs PhenoAge on GSE40279")
    plt.legend(frameon=False)
    cb = plt.colorbar(scatter)
    cb.set_label("Chronological age")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def complete_case_betas(betas: pd.DataFrame, cpgs: list[str]) -> pd.DataFrame:
    subset = betas.reindex(cpgs)
    complete_columns = subset.columns[~subset.isna().any(axis=0)].tolist()
    if not complete_columns:
        raise StopGate("No complete-CpG samples available for complete-case metrics")
    return subset.loc[:, complete_columns]


def main() -> int:
    np.random.seed(RANDOM_SEED)
    start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        data_root = resolve_data_root()
        biolearn_version, biolearn_data_dir = locate_biolearn_data_dir()
        verify_offline_coefficients(biolearn_data_dir)
        gallery_crosscheck = optional_gallery_crosscheck_status(biolearn_data_dir)
        coefficients = load_coefficients(biolearn_data_dir)
        cpgs = required_cpgs(coefficients)
        samples = load_samples(data_root)
        betas = load_union_betas(data_root, samples, cpgs)
        accounting = clock_accounting(coefficients, betas)

        imputed_predictions = predict_all(
            betas, coefficients, samples, impute_sample_missing=True
        )
        complete_betas = complete_case_betas(betas, cpgs)
        complete_samples = samples[samples["sample_id"].isin(complete_betas.columns)].copy()
        complete_predictions = predict_all(
            complete_betas, coefficients, complete_samples, impute_sample_missing=False
        )

        imputed_summary = summarize_mode(imputed_predictions)
        complete_summary = summarize_mode(complete_predictions)
        verdict = verdict_from_summary(imputed_summary, accounting)

        predictions_path = RESULTS_DIR / "per_sample_predictions.csv"
        summary_path = RESULTS_DIR / "discordance_summary.json"
        figure_path = RESULTS_DIR / "discordance.png"

        imputed_predictions.to_csv(predictions_path, index=False)
        write_figure(imputed_predictions, figure_path)

        summary = {
            "analysis_type": "exploratory_clock_discordance_not_replication",
            "accession": ACCESSION,
            "data_root": "configured by GSE40279_DATA_ROOT; raw data not redistributed",
            "biolearn_version": biolearn_version,
            "biolearn_data_dir": "installed biolearn package data directory; coefficients not redistributed",
            "clock_definitions_inspected_from": "installed biolearn.model model_definitions",
            "clock_specs": [spec.__dict__ for spec in CLOCKS],
            "n_samples": int(len(imputed_predictions)),
            "n_union_cpgs": int(len(cpgs)),
            "per_clock_cpg_accounting": accounting,
            "optional_biolearn_gallery_crosscheck": gallery_crosscheck,
            "metrics_with_sample_level_imputation": imputed_summary,
            "metrics_complete_observed_samples": complete_summary,
            "verdict_thresholds": {
                "clock_dependent": "median_spread > 5 and any pair Spearman < 0.90",
                "largely_concordant": "median_spread < 2 and all pairs Spearman > 0.95",
                "override": "any clock missing_pct > 5 -> low_confidence_methodological",
            },
            "verdict": verdict,
            "caveats": [
                "Hannum was trained on GSE40279; chronological comparison is circular.",
                "Horvath training-set independence from GSE40279 is unverified here.",
                "No network calls or coefficient redistribution are used by this script.",
                (
                    "Biolearn gallery cross-check is skipped because installed "
                    "biolearn.model imports torch at module import time."
                ),
            ],
            "outputs": {
                "per_sample_predictions_csv": relative_output_path(predictions_path),
                "discordance_summary_json": relative_output_path(summary_path),
                "discordance_png": relative_output_path(figure_path),
            },
            "runtime_seconds": float(time.perf_counter() - start),
        }
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, default=_json_float)

        print("VERDICT:", verdict)
        print("n_samples:", len(imputed_predictions))
        print("n_union_cpgs:", len(cpgs))
        print(
            "median_spread_years:",
            f"{imputed_summary['spread_median_years']:.6f}",
        )
        print("p90_spread_years:", f"{imputed_summary['spread_p90_years']:.6f}")
        hp = imputed_summary["pairwise"]["horvath_vs_phenoage"]
        print(
            "Horvath_vs_PhenoAge MAD:",
            f"{hp['mean_absolute_difference_years']:.6f}",
            "Spearman:",
            f"{hp['spearman_r']:.6f}",
        )
        print(
            "Horvath_vs_PhenoAge discordant_pairs:",
            imputed_summary["primary_rank_flips"]["discordant_pairs"],
        )
        print("Wrote:", predictions_path)
        print("Wrote:", summary_path)
        print("Wrote:", figure_path)
        return 0
    except StopGate as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
