"""Validation gate for direct clock implementations before public packaging.

This script does not rerun the discordance analysis. It validates the generated
predictions and the implementation assumptions using local files only.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_PATH = RESULTS_DIR / "per_sample_predictions.csv"
SUMMARY_PATH = RESULTS_DIR / "discordance_summary.json"
VALIDATION_REPORT_PATH = RESULTS_DIR / "validation_report.json"
ANALYSIS_SCRIPT_PATH = PROJECT_ROOT / "clock_discordance.py"

REFERENCE_HORVATH_R = 0.9183
REFERENCE_HORVATH_ABS_ERROR = 3.856


@dataclass(frozen=True)
class ClockConfig:
    output_name: str
    biolearn_key: str
    coefficient_file: str
    pearson_band: tuple[float | None, float | None]


CLOCKS: tuple[ClockConfig, ...] = (
    ClockConfig("horvath", "Horvathv1", "Horvath1.csv", (0.88, 0.98)),
    ClockConfig("hannum", "Hannum", "Hannum.csv", (0.93, None)),
    ClockConfig("phenoage", "PhenoAge", "PhenoAge.csv", (0.55, 0.88)),
)


class ValidationStop(RuntimeError):
    """Raised when a validation input is missing or malformed."""


def json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    return value


def relative_project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def load_inputs() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not PREDICTIONS_PATH.exists():
        raise ValidationStop(f"Missing predictions file: {PREDICTIONS_PATH}")
    if not SUMMARY_PATH.exists():
        raise ValidationStop(f"Missing discordance summary: {SUMMARY_PATH}")
    predictions = pd.read_csv(PREDICTIONS_PATH)
    required_columns = {"sample_id", "chrono_age", "horvath", "hannum", "phenoage"}
    missing = required_columns - set(predictions.columns)
    if missing:
        raise ValidationStop(f"Predictions missing columns: {sorted(missing)}")
    with SUMMARY_PATH.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    return predictions, summary


def locate_biolearn() -> tuple[str, Path, Path]:
    try:
        import biolearn  # type: ignore
    except Exception as exc:
        raise ValidationStop(f"biolearn is not importable: {exc}") from exc

    version = getattr(biolearn, "__version__", "unknown")
    package_root = Path(biolearn.__file__).resolve().parent
    data_dir = package_root / "data"
    model_py = package_root / "model.py"
    if not data_dir.exists():
        raise ValidationStop(f"Biolearn data directory not found: {data_dir}")
    if not model_py.exists():
        raise ValidationStop(f"Biolearn model.py not found: {model_py}")
    return version, data_dir, model_py


def coefficient_cpgs(data_dir: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for clock in CLOCKS:
        path = data_dir / clock.coefficient_file
        if not path.exists() or path.stat().st_size == 0:
            raise ValidationStop(f"Missing coefficient file: {path}")
        table = pd.read_csv(path)
        required = {"CpGmarker", "CoefficientTraining"}
        missing = required - set(table.columns)
        if missing:
            raise ValidationStop(f"{path.name} missing columns: {sorted(missing)}")
        markers = table["CpGmarker"].astype(str)
        cpgs = set(markers[markers.str.lower() != "intercept"])
        result[clock.output_name] = cpgs
    return result


def coefficient_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        clock.output_name: pd.read_csv(data_dir / clock.coefficient_file)
        for clock in CLOCKS
    }


def pearson(x: pd.Series, y: pd.Series) -> float:
    return float(stats.pearsonr(x.astype(float), y.astype(float)).statistic)


def spearman(x: pd.Series, y: pd.Series) -> float:
    return float(stats.spearmanr(x.astype(float), y.astype(float)).statistic)


def pass_band(value: float, band: tuple[float | None, float | None]) -> bool:
    low, high = band
    if low is not None and value < low:
        return False
    if high is not None and value > high:
        return False
    return True


def regression_gate(predictions: pd.DataFrame) -> dict[str, Any]:
    error = predictions["horvath"].astype(float) - predictions["chrono_age"].astype(float)
    r = pearson(predictions["chrono_age"], predictions["horvath"])
    median_abs = float(np.median(np.abs(error)))
    mean_abs = float(np.mean(np.abs(error)))
    primary_pass = abs(r - REFERENCE_HORVATH_R) < 0.01
    median_match = abs(median_abs - REFERENCE_HORVATH_ABS_ERROR) < 0.2
    mean_match = abs(mean_abs - REFERENCE_HORVATH_ABS_ERROR) < 0.2
    secondary_pass = median_match or mean_match
    matched_metric = (
        "median_absolute_error_years"
        if median_match
        else "mean_absolute_error_years"
        if mean_match
        else None
    )
    return {
        "reference": {
            "pearson_r": REFERENCE_HORVATH_R,
            "abs_error_years": REFERENCE_HORVATH_ABS_ERROR,
            "abs_error_metric_label": "ambiguous_in_prior_notes_mean_vs_median",
        },
        "observed": {
            "pearson_r": r,
            "median_absolute_error_years": median_abs,
            "mean_absolute_error_years": mean_abs,
        },
        "primary_pearson_pass": primary_pass,
        "secondary_abs_error_pass": secondary_pass,
        "matched_abs_error_metric": matched_metric,
        "pass": primary_pass and secondary_pass,
        "reason_if_fail": None
        if (primary_pass and secondary_pass)
        else "pipeline drift / metric mismatch, inspect manually",
    }


def per_clock_sanity(predictions: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for clock in CLOCKS:
        r = pearson(predictions["chrono_age"], predictions[clock.output_name])
        rho = spearman(predictions["chrono_age"], predictions[clock.output_name])
        passed = pass_band(r, clock.pearson_band)
        out[clock.output_name] = {
            "pearson_r": r,
            "spearman_rho": rho,
            "pearson_band": {
                "low": clock.pearson_band[0],
                "high": clock.pearson_band[1],
            },
            "pass": passed,
        }
    return out


def cpg_accounting_gate(
    data_dir: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    cpg_sets = coefficient_cpgs(data_dir)
    theoretical_union = set().union(*cpg_sets.values())
    reported_union = int(summary.get("n_union_cpgs", -1))
    accounting = summary.get("per_clock_cpg_accounting")
    if not isinstance(accounting, dict):
        raise ValidationStop("discordance_summary.json missing per_clock_cpg_accounting")

    per_clock: dict[str, Any] = {}
    absent_union_from_reports: set[str] = set()
    fail_reasons: list[str] = []
    low_confidence = False

    for clock in CLOCKS:
        info = accounting.get(clock.output_name)
        if not isinstance(info, dict):
            fail_reasons.append(f"{clock.output_name}: missing accounting block")
            continue
        missing_cpgs = set(map(str, info.get("missing_cpgs", [])))
        absent_union_from_reports.update(missing_cpgs)
        required = int(info.get("required_cpgs", -1))
        present = int(info.get("present_cpgs", -1))
        missing_pct = float(info.get("missing_pct", np.nan))
        expected_missing_pct = 100.0 * len(missing_cpgs) / required if required > 0 else np.nan
        reconciles = required == present + len(missing_cpgs)
        pct_reconciles = bool(np.isclose(missing_pct, expected_missing_pct, atol=1e-12, rtol=0.0))
        if required != len(cpg_sets[clock.output_name]):
            fail_reasons.append(
                f"{clock.output_name}: required_cpgs {required} != CSV CpG count {len(cpg_sets[clock.output_name])}"
            )
        if not reconciles:
            fail_reasons.append(
                f"{clock.output_name}: required != present + missing_count"
            )
        if not pct_reconciles:
            fail_reasons.append(f"{clock.output_name}: missing_pct does not reconcile")
        if missing_pct > 5.0:
            low_confidence = True
            fail_reasons.append(f"{clock.output_name}: missing_pct > 5")
        per_clock[clock.output_name] = {
            "required_cpgs": required,
            "present_cpgs": present,
            "missing_cpg_count": len(missing_cpgs),
            "missing_pct": missing_pct,
            "expected_missing_pct": expected_missing_pct,
            "sample_level_missing_beta_values": int(
                info.get("sample_level_missing_beta_values", -1)
            ),
            "required_matches_csv": required == len(cpg_sets[clock.output_name]),
            "required_present_missing_reconciles": reconciles,
            "missing_pct_reconciles": pct_reconciles,
        }

    expected_reported_union = len(theoretical_union - absent_union_from_reports)
    union_reconciles = reported_union == expected_reported_union
    if not union_reconciles:
        fail_reasons.append(
            f"reported union {reported_union} != expected present union {expected_reported_union}"
        )

    return {
        "theoretical_required_union_size": len(theoretical_union),
        "reported_n_union_cpgs": reported_union,
        "absent_union_from_clock_reports_count": len(absent_union_from_reports),
        "expected_reported_union_size": expected_reported_union,
        "union_reconciles": union_reconciles,
        "per_clock": per_clock,
        "missingness_override_evaluated": all(
            "missing_pct" in accounting.get(clock.output_name, {}) for clock in CLOCKS
        ),
        "low_confidence_methodological": low_confidence,
        "pass": not fail_reasons,
        "fail_reasons": fail_reasons,
    }


def extract_definition_block(model_source: str, key: str) -> str:
    pattern = re.compile(rf'^\s*"{re.escape(key)}":\s*\{{', re.MULTILINE)
    match = pattern.search(model_source)
    if not match:
        raise ValidationStop(f"Biolearn model definition key not found: {key}")
    start = match.start()
    lines = model_source[start:].splitlines()
    # These clock definitions are short and adjacent. A bounded window avoids
    # writing a fragile Python-dict parser for lambdas.
    return "\n".join(lines[:35])


def count_occurrences(text: str, needle: str) -> int:
    return text.count(needle)


def formula_definition_gate(
    data_dir: Path,
    model_py: Path,
) -> dict[str, Any]:
    model_source = model_py.read_text(encoding="utf-8", errors="replace")
    analysis_source = ANALYSIS_SCRIPT_PATH.read_text(encoding="utf-8", errors="replace")
    tables = coefficient_tables(data_dir)
    fail_reasons: list[str] = []

    blocks = {clock.biolearn_key: extract_definition_block(model_source, clock.biolearn_key) for clock in CLOCKS}

    def has_intercept(clock_name: str) -> bool:
        markers = tables[clock_name]["CpGmarker"].astype(str).str.lower()
        return bool((markers == "intercept").any())

    def intercept_count(clock_name: str) -> int:
        markers = tables[clock_name]["CpGmarker"].astype(str).str.lower()
        return int((markers == "intercept").sum())

    horvath_block = blocks["Horvathv1"]
    hannum_block = blocks["Hannum"]
    phenoage_block = blocks["PhenoAge"]

    horvath_checks = {
        "biolearn_uses_file": '"file": "Horvath1.csv"' in horvath_block,
        "biolearn_transform_sum_plus_0_696": "anti_trafo(sum + 0.696)" in horvath_block,
        "csv_intercept_rows": intercept_count("horvath"),
        "analysis_applies_plus_0_696": "anti_trafo(raw_sum + 0.696)" in analysis_source,
        "analysis_plus_0_696_occurrences": count_occurrences(analysis_source, "0.696"),
    }
    if not horvath_checks["biolearn_uses_file"]:
        fail_reasons.append("Horvathv1 model definition does not reference Horvath1.csv")
    if not horvath_checks["biolearn_transform_sum_plus_0_696"]:
        fail_reasons.append("Horvathv1 model definition does not show anti_trafo(sum + 0.696)")
    if horvath_checks["csv_intercept_rows"] != 0:
        fail_reasons.append("Horvath1.csv unexpectedly contains an intercept row")
    if not horvath_checks["analysis_applies_plus_0_696"]:
        fail_reasons.append("Direct implementation does not show anti_trafo(raw_sum + 0.696)")

    hannum_checks = {
        "biolearn_uses_file": '"file": "Hannum.csv"' in hannum_block,
        "biolearn_has_explicit_transform": "transform" in hannum_block,
        "csv_intercept_rows": intercept_count("hannum"),
        "analysis_default_intercept_zero_present": 'coefficients.get("intercept", 0.0)' in analysis_source,
    }
    if not hannum_checks["biolearn_uses_file"]:
        fail_reasons.append("Hannum model definition does not reference Hannum.csv")
    if hannum_checks["biolearn_has_explicit_transform"]:
        fail_reasons.append("Hannum model definition unexpectedly has explicit transform")
    if hannum_checks["csv_intercept_rows"] != 0:
        fail_reasons.append("Hannum.csv unexpectedly contains an intercept row")
    if not hannum_checks["analysis_default_intercept_zero_present"]:
        fail_reasons.append("Direct implementation does not show default intercept 0.0")

    phenoage_checks = {
        "biolearn_uses_file": '"file": "PhenoAge.csv"' in phenoage_block,
        "biolearn_has_explicit_transform": "transform" in phenoage_block,
        "csv_intercept_rows": intercept_count("phenoage"),
        "analysis_excludes_intercept_from_markers": 'str(idx).lower() != "intercept"' in analysis_source,
        "analysis_reads_intercept_once": 'coefficients.get("intercept", 0.0)' in analysis_source,
    }
    if not phenoage_checks["biolearn_uses_file"]:
        fail_reasons.append("PhenoAge model definition does not reference PhenoAge.csv")
    if phenoage_checks["biolearn_has_explicit_transform"]:
        fail_reasons.append("PhenoAge model definition unexpectedly has explicit transform")
    if phenoage_checks["csv_intercept_rows"] != 1:
        fail_reasons.append("PhenoAge.csv must contain exactly one intercept row")
    if not phenoage_checks["analysis_excludes_intercept_from_markers"]:
        fail_reasons.append("Direct implementation does not clearly exclude intercept from CpG markers")
    if not phenoage_checks["analysis_reads_intercept_once"]:
        fail_reasons.append("Direct implementation does not clearly read CSV intercept")

    # This is a conservative provenance summary, not a proof by execution.
    intercept_provenance = {
        "horvath": {
            "source": "model_definition_constant_plus_0_696",
            "csv_intercept_rows": horvath_checks["csv_intercept_rows"],
            "applied_count_assessment": "once_if_direct_code_path_unchanged",
        },
        "hannum": {
            "source": "none_zero_intercept",
            "csv_intercept_rows": hannum_checks["csv_intercept_rows"],
            "applied_count_assessment": "zero_explicit_intercept",
        },
        "phenoage": {
            "source": "csv_intercept_row",
            "csv_intercept_rows": phenoage_checks["csv_intercept_rows"],
            "applied_count_assessment": "once_if_direct_code_path_unchanged",
        },
    }

    return {
        "biolearn_model_source": "installed biolearn/model.py",
        "checks": {
            "horvath": horvath_checks,
            "hannum": hannum_checks,
            "phenoage": phenoage_checks,
        },
        "intercept_provenance": intercept_provenance,
        "pass": not fail_reasons,
        "fail_reasons": fail_reasons,
    }


def offset_vs_scatter(predictions: pd.DataFrame) -> dict[str, Any]:
    pairs = [("horvath", "hannum"), ("horvath", "phenoage"), ("hannum", "phenoage")]
    out: dict[str, Any] = {}
    for left, right in pairs:
        diff = predictions[left].astype(float) - predictions[right].astype(float)
        mean_signed = float(diff.mean())
        mad = float(np.abs(diff).mean())
        ratio = abs(mean_signed) / mad if mad else float("nan")
        flag = None
        if (left, right) == ("horvath", "phenoage"):
            flag = (
                "mostly_offset_absolute_spread_likely_calibration_driven"
                if ratio > 0.7
                else "mostly_scatter_absolute_spread_not_mostly_constant_offset"
            )
        out[f"{left}_vs_{right}"] = {
            "mean_signed_difference_left_minus_right_years": mean_signed,
            "mean_absolute_difference_years": mad,
            "abs_mean_signed_over_mad": ratio,
            "flag": flag,
        }
    return out


def independent_crosscheck_status(model_py: Path) -> dict[str, Any]:
    source = model_py.read_text(encoding="utf-8", errors="replace")
    first_lines = source.splitlines()[:30]
    model_source_imports_torch = any(
        line.strip() == "import torch" or line.strip().startswith("from torch ")
        for line in first_lines
    )
    torch_spec = importlib.util.find_spec("torch")
    if model_source_imports_torch:
        return {
            "status": "skipped",
            "reason": (
                "PhenoAge/Hannum absolute calibration UNVALIDATED by independent "
                "Biolearn model because installed biolearn.model imports torch "
                "at module import time."
            ),
            "torch_installed": bool(torch_spec is not None),
            "biolearn_model_source_imports_torch": True,
            "biolearn_model_source": "installed biolearn/model.py",
        }
    return {
        "status": "not_attempted",
        "reason": (
            "biolearn.model did not show top-level torch import, but no safe "
            "no-torch gallery execution path is implemented in this validation script."
        ),
        "torch_installed": bool(torch_spec is not None),
        "biolearn_model_source_imports_torch": False,
        "biolearn_model_source": "installed biolearn/model.py",
    }


def overall_verdict(
    regression: dict[str, Any],
    sanity: dict[str, Any],
    cpg: dict[str, Any],
    formula: dict[str, Any],
    offset: dict[str, Any],
    crosscheck: dict[str, Any],
) -> str:
    gates_pass = (
        regression["pass"]
        and all(clock["pass"] for clock in sanity.values())
        and cpg["pass"]
        and formula["pass"]
        and not cpg["low_confidence_methodological"]
    )
    if not gates_pass:
        return "FAIL"

    hp_flag = offset["horvath_vs_phenoage"]["flag"]
    crosscheck_validated = crosscheck.get("status") == "validated"
    not_mostly_offset = hp_flag != "mostly_offset_absolute_spread_likely_calibration_driven"
    if crosscheck_validated and not_mostly_offset:
        return "VALIDATED"
    return "VALIDATED_RANKING_ONLY"


def main() -> int:
    try:
        predictions, summary = load_inputs()
        biolearn_version, data_dir, model_py = locate_biolearn()

        regression = regression_gate(predictions)
        sanity = per_clock_sanity(predictions)
        cpg = cpg_accounting_gate(data_dir, summary)
        formula = formula_definition_gate(data_dir, model_py)
        offset = offset_vs_scatter(predictions)
        crosscheck = independent_crosscheck_status(model_py)
        verdict = overall_verdict(regression, sanity, cpg, formula, offset, crosscheck)

        report = {
            "validation_type": "implementation_validation_gate_before_publication",
            "overall_verdict": verdict,
            "biolearn_version": biolearn_version,
            "inputs": {
                "predictions_csv": relative_project_path(PREDICTIONS_PATH),
                "discordance_summary_json": relative_project_path(SUMMARY_PATH),
            },
            "regression_test": regression,
            "per_clock_sanity_vs_chrono": sanity,
            "cpg_accounting": cpg,
            "formula_definition_check": formula,
            "offset_vs_scatter": offset,
            "independent_crosscheck": crosscheck,
            "interpretation": {
                "VALIDATED_RANKING_ONLY": (
                    "Rank-discordance claims are safer than absolute-spread claims; "
                    "absolute spread needs caveat if cross-check is skipped or offset-driven."
                ),
                "VALIDATED": (
                    "All gates and independent cross-check passed; absolute and rank "
                    "discordance claims are both better supported."
                ),
                "FAIL": "Do not publish; inspect failed gates first.",
            },
        }

        with VALIDATION_REPORT_PATH.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=json_default)

        print("OVERALL_VERDICT:", verdict)
        print(
            "Horvath regression:",
            "PASS" if regression["pass"] else "FAIL",
            "r=",
            f"{regression['observed']['pearson_r']:.6f}",
            "median_abs=",
            f"{regression['observed']['median_absolute_error_years']:.6f}",
            "mean_abs=",
            f"{regression['observed']['mean_absolute_error_years']:.6f}",
            "matched=",
            regression["matched_abs_error_metric"],
        )
        for clock_name, values in sanity.items():
            print(
                f"{clock_name} sanity:",
                "PASS" if values["pass"] else "FAIL",
                "Pearson=",
                f"{values['pearson_r']:.6f}",
                "Spearman=",
                f"{values['spearman_rho']:.6f}",
            )
        print(
            "CpG union:",
            "PASS" if cpg["pass"] else "FAIL",
            "reported=",
            cpg["reported_n_union_cpgs"],
            "expected=",
            cpg["expected_reported_union_size"],
        )
        hp_offset = offset["horvath_vs_phenoage"]
        print(
            "Horvath_vs_PhenoAge offset/scatter:",
            hp_offset["flag"],
            "ratio=",
            f"{hp_offset['abs_mean_signed_over_mad']:.6f}",
        )
        print("Independent cross-check:", crosscheck["status"], "-", crosscheck["reason"])
        print("Wrote:", VALIDATION_REPORT_PATH)
        return 0 if verdict != "FAIL" else 1
    except ValidationStop as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
