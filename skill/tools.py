"""9 LLM-callable tools with OpenAI function-calling JSON schemas."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skill.engine import score_sellers, classify_sellers, compare_versions, min_max_score
from skill._util import (
    _error,
    _strip_prefix,
    _load_config,
    _load_data,
    _generate_synthetic,
    PRESETS,
    CONFIGS_DIR,
    _PACKAGE_ROOT,
)


# ─── Tool 0: list_presets ─────────────────────────────────────────────────────

def list_presets() -> dict:
    """Returns list of available built-in configs with dimension names, weights, threshold."""
    results = []
    for name, rel_path in PRESETS.items():
        cfg = _load_config(config_path=rel_path)
        if cfg is None:
            continue
        dims = []
        for d in cfg.get("dimensions", []):
            dims.append({
                "name": d["name"],
                "metric_cols": d["metric_cols"],
                "performance_weight": d["performance_weight"],
            })
        results.append({
            "name": name,
            "config_path": rel_path,
            "dimensions": dims,
            "low_score_threshold": cfg.get("low_score_threshold"),
        })
    return {
        "presets": results,
        "narrative": f"Found {len(results)} built-in presets: {', '.join(r['name'] for r in results)}.",
    }


LIST_PRESETS_SCHEMA = {
    "name": "list_presets",
    "description": "List available built-in scoring config presets with their dimension names, weights, and thresholds.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}


# ─── Tool 1: validate_config ─────────────────────────────────────────────────

def validate_config(config_path: str | None = None, config_json: dict | None = None) -> dict:
    """Validate a scoring configuration."""
    if config_path and config_json:
        return _error("MUTUAL_EXCLUSIVE", "Provide config_path OR config_json, not both.")

    cfg = _load_config(config_path=config_path, config_json=config_json)
    if cfg is None:
        return _error("CONFIG_NOT_FOUND", "Could not load config from the given path or JSON.")

    errors = []
    warnings = []

    # Check required keys
    if "version_name" not in cfg:
        errors.append("Missing required key: version_name")
    if "dimensions" not in cfg:
        errors.append("Missing required key: dimensions")
    if "thresholds" not in cfg:
        errors.append("Missing required key: thresholds")

    n_dimensions = 0
    n_metrics = 0
    n_adjustments = len(cfg.get("adjustments", []))
    n_classify_rules = len(cfg.get("classify_rules", []))
    weight_sum = 0.0
    performance_weight_sum = 0.0

    if "dimensions" in cfg:
        n_dimensions = len(cfg["dimensions"])
        for dim in cfg["dimensions"]:
            if "name" not in dim:
                errors.append("Dimension missing 'name' field")
            if "metric_cols" not in dim:
                errors.append(f"Dimension '{dim.get('name', '?')}' missing metric_cols")
            else:
                n_metrics += len(dim["metric_cols"])
                # Check thresholds exist for each metric
                for m in dim["metric_cols"]:
                    if "thresholds" in cfg and m not in cfg["thresholds"]:
                        warnings.append(f"No threshold defined for metric '{m}'")
            if "weights" in dim:
                weight_sum += sum(dim["weights"].values())
            if "performance_weight" in dim:
                performance_weight_sum += dim["performance_weight"]

    if performance_weight_sum > 0 and abs(performance_weight_sum - 1.0) > 0.01:
        warnings.append(f"Performance weights sum to {performance_weight_sum:.3f}, not 1.0")

    valid = len(errors) == 0
    summary = {
        "n_dimensions": n_dimensions,
        "n_metrics": n_metrics,
        "n_adjustments": n_adjustments,
        "n_classify_rules": n_classify_rules,
        "weight_sum": round(weight_sum, 4),
        "performance_weight_sum": round(performance_weight_sum, 4),
    }

    narrative = f"Config is {'valid' if valid else 'INVALID'}. "
    narrative += f"{n_dimensions} dimensions, {n_metrics} metrics, {n_adjustments} adjustments, {n_classify_rules} classification rules."
    if errors:
        narrative += f" Errors: {'; '.join(errors)}"
    if warnings:
        narrative += f" Warnings: {'; '.join(warnings)}"

    return {
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
        "narrative": narrative,
    }


VALIDATE_CONFIG_SCHEMA = {
    "name": "validate_config",
    "description": "Validate a scoring configuration for completeness and correctness.",
    "parameters": {
        "type": "object",
        "properties": {
            "config_path": {"type": "string", "description": "Path to a JSON config file."},
            "config_json": {"type": "object", "description": "Inline config dict."},
        },
        "required": [],
    },
}


# ─── Tool 2: run_scoring ─────────────────────────────────────────────────────

def run_scoring(
    config_path: str | None = None,
    config_json: dict | None = None,
    data_source: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
    save_csv: bool = False,
    output_dir: str | None = None,
) -> dict:
    """Score sellers using config. Returns summary stats and optionally writes CSV."""
    if config_path and config_json:
        return _error("MUTUAL_EXCLUSIVE", "Provide config_path OR config_json, not both.")

    cfg = _load_config(config_path=config_path, config_json=config_json)
    if cfg is None:
        return _error("CONFIG_NOT_FOUND", "Could not load config.")

    df = _load_data(data_source=data_source, data_json=data_json, n_sellers=n_sellers, seed=seed)
    if df is None:
        return _error("DATA_NOT_FOUND", "Could not load data.")

    version = cfg["version_name"]
    scored = score_sellers(df, cfg)

    score_col = f"{version}_seller_performance_score"
    class_col = f"{version}_classification"
    drag_col = f"{version}_biggest_drag"
    threshold = cfg.get("low_score_threshold", 3.2)

    scores = scored[score_col]
    mean_score = float(scores.mean())
    pct_below = float((scores < threshold).mean())

    classification_counts = scored[class_col].value_counts().to_dict()
    top_drag = scored[drag_col].value_counts().idxmax() if drag_col in scored.columns else None

    distribution = {
        "p10": float(scores.quantile(0.1)),
        "p25": float(scores.quantile(0.25)),
        "p50": float(scores.quantile(0.5)),
        "p75": float(scores.quantile(0.75)),
        "p90": float(scores.quantile(0.9)),
    }

    files_written = {}
    if save_csv:
        out_dir = Path(output_dir) if output_dir else _PACKAGE_ROOT / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{version}_scored.csv"
        scored.to_csv(out_path, index=False)
        files_written["scored_csv"] = str(out_path)

    narrative = (
        f"Scored {len(scored)} sellers with '{version}'. "
        f"Mean score: {mean_score:.2f}, {pct_below*100:.1f}% below threshold ({threshold}). "
        f"Top drag dimension: {top_drag}. "
        f"Classifications: {classification_counts}."
    )

    return {
        "config_name": version,
        "n_sellers": len(scored),
        "threshold": threshold,
        "mean_score": round(mean_score, 4),
        "pct_below_threshold": round(pct_below, 4),
        "classification_counts": classification_counts,
        "top_drag_dimension": top_drag,
        "score_distribution": distribution,
        "files_written": files_written,
        "narrative": narrative,
    }


RUN_SCORING_SCHEMA = {
    "name": "run_scoring",
    "description": "Score sellers using a config. Returns summary statistics and optionally saves scored CSV.",
    "parameters": {
        "type": "object",
        "properties": {
            "config_path": {"type": "string", "description": "Path to config JSON file."},
            "config_json": {"type": "object", "description": "Inline config dict."},
            "data_source": {"type": "string", "description": "'synthetic' (default) or path to CSV."},
            "data_json": {"type": "array", "items": {"type": "object"}, "description": "Inline data as list of dicts."},
            "n_sellers": {"type": "integer", "default": 200, "description": "Number of synthetic sellers."},
            "seed": {"type": "integer", "default": 42, "description": "Random seed for synthetic data."},
            "save_csv": {"type": "boolean", "default": False, "description": "If true, write scored CSV to disk."},
            "output_dir": {"type": "string", "description": "Directory for output files."},
        },
        "required": [],
    },
}


# ─── Tool 3: diagnose_low_scorers ────────────────────────────────────────────

def diagnose_low_scorers(
    config_path: str | None = None,
    config_json: dict | None = None,
    scored_csv_path: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
    threshold: float | None = None,
) -> dict:
    """Diagnose low-scoring sellers: drag breakdown, risk tiers, actionable patterns."""
    if config_path and config_json:
        return _error("MUTUAL_EXCLUSIVE", "Provide config_path OR config_json, not both.")

    cfg = _load_config(config_path=config_path, config_json=config_json)
    if cfg is None:
        return _error("CONFIG_NOT_FOUND", "Could not load config.")

    version = cfg["version_name"]
    score_col = f"{version}_seller_performance_score"
    drag_col = f"{version}_biggest_drag"

    if threshold is None:
        threshold = cfg.get("low_score_threshold", 3.2)

    # Load scored data
    if scored_csv_path:
        path = Path(scored_csv_path)
        if not path.is_absolute():
            candidate = _PACKAGE_ROOT / scored_csv_path
            if candidate.exists():
                path = candidate
        if not path.exists():
            return _error("FILE_NOT_FOUND", f"Scored CSV not found: {scored_csv_path}")
        scored = pd.read_csv(path)

        # Handle both prefixed and stripped column names
        if score_col not in scored.columns:
            # Try without prefix
            stripped_score = "seller_performance_score"
            if stripped_score in scored.columns:
                # Re-add prefix
                prefix = f"{version}_"
                rename_map = {}
                for col in scored.columns:
                    for dim in cfg.get("dimensions", []):
                        dim_name = dim["name"]
                        if col == f"{dim_name}_score":
                            rename_map[col] = f"{prefix}{col}"
                        elif col == f"{dim_name}_drag":
                            rename_map[col] = f"{prefix}{col}"
                    if col == "seller_performance_score":
                        rename_map[col] = f"{prefix}{col}"
                    elif col == "biggest_drag":
                        rename_map[col] = f"{prefix}{col}"
                    elif col == "classification":
                        rename_map[col] = f"{prefix}{col}"
                scored = scored.rename(columns=rename_map)
    else:
        # Score from scratch
        df = _load_data(data_json=data_json, n_sellers=n_sellers, seed=seed)
        if df is None:
            return _error("DATA_NOT_FOUND", "Could not load data.")
        scored = score_sellers(df, cfg)

    if score_col not in scored.columns:
        return _error("COLUMN_NOT_FOUND", f"Score column '{score_col}' not found in data.")

    # Filter low scorers
    low = scored[scored[score_col] < threshold].copy()
    n_low = len(low)

    if n_low == 0:
        return {
            "n_low": 0,
            "threshold": threshold,
            "drag_breakdown": {},
            "risk_tiers": {"severe": 0, "high": 0, "moderate": 0},
            "actionable_patterns": [],
            "narrative": f"No sellers scored below threshold ({threshold}). All sellers are healthy.",
        }

    # Drag breakdown
    drag_breakdown = {}
    if drag_col in low.columns:
        drag_counts = low[drag_col].value_counts()
        total_low = len(low)
        for dim, count in drag_counts.items():
            drag_breakdown[dim] = round(count / total_low, 4)

    # Risk tiers based on score distance from threshold
    severe = int((low[score_col] < threshold - 1.0).sum())
    high = int(((low[score_col] >= threshold - 1.0) & (low[score_col] < threshold - 0.4)).sum())
    moderate = int((low[score_col] >= threshold - 0.4).sum())
    risk_tiers = {"severe": severe, "high": high, "moderate": moderate}

    # Actionable patterns: group by (country, category, biggest_drag)
    actionable_patterns = []
    if drag_col in low.columns and "country" in low.columns and "category" in low.columns:
        groups = low.groupby(["country", "category", drag_col], as_index=False)

        pattern_data = []
        for (country, category, drag_dim), group in groups:
            # Find the representative metric (highest correlation with low score)
            dim_cfg = next((d for d in cfg["dimensions"] if d["name"] == drag_dim), None)
            representative_metric = None
            avg_metric_value = None
            if dim_cfg:
                representative_metric = dim_cfg["metric_cols"][0]
                if representative_metric in group.columns:
                    avg_metric_value = round(float(group[representative_metric].mean()), 4)

            pattern_data.append({
                "country": country,
                "category": category,
                "drag_dimension": drag_dim,
                "seller_count": len(group),
                "representative_metric": representative_metric,
                "avg_metric_value": avg_metric_value,
            })

        # Sort by seller_count desc, take top 5
        pattern_data.sort(key=lambda x: x["seller_count"], reverse=True)
        actionable_patterns = pattern_data[:5]

    narrative = (
        f"Found {n_low} sellers below threshold ({threshold}). "
        f"Risk tiers: {severe} severe, {high} high, {moderate} moderate. "
        f"Top drag dimensions: {drag_breakdown}."
    )

    return {
        "n_low": n_low,
        "threshold": threshold,
        "drag_breakdown": drag_breakdown,
        "risk_tiers": risk_tiers,
        "actionable_patterns": actionable_patterns,
        "narrative": narrative,
    }


DIAGNOSE_LOW_SCORERS_SCHEMA = {
    "name": "diagnose_low_scorers",
    "description": "Diagnose low-scoring sellers: identify drag dimensions, risk tiers, and actionable patterns.",
    "parameters": {
        "type": "object",
        "properties": {
            "config_path": {"type": "string", "description": "Path to config JSON file."},
            "config_json": {"type": "object", "description": "Inline config dict."},
            "scored_csv_path": {"type": "string", "description": "Path to a previously scored CSV file."},
            "data_json": {"type": "array", "items": {"type": "object"}, "description": "Inline data as list of dicts."},
            "n_sellers": {"type": "integer", "default": 200},
            "seed": {"type": "integer", "default": 42},
            "threshold": {"type": "number", "description": "Override low-score threshold."},
        },
        "required": [],
    },
}


# ─── Tool 4: compare_configs ─────────────────────────────────────────────────

def compare_configs(
    config_a_path: str | None = None,
    config_a_json: dict | None = None,
    config_b_path: str | None = None,
    config_b_json: dict | None = None,
    data_source: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
    save_csv: bool = False,
) -> dict:
    """Compare two configs with independent classification (no look-ahead bias)."""
    cfg_a = _load_config(config_path=config_a_path, config_json=config_a_json)
    cfg_b = _load_config(config_path=config_b_path, config_json=config_b_json)

    if cfg_a is None:
        return _error("CONFIG_A_NOT_FOUND", "Could not load config A.")
    if cfg_b is None:
        return _error("CONFIG_B_NOT_FOUND", "Could not load config B.")

    df = _load_data(data_source=data_source, data_json=data_json, n_sellers=n_sellers, seed=seed)
    if df is None:
        return _error("DATA_NOT_FOUND", "Could not load data.")

    version_a = cfg_a["version_name"]
    version_b = cfg_b["version_name"]

    # Score independently
    scored_a = score_sellers(df, cfg_a)
    scored_b = score_sellers(df, cfg_b)

    score_a_col = f"{version_a}_seller_performance_score"
    score_b_col = f"{version_b}_seller_performance_score"
    class_a_col = f"{version_a}_classification"
    class_b_col = f"{version_b}_classification"

    # Transition matrix
    matrix_df = compare_versions(df, cfg_a, cfg_b)
    transition_matrix = matrix_df.to_dict("records")

    # Convert numpy types to Python types
    for row in transition_matrix:
        for k, v in row.items():
            if isinstance(v, (np.integer,)):
                row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                row[k] = round(float(v), 4)

    mean_score_a = float(scored_a[score_a_col].mean())
    mean_score_b = float(scored_b[score_b_col].mean())
    mean_delta = mean_score_b - mean_score_a

    # Fairness summary
    labels_a = scored_a[class_a_col]
    labels_b = scored_b[class_b_col]

    rescued_from_true_low = int(((labels_a == "true_low") & (labels_b != "true_low")).sum())
    newly_flagged_true_low = int(((labels_a != "true_low") & (labels_b == "true_low")).sum())
    pseudo_low_protected = int(((labels_a == "pseudo_low") | (labels_b == "pseudo_low")).sum())
    watchlist_to_healthy = int(((labels_a == "watchlist") & (labels_b == "healthy")).sum())
    total = len(df)
    label_flips = int((labels_a != labels_b).sum())
    label_flip_pct = round(label_flips / total, 4) if total > 0 else 0.0

    fairness_summary = {
        "rescued_from_true_low": rescued_from_true_low,
        "newly_flagged_true_low": newly_flagged_true_low,
        "pseudo_low_protected": pseudo_low_protected,
        "watchlist_to_healthy": watchlist_to_healthy,
        "label_flip_pct": label_flip_pct,
    }

    files_written = {}
    if save_csv:
        out_dir = _PACKAGE_ROOT / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"compare_{version_a}_vs_{version_b}.csv"
        # Merge scored results
        merged = scored_a.copy()
        for col in scored_b.columns:
            if col not in merged.columns:
                merged[col] = scored_b[col]
        merged.to_csv(out_path, index=False)
        files_written["comparison_csv"] = str(out_path)

    narrative = (
        f"Compared '{version_a}' vs '{version_b}' on {total} sellers. "
        f"Mean score: {mean_score_a:.2f} → {mean_score_b:.2f} (Δ={mean_delta:+.2f}). "
        f"Label flip rate: {label_flip_pct*100:.1f}%. "
        f"Rescued from true_low: {rescued_from_true_low}, newly flagged: {newly_flagged_true_low}."
    )

    return {
        "config_a": version_a,
        "config_b": version_b,
        "n_sellers": total,
        "mean_score_a": round(mean_score_a, 4),
        "mean_score_b": round(mean_score_b, 4),
        "mean_delta": round(mean_delta, 4),
        "transition_matrix": transition_matrix,
        "fairness_summary": fairness_summary,
        "matrix_axes": {"rows": version_a, "cols": version_b},
        "files_written": files_written,
        "narrative": narrative,
    }


COMPARE_CONFIGS_SCHEMA = {
    "name": "compare_configs",
    "description": "Compare two scoring configurations with independent classification (no look-ahead bias). Produces transition matrix and fairness summary.",
    "parameters": {
        "type": "object",
        "properties": {
            "config_a_path": {"type": "string", "description": "Path to config A JSON file."},
            "config_a_json": {"type": "object", "description": "Inline config A dict."},
            "config_b_path": {"type": "string", "description": "Path to config B JSON file."},
            "config_b_json": {"type": "object", "description": "Inline config B dict."},
            "data_source": {"type": "string", "description": "'synthetic' or path to CSV."},
            "data_json": {"type": "array", "items": {"type": "object"}, "description": "Inline data."},
            "n_sellers": {"type": "integer", "default": 200},
            "seed": {"type": "integer", "default": 42},
            "save_csv": {"type": "boolean", "default": False},
        },
        "required": [],
    },
}


# ─── Tool 5: segment_analysis ────────────────────────────────────────────────

def segment_analysis(
    config_path: str | None = None,
    config_json: dict | None = None,
    segment_by: str = "country",
    scored_csv_path: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
) -> dict:
    """Analyze seller performance by segment (country, category, or gmv_tier)."""
    if config_path and config_json:
        return _error("MUTUAL_EXCLUSIVE", "Provide config_path OR config_json, not both.")

    cfg = _load_config(config_path=config_path, config_json=config_json)
    if cfg is None:
        return _error("CONFIG_NOT_FOUND", "Could not load config.")

    version = cfg["version_name"]
    score_col = f"{version}_seller_performance_score"
    threshold = cfg.get("low_score_threshold", 3.2)

    # Load or score data
    if scored_csv_path:
        path = Path(scored_csv_path)
        if not path.is_absolute():
            candidate = _PACKAGE_ROOT / scored_csv_path
            if candidate.exists():
                path = candidate
        if not path.exists():
            return _error("FILE_NOT_FOUND", f"CSV not found: {scored_csv_path}")
        scored = pd.read_csv(path)
    else:
        df = _load_data(data_json=data_json, n_sellers=n_sellers, seed=seed)
        if df is None:
            return _error("DATA_NOT_FOUND", "Could not load data.")
        scored = score_sellers(df, cfg)

    if score_col not in scored.columns:
        return _error("COLUMN_NOT_FOUND", f"Score column '{score_col}' not found.")

    # Determine segment column
    if segment_by == "gmv_tier":
        if "monthly_orders" in scored.columns:
            scored["_gmv_tier"] = pd.cut(
                scored["monthly_orders"],
                bins=[0, 50, 200, 500, float("inf")],
                labels=["micro", "small", "medium", "large"],
            )
            seg_col = "_gmv_tier"
        else:
            return _error("COLUMN_NOT_FOUND", "No monthly_orders column for gmv_tier segmentation.")
    elif segment_by in scored.columns:
        seg_col = segment_by
    else:
        return _error("INVALID_SEGMENT", f"Column '{segment_by}' not found in data.")

    # Compute segments
    overall_mean = float(scored[score_col].mean())
    segments = []
    over_indexing = []

    for label, group in scored.groupby(seg_col, observed=True):
        seg_mean = float(group[score_col].mean())
        pct_below = float((group[score_col] < threshold).mean())

        # Find top drag dimension
        drag_col = f"{version}_biggest_drag"
        top_drag = None
        if drag_col in group.columns:
            top_drag = group[drag_col].value_counts().idxmax() if len(group) > 0 else None

        segments.append({
            "label": str(label),
            "n": len(group),
            "mean_score": round(seg_mean, 4),
            "pct_below_threshold": round(pct_below, 4),
            "top_drag": top_drag,
        })

        lift = seg_mean - overall_mean
        if abs(lift) > 0.1:
            over_indexing.append({
                "label": str(label),
                "lift_vs_mean": round(lift, 4),
            })

    # Sort segments by mean score
    segments.sort(key=lambda x: x["mean_score"])
    over_indexing.sort(key=lambda x: abs(x["lift_vs_mean"]), reverse=True)

    narrative = (
        f"Segment analysis by '{segment_by}': {len(segments)} segments. "
        f"Overall mean score: {overall_mean:.2f}. "
        f"Segments with notable lift/drag: {len(over_indexing)}."
    )

    return {
        "segment_by": segment_by,
        "segments": segments,
        "over_indexing": over_indexing,
        "narrative": narrative,
    }


SEGMENT_ANALYSIS_SCHEMA = {
    "name": "segment_analysis",
    "description": "Analyze seller performance by segment (country, category, or gmv_tier).",
    "parameters": {
        "type": "object",
        "properties": {
            "config_path": {"type": "string"},
            "config_json": {"type": "object"},
            "segment_by": {"type": "string", "enum": ["country", "category", "gmv_tier"], "description": "Segment dimension."},
            "scored_csv_path": {"type": "string"},
            "data_json": {"type": "array", "items": {"type": "object"}},
            "n_sellers": {"type": "integer", "default": 200},
            "seed": {"type": "integer", "default": 42},
        },
        "required": ["segment_by"],
    },
}


# ─── Tool 6: seller_detail ───────────────────────────────────────────────────

def seller_detail(
    seller_id: str,
    config_path: str | None = None,
    config_json: dict | None = None,
    scored_csv_path: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
) -> dict:
    """Get detailed score breakdown for a specific seller."""
    cfg = _load_config(config_path=config_path, config_json=config_json)
    if cfg is None:
        return _error("CONFIG_NOT_FOUND", "Could not load config.")

    version = cfg["version_name"]
    score_col = f"{version}_seller_performance_score"
    class_col = f"{version}_classification"
    drag_col = f"{version}_biggest_drag"

    # Load data
    if scored_csv_path:
        path = Path(scored_csv_path)
        if not path.is_absolute():
            candidate = _PACKAGE_ROOT / scored_csv_path
            if candidate.exists():
                path = candidate
        if not path.exists():
            return _error("FILE_NOT_FOUND", f"CSV not found: {scored_csv_path}")
        scored = pd.read_csv(path)
    else:
        df = _load_data(data_json=data_json, n_sellers=n_sellers, seed=seed)
        if df is None:
            return _error("DATA_NOT_FOUND", "Could not load data.")
        scored = score_sellers(df, cfg)

    # Find seller
    if "seller_id" not in scored.columns:
        return _error("COLUMN_NOT_FOUND", "No seller_id column in data.")

    seller_rows = scored[scored["seller_id"] == seller_id]
    if len(seller_rows) == 0:
        return {
            "seller_id": seller_id,
            "found": False,
            "narrative": f"Seller '{seller_id}' not found in the dataset.",
        }

    row = seller_rows.iloc[0]

    # Composite score
    composite = float(row[score_col]) if score_col in scored.columns else None

    # Per-dimension scores
    per_dimension = {}
    drags_per_dim = {}
    for dim in cfg["dimensions"]:
        dim_name = dim["name"]
        dim_score_col = f"{version}_{dim_name}_score"
        dim_drag_col = f"{version}_{dim_name}_drag"
        if dim_score_col in scored.columns:
            per_dimension[dim_name] = round(float(row[dim_score_col]), 4)
        if dim_drag_col in scored.columns:
            drags_per_dim[dim_name] = round(float(row[dim_drag_col]), 4)

    biggest_drag = str(row[drag_col]) if drag_col in scored.columns else None
    classification = str(row[class_col]) if class_col in scored.columns else None

    # Raw metrics
    metric_cols = []
    for dim in cfg["dimensions"]:
        metric_cols.extend(dim["metric_cols"])
    raw_metrics = {}
    for m in set(metric_cols):
        if m in scored.columns:
            val = row[m]
            raw_metrics[m] = round(float(val), 4) if pd.notna(val) else None

    # Add other relevant columns
    for extra in ["country", "category", "monthly_orders", "gmv_growth_pct"]:
        if extra in scored.columns:
            val = row[extra]
            if pd.notna(val):
                raw_metrics[extra] = val if isinstance(val, str) else round(float(val), 4)

    narrative = (
        f"Seller '{seller_id}': composite score {composite:.2f}, classified as '{classification}'. "
        f"Biggest drag: {biggest_drag}. Dimension scores: {per_dimension}."
    )

    return {
        "seller_id": seller_id,
        "found": True,
        "scores": {
            "composite": round(composite, 4) if composite else None,
            "per_dimension": per_dimension,
        },
        "drags": {
            "per_dimension": drags_per_dim,
            "biggest_drag": biggest_drag,
        },
        "classification": classification,
        "raw_metrics": raw_metrics,
        "narrative": narrative,
    }


SELLER_DETAIL_SCHEMA = {
    "name": "seller_detail",
    "description": "Get detailed score breakdown for a specific seller by ID.",
    "parameters": {
        "type": "object",
        "properties": {
            "seller_id": {"type": "string", "description": "The seller ID to look up."},
            "config_path": {"type": "string"},
            "config_json": {"type": "object"},
            "scored_csv_path": {"type": "string"},
            "data_json": {"type": "array", "items": {"type": "object"}},
            "n_sellers": {"type": "integer", "default": 200},
            "seed": {"type": "integer", "default": 42},
        },
        "required": ["seller_id"],
    },
}


# ─── Tool 7: export_config_template ──────────────────────────────────────────

def export_config_template(
    n_dimensions: int = 3,
    dimension_names: list[str] | None = None,
    include_adjustments: bool = True,
    include_classify_rules: bool = True,
    output_path: str | None = None,
) -> dict:
    """Generate a config template JSON with placeholders."""
    if dimension_names is None:
        dimension_names = [f"dimension_{i+1}" for i in range(n_dimensions)]

    dimensions = []
    thresholds = {}
    for name in dimension_names:
        metric_name = f"{name}_metric_1"
        dimensions.append({
            "name": name,
            "metric_cols": [metric_name],
            "weights": {metric_name: 1.0},
            "performance_weight": round(1.0 / len(dimension_names), 4),
        })
        thresholds[metric_name] = [0.02, 0.10]

    template = {
        "version_name": "my_config_v1",
        "dimensions": dimensions,
        "thresholds": thresholds,
    }

    if include_adjustments:
        template["adjustments"] = [
            {
                "type": "constant",
                "target_score": dimensions[0]["metric_cols"][0],
                "level": "metric",
                "value": 0.0,
            }
        ]

    if include_classify_rules:
        template["classify_rules"] = [
            {
                "label": "true_low",
                "priority": 1,
                "conditions": [
                    {"column": "my_config_v1_seller_performance_score", "op": "<", "value": 2.8}
                ],
            },
            {
                "label": "watchlist",
                "priority": 2,
                "conditions": [
                    {"column": "my_config_v1_seller_performance_score", "op": "<", "value": 3.2}
                ],
            },
        ]

    template["low_score_threshold"] = 3.2

    # Optionally write to file
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(template, f, indent=2)

    narrative = (
        f"Generated config template with {len(dimensions)} dimensions "
        f"({', '.join(dimension_names)}). "
        f"{'Saved to ' + output_path if output_path else 'Returned inline.'}"
    )

    return {
        "template": template,
        "output_path": output_path,
        "narrative": narrative,
    }


EXPORT_CONFIG_TEMPLATE_SCHEMA = {
    "name": "export_config_template",
    "description": "Generate a scoring config template with customizable dimensions.",
    "parameters": {
        "type": "object",
        "properties": {
            "n_dimensions": {"type": "integer", "default": 3, "description": "Number of dimensions."},
            "dimension_names": {"type": "array", "items": {"type": "string"}, "description": "Custom dimension names."},
            "include_adjustments": {"type": "boolean", "default": True},
            "include_classify_rules": {"type": "boolean", "default": True},
            "output_path": {"type": "string", "description": "File path to write template."},
        },
        "required": [],
    },
}


# ─── Tool 8: sensitivity_analysis ────────────────────────────────────────────

def sensitivity_analysis(
    param_path: str,
    values: list[float],
    config_path: str | None = None,
    config_json: dict | None = None,
    data_source: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
) -> dict:
    """Run sensitivity sweep on a config parameter."""
    if len(values) > 15:
        return _error("TOO_MANY_VALUES", "Maximum 15 values allowed for sensitivity analysis.")

    cfg = _load_config(config_path=config_path, config_json=config_json)
    if cfg is None:
        return _error("CONFIG_NOT_FOUND", "Could not load config.")

    df = _load_data(data_source=data_source, data_json=data_json, n_sellers=n_sellers, seed=seed)
    if df is None:
        return _error("DATA_NOT_FOUND", "Could not load data.")

    threshold = cfg.get("low_score_threshold", 3.2)
    version = cfg["version_name"]
    score_col = f"{version}_seller_performance_score"
    class_col = f"{version}_classification"

    results = []
    prev_pct = None
    inflection_point = None
    max_delta = 0.0

    for val in sorted(values):
        # Deep copy config and mutate
        cfg_copy = _deep_copy_config(cfg)
        try:
            _set_by_dot_path(cfg_copy, param_path, val)
        except (KeyError, IndexError, TypeError) as e:
            return _error("INVALID_PATH", f"Cannot set param_path '{param_path}': {e}")

        scored = score_sellers(df, cfg_copy)
        if score_col not in scored.columns:
            continue

        mean_score = float(scored[score_col].mean())
        pct_below = float((scored[score_col] < threshold).mean())
        class_counts = scored[class_col].value_counts().to_dict() if class_col in scored.columns else {}

        results.append({
            "value": val,
            "mean_score": round(mean_score, 4),
            "pct_below_threshold": round(pct_below, 4),
            "classification_counts": class_counts,
        })

        # Detect inflection point (largest jump in pct_below)
        if prev_pct is not None:
            delta = abs(pct_below - prev_pct)
            if delta > max_delta:
                max_delta = delta
                inflection_point = {
                    "value": val,
                    "reason": f"Largest change in pct_below_threshold ({delta:.4f}) occurs at value={val}",
                }
        prev_pct = pct_below

    if inflection_point is None and results:
        inflection_point = {
            "value": results[len(results) // 2]["value"],
            "reason": "No significant inflection detected; midpoint selected.",
        }

    narrative = (
        f"Sensitivity sweep on '{param_path}' with {len(values)} values. "
        f"Score range: {results[0]['mean_score']:.2f}–{results[-1]['mean_score']:.2f}. "
        f"Inflection at value={inflection_point['value'] if inflection_point else 'N/A'}."
    )

    return {
        "param_path": param_path,
        "results": results,
        "inflection_point": inflection_point,
        "narrative": narrative,
    }


def _deep_copy_config(cfg: dict) -> dict:
    """Deep copy config, converting any tuples to lists to avoid KeyError."""
    def _convert(obj):
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [_convert(item) for item in obj]
        return obj
    return _convert(cfg)


def _set_by_dot_path(obj: dict, path: str, value: Any) -> None:
    """Set a value in a nested dict/list by dot-path like 'thresholds.return_rate.1'."""
    parts = path.split(".")
    current = obj
    for i, part in enumerate(parts[:-1]):
        if isinstance(current, list):
            idx = int(part)
            current = current[idx]
        elif isinstance(current, dict):
            if part.isdigit():
                # Could be list index inside a dict value
                idx = int(part)
                current = current[idx]
            else:
                current = current[part]
        else:
            raise TypeError(f"Cannot traverse into {type(current)} at part '{part}'")

    # Set the final value
    final_key = parts[-1]
    if isinstance(current, list):
        current[int(final_key)] = value
    elif isinstance(current, dict):
        if final_key.isdigit() and isinstance(current.get(final_key), type(None)):
            # Might be a numeric key in a list context
            current[int(final_key)] = value
        else:
            current[final_key] = value
    else:
        raise TypeError(f"Cannot set value on {type(current)}")


SENSITIVITY_ANALYSIS_SCHEMA = {
    "name": "sensitivity_analysis",
    "description": "Run a sensitivity sweep on a config parameter to see how scoring changes.",
    "parameters": {
        "type": "object",
        "properties": {
            "param_path": {"type": "string", "description": "Dot-path to parameter, e.g. 'thresholds.return_rate.1' or 'dimensions.0.performance_weight'."},
            "values": {"type": "array", "items": {"type": "number"}, "description": "List of values to test (max 15)."},
            "config_path": {"type": "string"},
            "config_json": {"type": "object"},
            "data_source": {"type": "string"},
            "data_json": {"type": "array", "items": {"type": "object"}},
            "n_sellers": {"type": "integer", "default": 200},
            "seed": {"type": "integer", "default": 42},
        },
        "required": ["param_path", "values"],
    },
}


# ─── Registry ────────────────────────────────────────────────────────────────

TOOL_SCHEMAS = {
    "list_presets": LIST_PRESETS_SCHEMA,
    "validate_config": VALIDATE_CONFIG_SCHEMA,
    "run_scoring": RUN_SCORING_SCHEMA,
    "diagnose_low_scorers": DIAGNOSE_LOW_SCORERS_SCHEMA,
    "compare_configs": COMPARE_CONFIGS_SCHEMA,
    "segment_analysis": SEGMENT_ANALYSIS_SCHEMA,
    "seller_detail": SELLER_DETAIL_SCHEMA,
    "export_config_template": EXPORT_CONFIG_TEMPLATE_SCHEMA,
    "sensitivity_analysis": SENSITIVITY_ANALYSIS_SCHEMA,
}

TOOL_FUNCTIONS = {
    "list_presets": list_presets,
    "validate_config": validate_config,
    "run_scoring": run_scoring,
    "diagnose_low_scorers": diagnose_low_scorers,
    "compare_configs": compare_configs,
    "segment_analysis": segment_analysis,
    "seller_detail": seller_detail,
    "export_config_template": export_config_template,
    "sensitivity_analysis": sensitivity_analysis,
}
