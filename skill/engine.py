"""Self-contained scoring engine — no external deps beyond pandas/numpy."""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Any


def min_max_score(series: pd.Series, good: float, bad: float) -> pd.Series:
    """Scale metric to [0.1, 5.0]; good=best value, bad=worst value."""
    if good == bad:
        return pd.Series(2.55, index=series.index)
    raw = (series - bad) / (good - bad)
    scaled = raw * (5.0 - 0.1) + 0.1
    return scaled.clip(0.1, 5.0)


def _apply_adjustments(df: pd.DataFrame, cfg: dict, level: str, version: str) -> pd.DataFrame:
    """Apply adjustments at the specified level (metric, dimension, composite)."""
    adjustments = cfg.get("adjustments", [])
    for adj in adjustments:
        if adj.get("level") != level:
            continue
        adj_type = adj["type"]
        target = adj["target_score"]

        # Determine the actual column name to adjust
        if level == "metric":
            col = f"_metric_{target}"
        elif level == "dimension":
            col = f"{version}_{target}_score"
        elif level == "composite":
            col = f"{version}_seller_performance_score"
        else:
            continue

        if col not in df.columns:
            continue

        if adj_type == "constant":
            df[col] = df[col] + adj["value"]
        elif adj_type == "category_map":
            mapping = adj["mapping"]
            map_col = adj["column"]
            if map_col in df.columns:
                adj_values = df[map_col].map(mapping).fillna(0.0)
                df[col] = df[col] + adj_values
        elif adj_type == "condition":
            conditions = adj.get("conditions", [])
            mask = pd.Series(True, index=df.index)
            for cond in conditions:
                c_col = cond["column"]
                if c_col not in df.columns:
                    mask = pd.Series(False, index=df.index)
                    break
                op = cond["op"]
                val = cond["value"]
                if op == "<":
                    mask = mask & (df[c_col] < val)
                elif op == "<=":
                    mask = mask & (df[c_col] <= val)
                elif op == ">":
                    mask = mask & (df[c_col] > val)
                elif op == ">=":
                    mask = mask & (df[c_col] >= val)
                elif op == "==":
                    mask = mask & (df[c_col] == val)
                elif op == "!=":
                    mask = mask & (df[c_col] != val)
            df.loc[mask, col] = df.loc[mask, col] + adj["value"]

    return df


def score_sellers(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Config-driven scoring.
    
    cfg keys:
    - version_name: str
    - dimensions: list of {name, metric_cols, weights, performance_weight}
    - thresholds: dict[str, [good, bad]]
    - adjustments: list of adjustment dicts
    - classify_rules: list of classification rule dicts
    
    Returns df with added columns:
    - {version_name}_{dim_name}_score for each dimension
    - {version_name}_seller_performance_score (composite)
    - {version_name}_{dim_name}_drag for each dimension
    - {version_name}_biggest_drag
    - {version_name}_classification
    """
    df = df.copy()
    version = cfg["version_name"]
    dimensions = cfg["dimensions"]
    thresholds = cfg["thresholds"]

    # Phase 1: Score each metric
    for dim in dimensions:
        for metric in dim["metric_cols"]:
            if metric not in df.columns:
                continue
            th = thresholds.get(metric, [0, 1])
            # Convert threshold to list if tuple
            th = list(th)
            good, bad = th[0], th[1]
            col_name = f"_metric_{metric}"
            df[col_name] = min_max_score(df[metric], good, bad)

    # Apply metric-level adjustments
    df = _apply_adjustments(df, cfg, "metric", version)

    # Clip metric scores after adjustments
    metric_cols_all = [f"_metric_{m}" for dim in dimensions for m in dim["metric_cols"]]
    for col in metric_cols_all:
        if col in df.columns:
            df[col] = df[col].clip(0.1, 5.0)

    # Phase 2: Compute dimension scores
    for dim in dimensions:
        dim_name = dim["name"]
        weights = dim["weights"]
        dim_score = pd.Series(0.0, index=df.index)
        total_weight = 0.0
        for metric, w in weights.items():
            col_name = f"_metric_{metric}"
            if col_name in df.columns:
                dim_score += df[col_name] * w
                total_weight += w
        if total_weight > 0:
            dim_score = dim_score / total_weight
        df[f"{version}_{dim_name}_score"] = dim_score

    # Apply dimension-level adjustments
    df = _apply_adjustments(df, cfg, "dimension", version)

    # Clip dimension scores after adjustments
    for dim in dimensions:
        col = f"{version}_{dim['name']}_score"
        if col in df.columns:
            df[col] = df[col].clip(0.1, 5.0)

    # Phase 3: Compute composite score
    composite = pd.Series(0.0, index=df.index)
    total_perf_weight = 0.0
    for dim in dimensions:
        dim_name = dim["name"]
        perf_weight = dim["performance_weight"]
        col = f"{version}_{dim_name}_score"
        if col in df.columns:
            composite += df[col] * perf_weight
            total_perf_weight += perf_weight
    if total_perf_weight > 0:
        composite = composite / total_perf_weight
    df[f"{version}_seller_performance_score"] = composite

    # Apply composite-level adjustments
    df = _apply_adjustments(df, cfg, "composite", version)

    # Clip composite score
    df[f"{version}_seller_performance_score"] = df[f"{version}_seller_performance_score"].clip(0.1, 5.0)

    # Phase 4: Compute drags (composite - dimension_score; negative = drag)
    composite_col = f"{version}_seller_performance_score"
    drag_cols = []
    for dim in dimensions:
        dim_name = dim["name"]
        dim_col = f"{version}_{dim_name}_score"
        drag_col = f"{version}_{dim_name}_drag"
        # Drag = how much this dimension pulls down the composite
        # Lower dimension score relative to composite = bigger drag
        df[drag_col] = df[composite_col] - df[dim_col]
        drag_cols.append((drag_col, dim_name))

    # Biggest drag = dimension with highest positive drag value (most below composite)
    drag_df = pd.DataFrame({name: df[col] for col, name in drag_cols})
    df[f"{version}_biggest_drag"] = drag_df.idxmax(axis=1)

    # Phase 5: Classification
    df = classify_sellers(df, cfg)

    # Clean up temporary metric columns
    temp_cols = [c for c in df.columns if c.startswith("_metric_")]
    df = df.drop(columns=temp_cols)

    return df


def classify_sellers(df: pd.DataFrame, cfg: dict, out_col: str | None = None) -> pd.DataFrame:
    """Apply classify_rules independently. Default out_col = f"{version_name}_classification"."""
    df = df.copy()
    version = cfg["version_name"]
    if out_col is None:
        out_col = f"{version}_classification"

    rules = cfg.get("classify_rules", [])
    # Sort by priority ascending (lower priority number = evaluated first)
    rules_sorted = sorted(rules, key=lambda r: r.get("priority", 999))

    # Initialize all as "healthy"
    df[out_col] = "healthy"

    # For each seller, first matching rule wins
    matched = pd.Series(False, index=df.index)

    for rule in rules_sorted:
        label = rule["label"]
        conditions = rule.get("conditions", [])

        mask = pd.Series(True, index=df.index)
        for cond in conditions:
            c_col = cond["column"]
            if c_col not in df.columns:
                mask = pd.Series(False, index=df.index)
                break
            op = cond["op"]
            val = cond["value"]
            if op == "<":
                mask = mask & (df[c_col] < val)
            elif op == "<=":
                mask = mask & (df[c_col] <= val)
            elif op == ">":
                mask = mask & (df[c_col] > val)
            elif op == ">=":
                mask = mask & (df[c_col] >= val)
            elif op == "==":
                mask = mask & (df[c_col] == val)
            elif op == "!=":
                mask = mask & (df[c_col] != val)

        # Apply only to unmatched sellers
        apply_mask = mask & ~matched
        df.loc[apply_mask, out_col] = label
        matched = matched | apply_mask

    return df


def compare_versions(df: pd.DataFrame, cfg_a: dict, cfg_b: dict) -> pd.DataFrame:
    """
    Score and classify independently with cfg_a and cfg_b, then produce a transition matrix.
    Returns DataFrame with: v1_label, v2_label, seller_count, v1_avg_score, v2_avg_score, score_delta.
    NO look-ahead bias: each config classifies on its own rules.
    """
    version_a = cfg_a["version_name"]
    version_b = cfg_b["version_name"]

    # Score independently
    scored_a = score_sellers(df, cfg_a)
    scored_b = score_sellers(df, cfg_b)

    # Get classifications
    class_a_col = f"{version_a}_classification"
    class_b_col = f"{version_b}_classification"
    score_a_col = f"{version_a}_seller_performance_score"
    score_b_col = f"{version_b}_seller_performance_score"

    combined = pd.DataFrame({
        "v1_label": scored_a[class_a_col],
        "v2_label": scored_b[class_b_col],
        "v1_score": scored_a[score_a_col],
        "v2_score": scored_b[score_b_col],
    })

    # Build transition matrix
    groups = combined.groupby(["v1_label", "v2_label"], as_index=False)
    matrix = groups.agg(
        seller_count=("v1_score", "count"),
        v1_avg_score=("v1_score", "mean"),
        v2_avg_score=("v2_score", "mean"),
    )
    matrix["score_delta"] = matrix["v2_avg_score"] - matrix["v1_avg_score"]
    matrix = matrix.sort_values("seller_count", ascending=False).reset_index(drop=True)

    return matrix
