"""Shared helpers for the seller-performance skill tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Base directory for configs (relative to package root)
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = _PACKAGE_ROOT / "configs"
DATA_DIR = _PACKAGE_ROOT / "data"


def _error(code: str, message: str) -> dict:
    """Return a structured error response."""
    return {
        "error": True,
        "code": code,
        "message": message,
        "narrative": f"Error [{code}]: {message}",
    }


def _strip_prefix(df: pd.DataFrame, version_name: str) -> pd.DataFrame:
    """Strip version prefix from column names for cleaner inline JSON output."""
    prefix = f"{version_name}_"
    new_cols = {}
    for col in df.columns:
        if col.startswith(prefix):
            new_cols[col] = col[len(prefix):]
        else:
            new_cols[col] = col
    return df.rename(columns=new_cols)


def _load_config(config_path: str | None = None, config_json: dict | None = None) -> dict | None:
    """Load config from path or inline JSON. Returns None on error."""
    if config_path and config_json:
        return None  # mutually exclusive
    if config_json:
        return config_json
    if config_path:
        # Try relative to CONFIGS_DIR first, then absolute/relative to cwd
        path = Path(config_path)
        if not path.is_absolute():
            # Try relative to package root
            candidate = _PACKAGE_ROOT / config_path
            if candidate.exists():
                path = candidate
            else:
                path = Path(config_path)
        if not path.exists():
            return None
        with open(path, "r") as f:
            return json.load(f)
    return None


def _load_data(
    data_source: str | None = None,
    data_json: list[dict] | None = None,
    n_sellers: int = 200,
    seed: int = 42,
) -> pd.DataFrame | None:
    """Load seller data from source, inline JSON, or generate synthetic data."""
    if data_json:
        return pd.DataFrame(data_json)

    if data_source and data_source != "synthetic":
        path = Path(data_source)
        if not path.is_absolute():
            candidate = _PACKAGE_ROOT / data_source
            if candidate.exists():
                path = candidate
        if not path.exists():
            return None
        return pd.read_csv(path)

    # Generate synthetic data
    return _generate_synthetic(n_sellers=n_sellers, seed=seed)


def _generate_synthetic(n_sellers: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic seller data with realistic correlations."""
    rng = np.random.default_rng(seed)

    n = n_sellers
    seller_ids = [f"SELLER_{i+1:03d}" for i in range(n)]

    # Country distribution weighted toward DE
    countries = rng.choice(
        ["DE", "FR", "IT", "ES", "NL"],
        size=n,
        p=[0.35, 0.25, 0.20, 0.12, 0.08],
    )

    categories = rng.choice(
        ["Electronics", "Fashion", "Home", "Sports"],
        size=n,
        p=[0.30, 0.30, 0.25, 0.15],
    )

    monthly_orders = rng.integers(10, 801, size=n)

    # Base metrics — majority of sellers have healthy-ish values
    return_rate = rng.uniform(0.01, 0.08, size=n)
    negative_rating_pct = rng.uniform(0.005, 0.03, size=n)
    late_shipment_rate = rng.uniform(0.01, 0.10, size=n)
    cancellation_rate = rng.uniform(0.005, 0.04, size=n)
    customer_issue_rate = rng.uniform(0.01, 0.06, size=n)
    response_time_score = rng.uniform(2.5, 5.0, size=n)
    gmv_growth_pct = rng.uniform(-0.1, 0.5, size=n)

    # ~25% "product-issue" profile: high return_rate + negative_rating_pct
    product_issue_mask = rng.random(n) < 0.25
    n_product = product_issue_mask.sum()
    return_rate[product_issue_mask] = rng.uniform(0.10, 0.25, size=n_product)
    negative_rating_pct[product_issue_mask] = rng.uniform(0.04, 0.08, size=n_product)

    # ~20% "fulfillment-issue" profile: high late_shipment_rate + cancellation_rate
    fulfillment_issue_mask = (~product_issue_mask) & (rng.random(n) < 0.27)
    n_fulfill = fulfillment_issue_mask.sum()
    late_shipment_rate[fulfillment_issue_mask] = rng.uniform(0.20, 0.55, size=n_fulfill)
    cancellation_rate[fulfillment_issue_mask] = rng.uniform(0.05, 0.10, size=n_fulfill)

    # Add some noise to customer_issue_rate for fulfillment-issue sellers
    customer_issue_rate[fulfillment_issue_mask] = rng.uniform(0.05, 0.12, size=n_fulfill)

    # Reduce response_time_score for some issue sellers
    low_response_mask = rng.random(n) < 0.15
    response_time_score[low_response_mask] = rng.uniform(1.0, 2.5, size=low_response_mask.sum())

    # Adjust gmv_growth_pct for issue sellers (lower growth)
    gmv_growth_pct[product_issue_mask | fulfillment_issue_mask] -= rng.uniform(
        0.1, 0.4, size=(product_issue_mask | fulfillment_issue_mask).sum()
    )
    gmv_growth_pct = np.clip(gmv_growth_pct, -0.3, 0.8)

    df = pd.DataFrame({
        "seller_id": seller_ids,
        "country": countries,
        "category": categories,
        "monthly_orders": monthly_orders,
        "return_rate": np.round(return_rate, 4),
        "negative_rating_pct": np.round(negative_rating_pct, 4),
        "late_shipment_rate": np.round(late_shipment_rate, 4),
        "cancellation_rate": np.round(cancellation_rate, 4),
        "customer_issue_rate": np.round(customer_issue_rate, 4),
        "response_time_score": np.round(response_time_score, 2),
        "gmv_growth_pct": np.round(gmv_growth_pct, 4),
    })

    return df


# Preset config registry
PRESETS = {
    "emea_v1": "configs/scoring_emea.json",
    "us_v1": "configs/scoring_us.json",
}
