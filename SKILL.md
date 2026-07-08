---
name: seller-performance-analyzer
description: >
  Config-driven seller performance scoring and root-cause diagnosis for any marketplace or e-commerce platform.
  Use when the user wants to: score sellers on composite health metrics, diagnose why sellers score low,
  compare two scoring configurations, analyze seller health by segment (country/category/size),
  drill into a single seller, design or validate a scoring config, or run sensitivity sweeps.
  Supports any set of metrics via JSON config — not tied to any specific platform or internal system.
  Triggers on: seller score, seller performance, merchant health, seller risk tier, weighted drag,
  seller classification, low-score cohort, scoring framework, seller fairness adjustments,
  category benchmark, return rate analysis, fulfillment performance.
---

# Seller Performance Analyzer — LLM Skill Spec

## When to Use

- User wants to **score** sellers on composite health metrics
- User asks **why** a seller or cohort is scoring low (root-cause / drag analysis)
- User wants to **compare** two scoring algorithms / configs
- User wants to see performance **by segment** (country, category, GMV tier)
- User wants to **drill into** a specific seller's score breakdown
- User needs to **design** or **validate** a new scoring config
- User wants to run a **sensitivity sweep** on a threshold or weight

## When NOT to Use

- One-off SQL queries against a database (use a data tool)
- Tasks unrelated to seller/merchant performance scoring
- Real-time monitoring or alerting (this is an analytical tool)
- Tasks requiring access to production seller data without user providing it

## Typical 6-Step Workflow

1. **Discover** → `list_presets()` — see available configs
2. **Validate** → `validate_config(config_path=...)` — check config is well-formed
3. **Score** → `run_scoring(config_path=..., save_csv=True)` — score all sellers
4. **Diagnose** → `diagnose_low_scorers(scored_csv_path=...)` — root-cause low scorers
5. **Compare** → `compare_configs(config_a_path=..., config_b_path=...)` — A/B transition matrix
6. **Drill / Sweep** → `seller_detail(...)` or `sensitivity_analysis(...)` — deep-dive

## Cross-Tool Conventions

- **Inline-first**: All tools return inline JSON; file writes are opt-in via `save_csv`
- **Config source**: Every tool accepts `config_path` (str) OR `config_json` (dict) — mutually exclusive
- **Data source**: Tools accept `data_source` ("synthetic" | file path), `data_json` (inline list), or default to synthetic
- **`narrative` field**: Every response includes a human-readable narrative summary
- **Structured errors**: `{"error": true, "code": "...", "message": "...", "narrative": "..."}`
- **Version-prefixed columns on disk**: Saved CSVs keep `{version}_{dim}_score` column names
- **Clean names in inline JSON**: Inline responses use clean field names without version prefix

---

## Tool Reference

### Tool 0: `list_presets`

**Description**: List available built-in scoring presets.

**Parameters**: None

**Returns**:
```json
{
  "presets": [{"name": "emea_v1", "dimensions": [...], "low_score_threshold": 3.2}],
  "narrative": "..."
}
```

---

### Tool 1: `validate_config`

**Description**: Check a scoring config for correctness.

**Parameters**:
- `config_path` (str, optional)
- `config_json` (dict, optional)

**Returns**:
```json
{
  "valid": true,
  "errors": [],
  "warnings": [],
  "summary": {"n_dimensions": 3, "n_metrics": 6, ...},
  "narrative": "..."
}
```

---

### Tool 2: `run_scoring`

**Description**: Score sellers using a config. Returns summary stats.

**Key Parameters**:
- `config_path` / `config_json`
- `data_source`: "synthetic" (default) | CSV path
- `data_json`: inline data as list of dicts
- `n_sellers`, `seed`
- `save_csv` (bool), `output_dir` (str)

**Returns**:
```json
{
  "config_name": "emea_v1",
  "n_sellers": 200,
  "mean_score": 3.21,
  "pct_below_threshold": 0.32,
  "classification_counts": {"healthy": 120, "true_low": 30, ...},
  "top_drag_dimension": "quality",
  "score_distribution": {"p10": 2.1, "p25": 2.8, "p50": 3.3, "p75": 3.9, "p90": 4.3},
  "files_written": {"scored_csv": "/path/to/emea_v1_scored.csv"},
  "narrative": "..."
}
```

---

### Tool 3: `diagnose_low_scorers`

**Description**: Root-cause analysis for low-scoring sellers.

**Key Parameters**:
- `config_path` / `config_json`
- `scored_csv_path` (optional — reads back a previously scored CSV)
- `threshold` (override)

**Returns**:
```json
{
  "n_low": 64,
  "threshold": 3.2,
  "drag_breakdown": {"quality": 0.45, "fulfillment": 0.40, "service": 0.15},
  "risk_tiers": {"severe": 12, "high": 25, "moderate": 27},
  "actionable_patterns": [
    {"country": "DE", "category": "Fashion", "drag_dimension": "quality", "seller_count": 8, ...}
  ],
  "narrative": "..."
}
```

---

### Tool 4: `compare_configs`

**Description**: Compare two configs with independent classification (no look-ahead bias).

**Key Parameters**:
- `config_a_path` / `config_a_json`
- `config_b_path` / `config_b_json`
- `data_source`, `data_json`, `n_sellers`, `seed`, `save_csv`

**Returns**:
```json
{
  "config_a": "emea_v1",
  "config_b": "us_v1",
  "mean_score_a": 3.21,
  "mean_score_b": 3.18,
  "mean_delta": -0.03,
  "transition_matrix": [{"v1_label": "healthy", "v2_label": "healthy", "seller_count": 95, ...}],
  "fairness_summary": {"rescued_from_true_low": 5, "newly_flagged_true_low": 3, ...},
  "narrative": "..."
}
```

---

### Tool 5: `segment_analysis`

**Description**: Analyze performance by segment.

**Key Parameters**:
- `segment_by`: "country" | "category" | "gmv_tier"
- `config_path` / `config_json`

**Returns**:
```json
{
  "segment_by": "country",
  "segments": [{"label": "DE", "n": 70, "mean_score": 3.15, "pct_below_threshold": 0.35, "top_drag": "quality"}],
  "over_indexing": [{"label": "NL", "lift_vs_mean": 0.25}],
  "narrative": "..."
}
```

---

### Tool 6: `seller_detail`

**Description**: Detailed score breakdown for one seller.

**Key Parameters**:
- `seller_id` (required)
- `config_path` / `config_json`

**Returns**:
```json
{
  "seller_id": "SELLER_042",
  "found": true,
  "scores": {"composite": 2.85, "per_dimension": {"quality": 1.9, "fulfillment": 3.5, "service": 4.1}},
  "drags": {"per_dimension": {"quality": 0.95, ...}, "biggest_drag": "quality"},
  "classification": "true_low",
  "raw_metrics": {"return_rate": 0.18, ...},
  "narrative": "..."
}
```

---

### Tool 7: `export_config_template`

**Description**: Generate a blank config template.

**Key Parameters**:
- `n_dimensions`, `dimension_names`
- `include_adjustments`, `include_classify_rules`
- `output_path` (optional)

**Returns**: `{"template": {...}, "narrative": "..."}`

---

### Tool 8: `sensitivity_analysis`

**Description**: Sweep a parameter to find inflection points.

**Key Parameters**:
- `param_path`: dot-path like `"thresholds.return_rate.1"`
- `values`: list of floats (max 15)

**Returns**:
```json
{
  "param_path": "thresholds.return_rate.1",
  "results": [{"value": 0.08, "mean_score": 3.45, "pct_below_threshold": 0.22, ...}],
  "inflection_point": {"value": 0.12, "reason": "Largest change in pct_below_threshold..."},
  "narrative": "..."
}
```
