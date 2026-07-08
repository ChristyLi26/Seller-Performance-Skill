# seller-performance-skill

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![pytest](https://img.shields.io/badge/tests-pytest-green)
![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)

A self-contained, config-driven LLM skill for seller performance scoring, root-cause diagnosis, and configuration comparison. Works with any marketplace or e-commerce platform — just bring your own data and config.

## Scoring Math

### Min-Max Normalization

Each metric is scaled to `[0.1, 5.0]` using configured "good" and "bad" thresholds:

```
raw = (metric_value - bad) / (good - bad)
score = raw × (5.0 - 0.1) + 0.1
score = clip(score, 0.1, 5.0)
```

- `good` = ideal value (e.g., 2% return rate)
- `bad` = worst acceptable value (e.g., 12% return rate)

### Dimension Score

Weighted average of metric scores within a dimension:

```
dimension_score = Σ(metric_score × metric_weight) / Σ(metric_weight)
```

### Composite Score

Weighted average of dimension scores:

```
composite = Σ(dimension_score × performance_weight) / Σ(performance_weight)
```

### Drag Definition

Drag measures how much a dimension pulls down the composite:

```
drag = composite_score - dimension_score
```

Positive drag = dimension is below composite (dragging it down). The dimension with the highest drag is the "biggest drag."

## Quick Start

```bash
# Install in development mode
pip install -e ".[dev]"

# Run the walkthrough demo
python examples/walkthrough.py

# Run tests
python -m pytest tests/ -v
```

## How to Use with Any LLM

```python
from skill.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS

# Register tools with OpenAI function-calling
tools = [{"type": "function", "function": schema} for schema in TOOL_SCHEMAS.values()]

# In your LLM loop, call tools by name:
tool_name = "run_scoring"
result = TOOL_FUNCTIONS[tool_name](config_path="configs/scoring_emea.json", seed=42)
```

### OpenAI Function-Calling Example

```python
import openai

client = openai.OpenAI()

tools = [{"type": "function", "function": s} for s in TOOL_SCHEMAS.values()]

response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Score my sellers and tell me who's at risk"}],
    tools=tools,
)

# When the model calls a tool:
call = response.choices[0].message.tool_calls[0]
fn = TOOL_FUNCTIONS[call.function.name]
result = fn(**json.loads(call.function.arguments))
```

## Bring Your Own Data

Your CSV needs these columns (names must match your config's `metric_cols`):

| Column | Description | Example Range |
|--------|-------------|---------------|
| `seller_id` | Unique identifier | SELLER_001 |
| `country` | Market / region | DE, FR, US |
| `category` | Product category | Electronics |
| `monthly_orders` | Order volume | 10–800 |
| `return_rate` | Quality return rate | 0.01–0.25 |
| `negative_rating_pct` | Negative review rate | 0.005–0.08 |
| `late_shipment_rate` | Late delivery rate | 0.01–0.55 |
| `cancellation_rate` | Seller cancellation rate | 0.005–0.10 |
| `customer_issue_rate` | CS ticket rate | 0.01–0.12 |
| `response_time_score` | Support speed (higher=better) | 1.0–5.0 |

## Config Format Reference

```json
{
  "version_name": "my_config_v1",
  "dimensions": [
    {
      "name": "quality",
      "metric_cols": ["return_rate", "negative_rating_pct"],
      "weights": {"return_rate": 0.6, "negative_rating_pct": 0.4},
      "performance_weight": 0.4
    }
  ],
  "thresholds": {
    "return_rate": [0.02, 0.12],
    "negative_rating_pct": [0.01, 0.06]
  },
  "adjustments": [
    {"type": "category_map", "target_score": "return_rate", "level": "metric", "column": "category", "mapping": {"Fashion": 0.3}}
  ],
  "classify_rules": [
    {"label": "true_low", "priority": 1, "conditions": [{"column": "my_config_v1_seller_performance_score", "op": "<", "value": 2.8}]}
  ],
  "low_score_threshold": 3.2
}
```

### Adjustment Types

| Type | Level | Description |
|------|-------|-------------|
| `constant` | metric/dimension/composite | Add fixed value |
| `category_map` | metric/dimension/composite | Look up column value in mapping, add result |
| `condition` | metric/dimension/composite | Evaluate conditions (AND), add value if all true |

### Classification

Rules are evaluated in priority order (ascending). First matching rule wins. Unmatched sellers = "healthy".

## Project Structure

```
seller-performance-skill/
├── skill/engine.py      — Self-contained scoring engine
├── skill/tools.py       — 9 LLM-callable tools
├── skill/_util.py       — Shared helpers
├── configs/             — Preset scoring configs
├── data/                — Sample synthetic data
├── tests/               — Pytest suite
├── examples/            — Walkthrough demo
├── SKILL.md             — LLM-facing skill specification
└── README.md            — This file
```

## License

MIT
