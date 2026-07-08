"""Pytest suite for seller-performance skill tools."""

import sys
from pathlib import Path

# Ensure skill package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from skill.tools import (
    list_presets,
    validate_config,
    run_scoring,
    diagnose_low_scorers,
    compare_configs,
    segment_analysis,
    seller_detail,
    export_config_template,
    sensitivity_analysis,
    TOOL_SCHEMAS,
    TOOL_FUNCTIONS,
)


EMEA_CONFIG = "configs/scoring_emea.json"
US_CONFIG = "configs/scoring_us.json"


class TestListPresets:
    def test_returns_list_with_presets(self):
        result = list_presets()
        assert "presets" in result
        assert len(result["presets"]) >= 2

    def test_presets_have_required_keys(self):
        result = list_presets()
        for preset in result["presets"]:
            assert "name" in preset
            assert "dimensions" in preset
            assert "low_score_threshold" in preset


class TestValidateConfig:
    def test_valid_config(self):
        result = validate_config(config_path=EMEA_CONFIG)
        assert result["valid"] is True
        assert len(result["errors"]) == 0

    def test_missing_dimension(self):
        bad_cfg = {
            "version_name": "bad_v1",
            "thresholds": {"metric_a": [0.01, 0.10]},
        }
        result = validate_config(config_json=bad_cfg)
        assert result["valid"] is False
        assert len(result["errors"]) > 0

    def test_summary_fields(self):
        result = validate_config(config_path=EMEA_CONFIG)
        summary = result["summary"]
        assert summary["n_dimensions"] == 3
        assert summary["n_metrics"] == 6


class TestRunScoring:
    def test_mean_score_range(self):
        result = run_scoring(config_path=EMEA_CONFIG, seed=42)
        assert 2.0 <= result["mean_score"] <= 4.5

    def test_pct_below_threshold(self):
        result = run_scoring(config_path=EMEA_CONFIG, seed=42)
        assert result["pct_below_threshold"] < 0.5

    def test_has_narrative(self):
        result = run_scoring(config_path=EMEA_CONFIG, seed=42)
        assert "narrative" in result
        assert len(result["narrative"]) > 0

    def test_save_csv_writes_file(self, tmp_path):
        result = run_scoring(
            config_path=EMEA_CONFIG,
            seed=42,
            save_csv=True,
            output_dir=str(tmp_path),
        )
        assert "scored_csv" in result["files_written"]
        csv_path = result["files_written"]["scored_csv"]
        assert Path(csv_path).exists()

    def test_classification_counts(self):
        result = run_scoring(config_path=EMEA_CONFIG, seed=42)
        assert "classification_counts" in result
        assert isinstance(result["classification_counts"], dict)


class TestDiagnoseLowScorers:
    def test_drag_breakdown_keys(self):
        result = diagnose_low_scorers(config_path=EMEA_CONFIG, seed=42)
        assert "drag_breakdown" in result
        # Should have keys from the config dimensions
        for key in result["drag_breakdown"]:
            assert key in ["quality", "fulfillment", "service"]

    def test_actionable_patterns_is_list(self):
        result = diagnose_low_scorers(config_path=EMEA_CONFIG, seed=42)
        assert "actionable_patterns" in result
        assert isinstance(result["actionable_patterns"], list)

    def test_with_scored_csv_path(self, tmp_path):
        # First score and save
        score_result = run_scoring(
            config_path=EMEA_CONFIG,
            seed=42,
            save_csv=True,
            output_dir=str(tmp_path),
        )
        csv_path = score_result["files_written"]["scored_csv"]

        # Then diagnose from saved CSV
        result = diagnose_low_scorers(
            config_path=EMEA_CONFIG,
            scored_csv_path=csv_path,
        )
        assert "error" not in result
        assert "n_low" in result
        assert "drag_breakdown" in result


class TestCompareConfigs:
    def test_transition_matrix_columns(self):
        result = compare_configs(
            config_a_path=EMEA_CONFIG,
            config_b_path=US_CONFIG,
            seed=42,
        )
        assert "transition_matrix" in result
        matrix = result["transition_matrix"]
        assert len(matrix) > 0
        assert "v1_label" in matrix[0]
        assert "v2_label" in matrix[0]

    def test_fairness_summary_keys(self):
        result = compare_configs(
            config_a_path=EMEA_CONFIG,
            config_b_path=US_CONFIG,
            seed=42,
        )
        assert "fairness_summary" in result
        assert "rescued_from_true_low" in result["fairness_summary"]


class TestSegmentAnalysis:
    def test_returns_segments_list(self):
        result = segment_analysis(
            config_path=EMEA_CONFIG,
            segment_by="country",
            seed=42,
        )
        assert "segments" in result
        assert isinstance(result["segments"], list)
        assert len(result["segments"]) > 0
        seg = result["segments"][0]
        assert "label" in seg
        assert "mean_score" in seg

    def test_category_segment(self):
        result = segment_analysis(
            config_path=EMEA_CONFIG,
            segment_by="category",
            seed=42,
        )
        assert len(result["segments"]) == 4  # Electronics, Fashion, Home, Sports


class TestSellerDetail:
    def test_known_seller(self):
        result = seller_detail(
            seller_id="SELLER_001",
            config_path=EMEA_CONFIG,
            seed=42,
        )
        assert result["found"] is True
        assert "scores" in result
        assert "drags" in result
        assert "classification" in result

    def test_unknown_seller(self):
        result = seller_detail(
            seller_id="SELLER_999",
            config_path=EMEA_CONFIG,
            seed=42,
        )
        assert result["found"] is False


class TestSensitivityAnalysis:
    def test_returns_inflection_point(self):
        result = sensitivity_analysis(
            param_path="thresholds.return_rate.1",
            values=[0.08, 0.10, 0.12, 0.15, 0.20],
            config_path=EMEA_CONFIG,
            seed=42,
        )
        assert "inflection_point" in result
        assert result["inflection_point"] is not None

    def test_max_values_enforced(self):
        result = sensitivity_analysis(
            param_path="thresholds.return_rate.1",
            values=list(range(20)),
            config_path=EMEA_CONFIG,
            seed=42,
        )
        assert result.get("error") is True
        assert result["code"] == "TOO_MANY_VALUES"


class TestRegistry:
    def test_schema_count(self):
        assert len(TOOL_SCHEMAS) == 9

    def test_function_count(self):
        assert len(TOOL_FUNCTIONS) == 9

    def test_all_schemas_have_name(self):
        for name, schema in TOOL_SCHEMAS.items():
            assert "name" in schema
            assert "parameters" in schema
