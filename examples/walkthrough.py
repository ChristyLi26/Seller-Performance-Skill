"""End-to-end walkthrough: load config → score → diagnose → compare."""

import sys
import json
from pathlib import Path

# Ensure the package is importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skill.tools import (
    list_presets,
    validate_config,
    run_scoring,
    diagnose_low_scorers,
    compare_configs,
    segment_analysis,
)


def pp(data: dict) -> None:
    """Pretty-print a dict as JSON."""
    print(json.dumps(data, indent=2, default=str))


def main():
    print("=" * 60)
    print("STEP 1: List Available Presets")
    print("=" * 60)
    result = list_presets()
    pp(result)
    print()

    print("=" * 60)
    print("STEP 2: Validate EMEA Config")
    print("=" * 60)
    result = validate_config(config_path="configs/scoring_emea.json")
    pp(result)
    print()

    print("=" * 60)
    print("STEP 3: Run Scoring (EMEA v1, seed=42, save CSV)")
    print("=" * 60)
    scoring_result = run_scoring(
        config_path="configs/scoring_emea.json",
        seed=42,
        save_csv=True,
    )
    pp(scoring_result)
    print()

    # Get the scored CSV path for next step
    scored_csv = scoring_result.get("files_written", {}).get("scored_csv")

    print("=" * 60)
    print("STEP 4: Diagnose Low Scorers")
    print("=" * 60)
    if scored_csv:
        diag_result = diagnose_low_scorers(
            config_path="configs/scoring_emea.json",
            scored_csv_path=scored_csv,
        )
    else:
        diag_result = diagnose_low_scorers(
            config_path="configs/scoring_emea.json",
            seed=42,
        )
    pp(diag_result)
    print()

    print("=" * 60)
    print("STEP 5: Compare EMEA v1 vs US v1")
    print("=" * 60)
    compare_result = compare_configs(
        config_a_path="configs/scoring_emea.json",
        config_b_path="configs/scoring_us.json",
        seed=42,
    )
    pp(compare_result)
    print()

    print("=" * 60)
    print("STEP 6: Segment Analysis by Country")
    print("=" * 60)
    seg_result = segment_analysis(
        config_path="configs/scoring_emea.json",
        segment_by="country",
        seed=42,
    )
    pp(seg_result)
    print()

    print("=" * 60)
    print("✅ Walkthrough complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
