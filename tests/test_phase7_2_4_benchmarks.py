"""Focused automated tests for FIRELINE Phase 7.2.4 benchmarks and report integrity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.phase_7_2_4.runner import (  # noqa: E402
    DEFAULT_JSON_PATH,
    DEFAULT_REPORT_PATH,
    KNOWN_INTEGRITY_LIMITATIONS,
    BenchmarkProfile,
    collect_environment_metadata,
    main,
    measure_repetitions,
    render_markdown_report,
    run_all_benchmarks,
    write_benchmark_artifacts,
)
from benchmarks.phase_7_2_4.scenarios import build_benchmark_scenarios  # noqa: E402
from fireline.contracts.provenance import ProvenanceKind  # noqa: E402
from fireline.simulation.checkpoint import CheckpointBoundary  # noqa: E402


def test_benchmark_scenario_registry_covers_required_fixtures_and_provenance() -> None:
    scenarios = build_benchmark_scenarios()
    expected_keys = {
        "dev64_s01_single_ignition",
        "dev64_s04_multi_ignition_det",
        "dev64_s04_multi_ignition_stoch",
        "stress64_8u_40t_disconnected",
        "coop_2u_burnout_threshold",
        "water_barrier_no_feasible_target",
        "zero_fire_no_ignitions",
    }
    assert set(scenarios.keys()) == expected_keys

    for key, spec in scenarios.items():
        assert spec.scenario_key == key
        assert spec.checkpoint.boundary == CheckpointBoundary.STAGE1_PRE_DISPATCH
        assert spec.checkpoint.completed is False
        assert "NOT real" in spec.provenance_note or "SYNTHETIC" in spec.provenance_note
        for lyr in spec.dataset.layers.values():
            assert lyr.provenance.kind == ProvenanceKind.SYNTHETIC
        if spec.assets is not None:
            assert spec.assets.provenance.kind == ProvenanceKind.SYNTHETIC

    assert scenarios["dev64_s01_single_ignition"].grid_shape == (64, 64)
    assert scenarios["dev64_s04_multi_ignition_det"].grid_shape == (64, 64)
    assert scenarios["dev64_s04_multi_ignition_stoch"].grid_shape == (64, 64)
    assert scenarios["dev64_s04_multi_ignition_stoch"].checkpoint.step_indexed_crn is True
    stress = scenarios["stress64_8u_40t_disconnected"]
    assert stress.grid_shape == (64, 64)
    assert len(stress.dataset.units) == 8
    assert int((stress.checkpoint.current_state.cell_state == 2).sum()) == 40


def test_measure_repetitions_separates_warmup_and_reports_descriptive_stats() -> None:
    calls: list[int] = []

    def _fn() -> int:
        idx = len(calls) + 1
        calls.append(idx)
        return idx

    summary, last_val = measure_repetitions(_fn, warmup_runs=2, measured_runs=3)
    assert len(calls) == 5
    assert last_val == 5
    assert summary["warmup_runs"] == 2
    assert summary["sample_count"] == 3
    assert len(summary["samples_ms"]) == 3
    assert summary["min_ms"] <= summary["median_ms"] <= summary["max_ms"]
    assert summary["min_ms"] <= summary["mean_ms"] <= summary["max_ms"]

    with pytest.raises(ValueError, match="warmup_runs"):
        measure_repetitions(_fn, warmup_runs=-1, measured_runs=1)
    with pytest.raises(ValueError, match="measured_runs"):
        measure_repetitions(_fn, warmup_runs=0, measured_runs=0)


def test_environment_metadata_collection() -> None:
    env = collect_environment_metadata(_REPO_ROOT)
    assert env["python_version"]
    assert env["platform"]
    assert env["dependencies"]["numpy"]
    assert env["dependencies"]["scipy"]
    assert env["dependencies"]["pandas"]
    assert env["dependencies"]["pytest"]
    assert env["git"]["head_commit"] is not None


def test_quick_benchmark_runner_and_cli_reproducibility_and_report_integrity(tmp_path: Path) -> None:
    res_a = run_all_benchmarks(profile=BenchmarkProfile.QUICK, warmup_runs=1, measured_runs=1)

    assert res_a["profile"] == "quick"
    assert res_a["measurement_methodology"]["warmup_runs"] == 1
    assert res_a["measurement_methodology"]["measured_runs"] == 1

    # Reproducibility & invariance assertions
    assert res_a["reproducibility_and_invariance"]["deterministic_repeat_identical"] is True
    assert res_a["reproducibility_and_invariance"]["deterministic_input_order_invariant"] is True
    assert res_a["reproducibility_and_invariance"]["stochastic_crn_repeat_identical"] is True
    assert res_a["reproducibility_and_invariance"]["stochastic_input_order_invariant"] is True
    assert res_a["reproducibility_and_invariance"]["candidate_input_order_invariant"] is True

    # Fail-closed gate assertions
    fg = res_a["fail_closed_gate_checks"]
    assert fg["budget_truncated_rejected_default"] is True
    assert fg["stoch_budget_truncated_rejected_default"] is True
    assert fg["zero_fire_rejected_default"] is True
    assert fg["zero_fire_anchor_incomplete_rejected_even_exploratory"] is True

    # Verify multi-seed stochastic budget truncation avoids partial replications
    eval_a = {r["benchmark_id"]: r for r in res_a["counterfactual_evaluation"]}
    stoch_trunc = eval_a["eval_dev64_s04_stoch_r4_budget_truncated"]
    assert stoch_trunc["budget_truncated"] is True
    assert stoch_trunc["batch_complete"] is False
    assert stoch_trunc["evaluated_candidates_count"] == 2
    assert stoch_trunc["skipped_budget_candidates_count"] == 4
    assert stoch_trunc["total_rollout_calls_executed"] == 8
    assert stoch_trunc["discarded_partial_replications_count"] == 0

    # Run a second independent invocation via the CLI and verify cross-run reproducibility
    jpath_cli = tmp_path / "cli_results.json"
    rpath_cli = tmp_path / "CLI_REPORT.md"
    rc = main(
        [
            "--profile",
            "quick",
            "--warmup-runs",
            "0",
            "--measured-runs",
            "1",
            "--json-out",
            str(jpath_cli),
            "--report-out",
            str(rpath_cli),
        ]
    )
    assert rc == 0
    assert jpath_cli.is_file()
    assert rpath_cli.is_file()
    res_b = json.loads(jpath_cli.read_text(encoding="utf-8"))
    assert render_markdown_report(res_b) == rpath_cli.read_text(encoding="utf-8")

    # Deterministic stability across two separate benchmark invocations
    cgen_a = {r["benchmark_id"]: r for r in res_a["candidate_generation"]}
    cgen_b = {r["benchmark_id"]: r for r in res_b["candidate_generation"]}
    assert set(cgen_a) == set(cgen_b)
    for bid in cgen_a:
        assert cgen_a[bid]["candidates_count"] == cgen_b[bid]["candidates_count"]
        assert cgen_a[bid]["mandatory_anchor_ids"] == cgen_b[bid]["mandatory_anchor_ids"]
        assert cgen_a[bid]["search_mode"] == cgen_b[bid]["search_mode"]

    rank_a = {r["benchmark_id"]: r for r in res_a["ranking_and_statistical_evidence"]}
    rank_b = {r["benchmark_id"]: r for r in res_b["ranking_and_statistical_evidence"]}
    assert set(rank_a) == set(rank_b)
    for bid in rank_a:
        assert rank_a[bid]["official_winner_candidate_id"] == rank_b[bid]["official_winner_candidate_id"]
        assert rank_a[bid]["confirmatory_inference"] == rank_b[bid]["confirmatory_inference"]
        assert rank_a[bid]["holm_rejected_hypotheses"] == rank_b[bid]["holm_rejected_hypotheses"]
        assert rank_a[bid]["operational_certification"] is False
        assert (
            rank_a[bid]["operational_validation_status"]
            == "NOT_VALIDATED_AGAINST_OBSERVED_WILDFIRE_OUTCOMES"
        )

    # Verify non-vacuous Tier 1 asset-exposure discrimination on dev64_s04_multi_ignition_det
    s04_det_rank = rank_a["rank_dev64_s04_det_12c"]
    assert s04_det_rank["effective_asset_tier_enabled"] is True
    s04_crits = [c["newly_exposed_criticality_sum_mean"] for c in s04_det_rank["top_ranked_candidates"]]
    assert s04_crits[0] == 0.0
    assert any(cv is not None and cv > 0.0 for cv in s04_crits)
    assert any(c["deciding_tier"] == "asset_exposure" for c in s04_det_rank["top_ranked_candidates"])

    # Verify 2-unit cooperative coalition ranks #1 on cooperative burnout fixture (10 min vs 20 min)
    coop_rank = rank_a["rank_coop_2u_det"]
    coop_top = coop_rank["top_ranked_candidates"][0]
    assert (
        coop_top["category"] == "COOPERATIVE_COALITION"
        or "COOPERATIVE_COALITION" in coop_top["secondary_categories"]
    )
    assert coop_top["assignments_count"] == 2
    assert coop_top["non_containment_rate"] == 0.0
    assert coop_top["restricted_containment_time_minutes_mean"] == 10.0
    assert any(
        c["assignments_count"] <= 1 and c["restricted_containment_time_minutes_mean"] == 20.0
        for c in coop_rank["top_ranked_candidates"]
    )

    # Verify MC suppression case is suppressed for confirmatory inference
    mc_rank = rank_a["rank_dev64_s04_stoch_r4_mc_suppressed"]
    assert mc_rank["confirmatory_inference"] == "SUPPRESSED"
    assert "MONTE_CARLO_REQUIRED_FOR_HYPOTHESIS" in mc_rank["confirmatory_suppression_reasons"]
    assert mc_rank["monte_carlo_hypothesis_count"] > 0

    # Verify water barrier fixture yields merged anchors and NOT_APPLICABLE_DETERMINISTIC
    wall_cgen = cgen_a["cgen_water_barrier_disconnected"]
    assert wall_cgen["anchors_merged"] is True
    assert wall_cgen["reachable_unit_target_pairs"] == 0
    wall_rank = rank_a["rank_water_barrier_det"]
    assert wall_rank["inference_applicability"] == "NOT_APPLICABLE_DETERMINISTIC"
    assert wall_rank["official_ranking_eligible"] is True

    # Write & verify JSON + Markdown report artifacts
    jpath, rpath = write_benchmark_artifacts(
        res_a,
        json_path=tmp_path / "bench.json",
        report_path=tmp_path / "REPORT.md",
    )
    loaded = json.loads(jpath.read_text(encoding="utf-8"))
    assert loaded["benchmark_suite_version"] == "phase_7_2_4_v1"
    md = rpath.read_text(encoding="utf-8")
    assert "Software correctness:" in md
    assert "Computational performance:" in md
    assert "Synthetic scenario behaviour:" in md
    assert "Statistical evidence under documented assumptions:" in md
    assert "Real-world wildfire validation:" in md
    assert "NOT PERFORMED" in md
    for forbidden in (
        "proven optimal",
        "globally optimal",
        "field approved",
        "operationally approved",
        "real-world accuracy",
        "significant improvement",
        "statistically significant",
    ):
        assert forbidden not in md.lower()
    for lim in KNOWN_INTEGRITY_LIMITATIONS:
        assert lim["id"] in md
    assert "LIMITATION_1_LEGACY_CHECKPOINT_DIGEST" in md
    assert "LIMITATION_2_HYPOTHESIS_RESULT_REENUMERATION" in md


def test_committed_standard_artifacts_exist_and_are_valid() -> None:
    assert DEFAULT_JSON_PATH.is_file(), f"Missing canonical JSON artifact: {DEFAULT_JSON_PATH}"
    assert DEFAULT_REPORT_PATH.is_file(), f"Missing canonical Markdown report: {DEFAULT_REPORT_PATH}"
    payload = json.loads(DEFAULT_JSON_PATH.read_text(encoding="utf-8"))
    assert payload["profile"] == "standard"
    assert payload["measurement_methodology"]["warmup_runs"] == 1
    assert payload["measurement_methodology"]["measured_runs"] == 3
    assert payload["reproducibility_and_invariance"]["deterministic_repeat_identical"] is True
    assert payload["reproducibility_and_invariance"]["deterministic_input_order_invariant"] is True
    assert payload["reproducibility_and_invariance"]["stochastic_crn_repeat_identical"] is True
    assert payload["reproducibility_and_invariance"]["stochastic_input_order_invariant"] is True
    assert payload["reproducibility_and_invariance"]["candidate_input_order_invariant"] is True
    assert payload["fail_closed_gate_checks"]["budget_truncated_rejected_default"] is True
    assert payload["fail_closed_gate_checks"]["stoch_budget_truncated_rejected_default"] is True
    assert payload["fail_closed_gate_checks"]["zero_fire_rejected_default"] is True
    assert (
        payload["fail_closed_gate_checks"]["zero_fire_anchor_incomplete_rejected_even_exploratory"]
        is True
    )
    md = DEFAULT_REPORT_PATH.read_text(encoding="utf-8")
    assert render_markdown_report(payload) == md
    assert "FIRELINE Phase 7.2.4" in md
    assert "Min / Max (ms)" in md
    assert "Eval Med (Min/Max ms)" in md
    assert "LIMITATION_1_LEGACY_CHECKPOINT_DIGEST" in md
    assert "LIMITATION_2_HYPOTHESIS_RESULT_REENUMERATION" in md
