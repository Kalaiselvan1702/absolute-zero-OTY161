"""Pure, deterministic rollout-metric extraction and weight-free lexicographic objectives."""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from fireline.contracts.grid import GridSpec
from fireline.contracts.provenance import ProvenanceKind
from fireline.optimization.contracts import (
    DEFAULT_OBJECTIVE_FLOAT_TOL,
    METRIC_UNITS,
    OBJECTIVE_SCHEMA_VERSION,
    TRAVEL_DISTANCE_EPS_M,
    AssetExposureEvaluationStatus,
    ComparisonContext,
    ContainmentStatus,
    LexicographicObjectiveKey,
    RolloutMetricRecord,
    compute_asset_catalogue_digest,
    compute_grid_identity,
    require_finite_non_negative_float,
    require_non_negative_int,
    resolve_asset_catalogue_provenance_label,
)
from fireline.prediction.assets import AssetDataset, rasterize_assets_to_grid
from fireline.simulation.checkpoint import (
    ASSET_EXPOSURE_EVALUATED,
    CausalMode,
    RolloutOutcome,
    SimulationCheckpoint,
)
from fireline.simulation.events import CompletionReason
from fireline.simulation.state import CellState

_CONSISTENCY_ABS_TOL: float = 1e-6


def build_comparison_context(
    checkpoint: SimulationCheckpoint,
    grid: GridSpec,
    *,
    assets: AssetDataset | None = None,
    evaluation_horizon_steps: int | None = None,
    causal_mode: CausalMode | None = None,
    forbid_synthetic_assets: bool = False,
    objective_schema_version: str = OBJECTIVE_SCHEMA_VERSION,
) -> ComparisonContext:
    """Build the immutable comparison-context identity for one decision boundary."""
    if not checkpoint.checkpoint_digest:
        raise ValueError("SimulationCheckpoint is missing required checkpoint_digest.")
    if evaluation_horizon_steps is None:
        h_steps = max(0, int(checkpoint.original_horizon_steps - checkpoint.next_step_index))
    else:
        h_val = require_non_negative_int(evaluation_horizon_steps, "evaluation_horizon_steps")
        assert h_val is not None
        h_steps = h_val
    eff_causal = checkpoint.causal_mode if causal_mode is None else causal_mode
    return ComparisonContext(
        checkpoint_digest=checkpoint.checkpoint_digest,
        grid_identity=compute_grid_identity(grid),
        start_step=checkpoint.next_step_index,
        evaluation_horizon_steps=h_steps,
        causal_mode=eff_causal,
        asset_catalogue_digest=compute_asset_catalogue_digest(assets),
        asset_provenance_kind=resolve_asset_catalogue_provenance_label(assets),
        forbid_synthetic_assets=bool(forbid_synthetic_assets),
        objective_schema_version=objective_schema_version,
    )


def evaluate_exposed_asset_ids(
    assets: AssetDataset,
    ever_ignited_mask: np.ndarray,
    grid: GridSpec,
    *,
    forbid_synthetic_assets: bool = False,
) -> frozenset[str]:
    """Compute exposed asset IDs using the exact spatial semantics of engine.py.

    Matches `engine._evaluate_rollout_asset_exposure`: an asset is exposed iff any
    cell in its buffered footprint (falling back to direct footprint if buffer is
    empty) overlaps `ever_ignited_mask`. Reuses `rasterize_assets_to_grid`.
    """
    mask = np.asarray(ever_ignited_mask, dtype=bool)
    if mask.shape != grid.shape:
        raise ValueError(
            f"ever_ignited_mask shape {mask.shape} does not match grid shape {grid.shape}."
        )
    rast = rasterize_assets_to_grid(assets, grid, forbid_synthetic=forbid_synthetic_assets)
    exposed: list[str] = []
    for rec in sorted(assets.records, key=lambda r: r.asset_id):
        fp_cells = rast.per_asset_footprints.get(rec.asset_id, ())
        buf_cells = rast.per_asset_buffers.get(rec.asset_id, ())
        eval_cells = buf_cells if buf_cells else fp_cells
        if any(bool(mask[r, c]) for r, c in eval_cells):
            exposed.append(rec.asset_id)
    return frozenset(exposed)


def _assets_contain_synthetic(assets: AssetDataset) -> bool:
    return bool(
        assets.provenance.is_synthetic or any(r.provenance.is_synthetic for r in assets.records)
    )


def _assets_contain_unknown_provenance(assets: AssetDataset) -> bool:
    return bool(
        assets.provenance.kind == ProvenanceKind.UNKNOWN
        or any(r.provenance.kind == ProvenanceKind.UNKNOWN for r in assets.records)
    )


def _classify_containment(
    rollout: RolloutOutcome,
    checkpoint: SimulationCheckpoint,
) -> tuple[ContainmentStatus, float | None, list[str]]:
    """Classify containment strictly relative to checkpoint elapsed time."""
    warnings: list[str] = []
    if rollout.end_elapsed_minutes < rollout.start_elapsed_minutes:
        raise ValueError(
            f"Rollout end_elapsed_minutes ({rollout.end_elapsed_minutes}) < "
            f"start_elapsed_minutes ({rollout.start_elapsed_minutes})."
        )
    early_stop_enabled = bool(checkpoint.config.early_stop)

    if rollout.steps_executed == 0:
        warnings.append(
            "ZERO_STEP_ROLLOUT_NOT_CONTAINMENT: rollout executed 0 steps; "
            "containment cannot be claimed."
        )
        return ContainmentStatus.NO_ROLLOUT_EXECUTED, None, warnings

    if rollout.completion_reason == CompletionReason.EXTINGUISHED_NO_ACTIVE_FIRE:
        if not early_stop_enabled:
            warnings.append(
                "INDETERMINATE_CONTAINMENT_EARLY_STOP_DISABLED: completion reason reported "
                "extinction while checkpoint.config.early_stop=False."
            )
            return ContainmentStatus.NOT_DETERMINABLE, None, warnings
        t_contain = float(rollout.end_elapsed_minutes - rollout.start_elapsed_minutes)
        if rollout.causal_mode == CausalMode.CAUSAL_ONLY:
            warnings.append(
                "CAUSAL_CONTAINMENT_EXCLUDES_UNREVEALED_FUTURE_IGNITIONS: all currently "
                "active fire and persisting fronts known to the simulation extinguished "
                "within horizon; future external ignitions are not ruled out."
            )
        return ContainmentStatus.CONTAINED_WITHIN_HORIZON, t_contain, warnings

    if rollout.completion_reason == CompletionReason.HORIZON_REACHED:
        if not early_stop_enabled and rollout.burning_cells == 0:
            warnings.append(
                "EARLY_STOP_DISABLED_CONTAINMENT_INDETERMINATE: final burning count is 0, "
                "but early_stop=False prevents inferring exact containment time or "
                "absence of persisting fronts."
            )
            return ContainmentStatus.NOT_DETERMINABLE, None, warnings
        if rollout.burning_cells == 0 and early_stop_enabled:
            warnings.append(
                "ZERO_BURNING_CELLS_NOT_EXTINGUISHED: burning count reached 0 at horizon "
                "without EXTINGUISHED_NO_ACTIVE_FIRE, indicating a persisting detached "
                "front or pending scheduled ignition remained active."
            )
        return ContainmentStatus.NOT_CONTAINED_WITHIN_HORIZON, None, warnings

    if rollout.completion_reason == CompletionReason.WEATHER_INPUT_EXHAUSTED:
        warnings.append(
            "WEATHER_INPUT_EXHAUSTED_IN_LOOKAHEAD: counterfactual rollout halted at "
            "unavailable/non-causal weather step; containment cannot be verified over full horizon."
        )
        return ContainmentStatus.NOT_DETERMINABLE, None, warnings

    warnings.append(
        f"UNKNOWN_COMPLETION_REASON: {rollout.completion_reason!r} mapped to NOT_DETERMINABLE."
    )
    return ContainmentStatus.NOT_DETERMINABLE, None, warnings


def _compute_travel_distance_delta_m(
    rollout: RolloutOutcome,
    checkpoint: SimulationCheckpoint,
    *,
    require_cost_tier: bool = False,
) -> tuple[float | None, list[str]]:
    """Compute geometric rollout travel distance sum(d_end - d_checkpoint) in metres.

    Hardening rules:
        - Validates checkpoint and final unit keys match their `AgentRuntimeState.unit_id`.
        - Always rejects unexpected extra unit IDs absent from the checkpoint.
        - Rejects missing final unit states when `require_cost_tier=True`; otherwise
          marks distance unavailable (`None`) and disables the cost tier.
        - Rejects negative accumulated-distance regressions strictly below
          `-TRAVEL_DISTANCE_EPS_M`; snaps only tiny noise in `[-TRAVEL_DISTANCE_EPS_M, 0)`
          deterministically to `0.0` with an explicit warning.
    """
    warnings: list[str] = []
    if not rollout.agents_enabled:
        if require_cost_tier:
            raise ValueError(
                "require_cost_tier=True cannot be satisfied when rollout.agents_enabled=False."
            )
        warnings.append("TRAVEL_DISTANCE_UNAVAILABLE_AGENTS_DISABLED")
        return None, warnings
    if checkpoint.controller_snapshot is None:
        if require_cost_tier:
            raise ValueError(
                "require_cost_tier=True cannot be satisfied when "
                "checkpoint.controller_snapshot is None."
            )
        warnings.append("TRAVEL_DISTANCE_UNAVAILABLE_MISSING_CONTROLLER_SNAPSHOT")
        return None, warnings

    start_states = checkpoint.controller_snapshot.states
    end_states = rollout.final_agent_states

    # Always validate internal unit_id consistency and reject unexpected extra units.
    for uid, st in start_states.items():
        if st.unit_id != uid:
            raise ValueError(
                f"Checkpoint unit identity mismatch: key={uid!r} vs state.unit_id={st.unit_id!r}."
            )
    for uid, st in end_states.items():
        if st.unit_id != uid:
            raise ValueError(
                f"Final agent unit identity mismatch: key={uid!r} vs state.unit_id={st.unit_id!r}."
            )
    extra_ids = sorted(set(end_states) - set(start_states))
    if extra_ids:
        raise ValueError(
            "Mismatched final_agent_states unit identities: unexpected unit ID(s) "
            f"absent from checkpoint: {extra_ids}."
        )

    missing_ids = sorted(set(start_states) - set(end_states))
    if missing_ids:
        if require_cost_tier:
            raise ValueError(
                "require_cost_tier=True failed: unit ID(s) missing from "
                f"rollout.final_agent_states: {missing_ids}."
            )
        warnings.append(
            "TRAVEL_DISTANCE_UNAVAILABLE_MISSING_FINAL_AGENT_STATE: unit(s) "
            f"{missing_ids} absent from rollout.final_agent_states."
        )
        return None, warnings

    if not start_states:
        return 0.0, warnings

    deltas: list[float] = []
    for uid in sorted(start_states):
        start_d = require_finite_non_negative_float(
            start_states[uid].accumulated_travel_distance_m,
            f"checkpoint.states[{uid!r}].accumulated_travel_distance_m",
        )
        end_d = require_finite_non_negative_float(
            end_states[uid].accumulated_travel_distance_m,
            f"rollout.final_agent_states[{uid!r}].accumulated_travel_distance_m",
        )
        assert start_d is not None and end_d is not None
        raw_delta = end_d - start_d
        if raw_delta < -TRAVEL_DISTANCE_EPS_M:
            raise ValueError(
                f"Non-monotonic accumulated_travel_distance_m regression for unit {uid!r}: "
                f"end={end_d!r} < checkpoint={start_d!r} (delta={raw_delta!r} m < "
                f"-{TRAVEL_DISTANCE_EPS_M!r} m)."
            )
        if raw_delta < 0.0:
            warnings.append(
                f"TRAVEL_DISTANCE_SUB_EPS_NOISE_SNAPPED: unit {uid!r} raw delta "
                f"{raw_delta:.3e} m within [-{TRAVEL_DISTANCE_EPS_M:.1e}, 0) snapped to 0.0."
            )
            deltas.append(0.0)
        else:
            deltas.append(raw_delta)

    return math.fsum(deltas), warnings


def _compute_incremental_asset_exposure(
    rollout: RolloutOutcome,
    checkpoint: SimulationCheckpoint,
    grid: GridSpec,
    *,
    assets: AssetDataset | None,
    pre_checkpoint_exposed_assets: Iterable[str] | None,
    forbid_synthetic_assets: bool,
    raise_on_rejected_assets: bool,
) -> tuple[
    AssetExposureEvaluationStatus,
    bool,
    tuple[str, ...] | None,
    tuple[str, ...] | None,
    tuple[str, ...] | None,
    int | None,
    float | None,
    bool,
    bool,
    list[str],
    list[str],
]:
    """Compute E_new = E_end \\ E_checkpoint strictly at asset-ID level."""
    warnings: list[str] = []
    limitations: list[str] = []

    if assets is None:
        warnings.append(
            "ASSET_EXPOSURE_DATA_UNAVAILABLE_TIER_DISABLED: no AssetDataset supplied; "
            "asset tier is disabled (never scored as 0 exposure)."
        )
        return (
            AssetExposureEvaluationStatus.ASSET_EXPOSURE_DATA_UNAVAILABLE,
            False,
            None,
            None,
            None,
            None,
            None,
            False,
            False,
            warnings,
            limitations,
        )

    is_synthetic = _assets_contain_synthetic(assets)
    has_unknown_prov = _assets_contain_unknown_provenance(assets)
    if forbid_synthetic_assets and is_synthetic:
        if raise_on_rejected_assets:
            rasterize_assets_to_grid(assets, grid, forbid_synthetic=True)
        warnings.append(
            "ASSET_EXPOSURE_REJECTED_SYNTHETIC_FORBIDDEN: synthetic AssetDataset rejected "
            "while forbid_synthetic_assets=True; asset tier disabled."
        )
        return (
            AssetExposureEvaluationStatus.ASSET_EXPOSURE_REJECTED,
            False,
            None,
            None,
            None,
            None,
            None,
            True,
            False,
            warnings,
            limitations,
        )

    if rollout.asset_exposure_status != ASSET_EXPOSURE_EVALUATED:
        raise ValueError(
            "AssetDataset was supplied to extract_rollout_metrics, but RolloutOutcome "
            f"reports asset_exposure_status={rollout.asset_exposure_status!r}. Pass "
            "assets=... to run_simulation_from_checkpoint or omit assets here."
        )

    rec_by_id = {rec.asset_id: rec for rec in assets.records}
    end_ids = frozenset(rollout.exposed_asset_ids)
    unknown_end_ids = sorted(end_ids - set(rec_by_id))
    if unknown_end_ids:
        raise ValueError(
            "RolloutOutcome.exposed_asset_ids contains ID(s) absent from supplied "
            f"AssetDataset: {unknown_end_ids}."
        )

    if pre_checkpoint_exposed_assets is not None:
        pre_ids = frozenset(str(aid) for aid in pre_checkpoint_exposed_assets)
        unknown_pre_ids = sorted(pre_ids - set(rec_by_id))
        if unknown_pre_ids:
            raise ValueError(
                "pre_checkpoint_exposed_assets contains ID(s) absent from supplied "
                f"AssetDataset: {unknown_pre_ids}."
            )
    else:
        pre_ids = evaluate_exposed_asset_ids(
            assets,
            checkpoint.ever_ignited_mask,
            grid,
            forbid_synthetic_assets=forbid_synthetic_assets,
        )

    missing_pre = sorted(pre_ids - end_ids)
    if missing_pre:
        raise ValueError(
            "Non-monotonic asset exposure detected: asset ID(s) exposed at checkpoint "
            f"are absent from rollout end ({missing_pre}). Ensure checkpoint, rollout, "
            "and AssetDataset match."
        )

    new_ids = tuple(sorted(end_ids - pre_ids))
    new_count = len(new_ids)
    new_crit_vals: list[float] = []
    for aid in new_ids:
        crit = require_finite_non_negative_float(
            rec_by_id[aid].priority_criticality,
            f"AssetRecord[{aid!r}].priority_criticality",
        )
        assert crit is not None
        new_crit_vals.append(crit)
    new_crit_sum = math.fsum(new_crit_vals)

    limitations.append(
        "Engine asset exposure (_evaluate_rollout_asset_exposure) evaluates spatial "
        "overlap between ever_ignited_mask and asset buffer/footprint; "
        "AssetRecord.exposure_threshold_minutes is not evaluated by the engine."
    )

    if is_synthetic:
        status = AssetExposureEvaluationStatus.ASSET_EXPOSURE_SYNTHETIC
        verified_real = False
        warnings.append(
            "ASSET_EXPOSURE_SYNTHETIC_NOT_REAL_WORLD_PROTECTION: supplied AssetDataset "
            "carries SYNTHETIC provenance; do not interpret results as real-world asset protection."
        )
    else:
        status = AssetExposureEvaluationStatus.ASSET_EXPOSURE_EVALUATED
        if has_unknown_prov:
            verified_real = False
            warnings.append(
                "ASSET_EXPOSURE_UNKNOWN_PROVENANCE: supplied AssetDataset contains UNKNOWN "
                "provenance; results cannot be claimed as verified real-world asset protection."
            )
        else:
            verified_real = True

    return (
        status,
        True,
        tuple(sorted(pre_ids)),
        tuple(sorted(end_ids)),
        new_ids,
        new_count,
        new_crit_sum,
        is_synthetic,
        verified_real,
        warnings,
        limitations,
    )


def extract_rollout_metrics(
    rollout: RolloutOutcome,
    checkpoint: SimulationCheckpoint,
    grid: GridSpec,
    *,
    assets: AssetDataset | None = None,
    pre_checkpoint_exposed_assets: Iterable[str] | None = None,
    evaluation_horizon_steps: int | None = None,
    forbid_synthetic_assets: bool = False,
    raise_on_rejected_assets: bool = True,
    require_cost_tier: bool = False,
    comparison_context: ComparisonContext | None = None,
) -> RolloutMetricRecord:
    """Extract all verified rollout metrics purely from immutable Phase 7.1 outputs.

    Args:
        rollout: Completed immutable `RolloutOutcome` produced from `checkpoint`.
        checkpoint: Source frozen `SimulationCheckpoint` from which `rollout` began.
        grid: Canonical `GridSpec` providing exact `cell_area_ha`, `cell_area_m2`,
            and spatial identity.
        assets: Optional `AssetDataset` matching the one passed to rollout execution.
        pre_checkpoint_exposed_assets: Optional precomputed set of asset IDs already
            exposed at `checkpoint.ever_ignited_mask` (avoids redundant rasterization).
        evaluation_horizon_steps: Optional requested rollout horizon (steps). Defaults
            to `checkpoint.original_horizon_steps - checkpoint.next_step_index`.
        forbid_synthetic_assets: When True, forbids SYNTHETIC asset datasets.
        raise_on_rejected_assets: When True (default), raises `DatasetValidationError`
            if synthetic assets are forbidden; when False, records `ASSET_EXPOSURE_REJECTED`
            with disabled asset tier and `None` metrics.
        require_cost_tier: When True, raises `ValueError` if agent/travel-distance
            metrics are unavailable or missing final unit states.
        comparison_context: Optional precomputed `ComparisonContext` (validated against
            checkpoint, grid, assets, horizon, causal_mode, and policy).
    """
    if rollout.final_state.shape != grid.shape or checkpoint.current_state.shape != grid.shape:
        raise ValueError(
            f"Grid shape mismatch: grid={grid.shape}, "
            f"checkpoint={checkpoint.current_state.shape}, "
            f"rollout={rollout.final_state.shape}."
        )
    if rollout.simulation_id != checkpoint.simulation_id:
        raise ValueError(
            f"simulation_id mismatch between rollout ({rollout.simulation_id!r}) and "
            f"checkpoint ({checkpoint.simulation_id!r})."
        )
    if rollout.start_step != checkpoint.next_step_index:
        raise ValueError(
            f"rollout.start_step ({rollout.start_step}) != "
            f"checkpoint.next_step_index ({checkpoint.next_step_index})."
        )

    cell_area_ha = float(grid.cell_area_ha)
    cell_area_m2 = float(grid.cell_area_m2)

    if evaluation_horizon_steps is None:
        horizon_steps = max(0, int(checkpoint.original_horizon_steps - checkpoint.next_step_index))
    else:
        h_val = require_non_negative_int(evaluation_horizon_steps, "evaluation_horizon_steps")
        assert h_val is not None
        horizon_steps = h_val

    derived_ctx = build_comparison_context(
        checkpoint,
        grid,
        assets=assets,
        evaluation_horizon_steps=horizon_steps,
        causal_mode=rollout.causal_mode,
        forbid_synthetic_assets=forbid_synthetic_assets,
    )
    if comparison_context is not None:
        if comparison_context != derived_ctx:
            raise ValueError(
                "Supplied comparison_context does not match derived decision context "
                f"(supplied={comparison_context.context_id}, derived={derived_ctx.context_id})."
            )
        ctx = comparison_context
    else:
        ctx = derived_ctx

    warnings: list[str] = []
    limitations: list[str] = [
        "All metrics derive from uncalibrated software simulation outputs (reduced-order physics or baseline).",
        "rollout_fuel_consumed_mass_kg is informational only in Phase 7.2.1; consumption rate is uncalibrated.",
        "rollout_new_ignited_area_ha and rollout_new_burned_area_ha overlap for cells that ignite and burn out in the same rollout; do not sum them.",
    ]

    # Metric 1: Newly ignited area (authoritative engine rollout delta).
    new_ign_cells = require_non_negative_int(
        rollout.rollout_new_ignited_cells_count, "rollout.rollout_new_ignited_cells_count"
    )
    new_ign_area_ha = require_finite_non_negative_float(
        rollout.rollout_new_ignited_area_ha, "rollout.rollout_new_ignited_area_ha"
    )
    assert new_ign_cells is not None and new_ign_area_ha is not None
    expected_new_ign_ha = float(new_ign_cells) * cell_area_ha
    if abs(new_ign_area_ha - expected_new_ign_ha) > max(_CONSISTENCY_ABS_TOL, 1e-6 * expected_new_ign_ha):
        raise ValueError(
            f"rollout_new_ignited_area_ha ({new_ign_area_ha}) inconsistent with "
            f"rollout_new_ignited_cells_count * grid.cell_area_ha ({expected_new_ign_ha})."
        )

    # Metric 2: Newly burned area (verify monotonic BURNED transition before subtraction).
    ckpt_burned_mask = checkpoint.current_state.cell_state == int(CellState.BURNED)
    end_burned_mask = rollout.final_state.cell_state == int(CellState.BURNED)
    if (ckpt_burned_mask & (~end_burned_mask)).any():
        raise ValueError(
            "Non-monotonic BURNED cell-state transition detected between checkpoint and rollout end."
        )
    new_burned_cells = int(rollout.burned_cells - checkpoint.current_state.burned_count)
    new_burned_area_ha = float(new_burned_cells) * cell_area_ha

    # Metric 3: Final active BURNING area (excludes terminal BURNED and SUPPRESSED).
    burning_cells = require_non_negative_int(rollout.burning_cells, "rollout.burning_cells")
    active_burning_ha = require_finite_non_negative_float(
        rollout.final_burning_area_ha, "rollout.final_burning_area_ha"
    )
    assert burning_cells is not None and active_burning_ha is not None
    expected_burning_ha = float(burning_cells) * cell_area_ha
    if abs(active_burning_ha - expected_burning_ha) > max(
        _CONSISTENCY_ABS_TOL, 1e-6 * expected_burning_ha
    ):
        raise ValueError(
            f"final_burning_area_ha ({active_burning_ha}) inconsistent with "
            f"burning_cells * grid.cell_area_ha ({expected_burning_ha})."
        )

    # Metric 4: Cumulative affected spatial footprint (BURNING + BURNED + SUPPRESSED).
    burned_cells = require_non_negative_int(rollout.burned_cells, "rollout.burned_cells")
    suppressed_cells = require_non_negative_int(
        rollout.suppressed_cells, "rollout.suppressed_cells"
    )
    cum_cells = require_non_negative_int(
        rollout.unique_ignited_cells_count, "rollout.unique_ignited_cells_count"
    )
    cum_area_ha = require_finite_non_negative_float(
        rollout.cumulative_ever_ignited_area_ha, "rollout.cumulative_ever_ignited_area_ha"
    )
    assert (
        burned_cells is not None
        and suppressed_cells is not None
        and cum_cells is not None
        and cum_area_ha is not None
    )
    state_affected_sum = burning_cells + burned_cells + suppressed_cells
    if cum_cells != state_affected_sum:
        raise ValueError(
            f"unique_ignited_cells_count ({cum_cells}) != "
            f"burning+burned+suppressed ({state_affected_sum})."
        )
    expected_cum_ha = float(cum_cells) * cell_area_ha
    if abs(cum_area_ha - expected_cum_ha) > max(_CONSISTENCY_ABS_TOL, 1e-6 * expected_cum_ha):
        raise ValueError(
            f"cumulative_ever_ignited_area_ha ({cum_area_ha}) inconsistent with "
            f"unique_ignited_cells_count * grid.cell_area_ha ({expected_cum_ha})."
        )

    # Metric 5: Rollout fuel consumption (informational only; uncalibrated rate).
    fuel_cons_kg = require_finite_non_negative_float(
        rollout.rollout_fuel_consumed_mass_kg, "rollout.rollout_fuel_consumed_mass_kg"
    )
    warnings.append(
        "FUEL_CONSUMPTION_INFORMATIONAL_ONLY_UNCALIBRATED_RATE: excluded from ranking tiers."
    )

    # Metric 6: Suppression capacity consumption (already a rollout delta on RolloutOutcome).
    if rollout.agents_enabled and checkpoint.controller_snapshot is not None:
        cap_cons_units: float | None = require_finite_non_negative_float(
            rollout.rollout_capacity_consumed_units, "rollout.rollout_capacity_consumed_units"
        )
    else:
        if require_cost_tier:
            raise ValueError(
                "require_cost_tier=True cannot be satisfied when agent capacity metrics "
                "are unavailable."
            )
        cap_cons_units = None
        warnings.append(
            "CAPACITY_METRIC_UNAVAILABLE_AGENTS_DISABLED: operational cost tier disabled."
        )

    # Metric 7: Geometric travel distance delta (m; distinct from terrain-weighted route cost).
    travel_dist_m, travel_warnings = _compute_travel_distance_delta_m(
        rollout, checkpoint, require_cost_tier=require_cost_tier
    )
    warnings.extend(travel_warnings)

    cost_tier_enabled = (cap_cons_units is not None) and (travel_dist_m is not None)
    if rollout.agents_enabled and not cost_tier_enabled:
        warnings.append("OPERATIONAL_COST_TIER_DISABLED_INCOMPLETE_AGENT_METRICS")

    # Metrics 8 & 9: Incremental asset exposure E_new = E_end \ E_checkpoint.
    (
        asset_status,
        asset_tier_enabled,
        pre_ids,
        end_ids,
        new_ids,
        new_asset_cnt,
        new_asset_crit,
        contains_synth,
        verified_real,
        asset_warnings,
        asset_lims,
    ) = _compute_incremental_asset_exposure(
        rollout,
        checkpoint,
        grid,
        assets=assets,
        pre_checkpoint_exposed_assets=pre_checkpoint_exposed_assets,
        forbid_synthetic_assets=forbid_synthetic_assets,
        raise_on_rejected_assets=raise_on_rejected_assets,
    )
    warnings.extend(asset_warnings)
    limitations.extend(asset_lims)

    # Metric 10: Containment relative to checkpoint elapsed time.
    cont_status, cont_time_min, cont_warnings = _classify_containment(rollout, checkpoint)
    warnings.extend(cont_warnings)

    prov_summary = dict(rollout.provenance_summary)
    prov_summary["objective_schema_version"] = ctx.objective_schema_version
    prov_summary["comparison_context_id"] = ctx.context_id
    prov_summary["fuel_provenance_kind"] = checkpoint.fuel_provenance.kind.value
    prov_summary["fuel_metric_role"] = "INFORMATIONAL_ONLY_UNCALIBRATED"
    prov_summary["asset_exposure_status"] = asset_status.value
    prov_summary["asset_provenance_kind"] = ctx.asset_provenance_kind
    prov_summary["containment_status"] = cont_status.value
    prov_summary["travel_distance_semantics"] = "GEOMETRIC_GRID_DISTANCE_M_NOT_WEIGHTED_COST"

    return RolloutMetricRecord(
        rollout_new_ignited_cells=new_ign_cells,
        rollout_new_ignited_area_ha=new_ign_area_ha,
        rollout_new_burned_cells=new_burned_cells,
        rollout_new_burned_area_ha=new_burned_area_ha,
        final_active_burning_cells=burning_cells,
        final_active_burning_area_ha=active_burning_ha,
        final_burned_cells=burned_cells,
        final_suppressed_cells=suppressed_cells,
        final_cumulative_affected_cells=cum_cells,
        final_cumulative_affected_area_ha=cum_area_ha,
        rollout_fuel_consumed_mass_kg=fuel_cons_kg,
        rollout_capacity_consumed_units=cap_cons_units,
        rollout_travel_distance_m=travel_dist_m,
        asset_exposure_status=asset_status,
        asset_tier_enabled=asset_tier_enabled,
        pre_checkpoint_exposed_asset_ids=pre_ids,
        end_exposed_asset_ids=end_ids,
        newly_exposed_asset_ids=new_ids,
        rollout_new_exposed_assets_count=new_asset_cnt,
        rollout_new_exposed_criticality_sum=new_asset_crit,
        contains_synthetic_assets=contains_synth,
        verified_real_world_assets=verified_real,
        containment_status=cont_status,
        containment_time_minutes=cont_time_min,
        containment_is_causal_only=(rollout.causal_mode == CausalMode.CAUSAL_ONLY),
        start_step=rollout.start_step,
        end_step=rollout.end_step,
        start_elapsed_minutes=rollout.start_elapsed_minutes,
        end_elapsed_minutes=rollout.end_elapsed_minutes,
        rollout_steps_executed=rollout.steps_executed,
        evaluation_horizon_steps=horizon_steps,
        early_stop_enabled=bool(checkpoint.config.early_stop),
        completion_reason=rollout.completion_reason,
        causal_mode=rollout.causal_mode,
        grid_cell_area_ha=cell_area_ha,
        grid_cell_area_m2=cell_area_m2,
        agents_enabled=bool(rollout.agents_enabled),
        cost_tier_enabled=cost_tier_enabled,
        comparison_context=ctx,
        fuel_metric_informational_only=True,
        metric_units=METRIC_UNITS,
        provenance_summary=prov_summary,
        warnings=tuple(warnings),
        limitations=tuple(limitations),
    )


def build_lexicographic_objective_key(
    record: RolloutMetricRecord,
    *,
    include_asset_tier: bool | None = None,
    include_cost_tier: bool | None = None,
) -> LexicographicObjectiveKey:
    """Build a weight-free 5-tier minimization key from a comparable `RolloutMetricRecord`.

    Setting `include_asset_tier=False` disables Tier 1 consistently across a comparison
    context (never substituting 0 for unavailable exposure). Setting `include_asset_tier=True`
    on a record whose asset tier is unavailable raises `ValueError`.
    """
    if not isinstance(record, RolloutMetricRecord):
        raise TypeError(
            f"record must be RolloutMetricRecord, got {type(record).__name__}."
        )
    if not record.is_comparable_for_ranking:
        raise ValueError(
            f"RolloutMetricRecord with containment_status={record.containment_status.value} "
            "is not comparable for lexicographic ranking."
        )

    use_asset = record.asset_tier_enabled if include_asset_tier is None else bool(include_asset_tier)
    if use_asset and not record.asset_tier_enabled:
        raise ValueError(
            "Cannot enable asset tier in objective key when record asset exposure is "
            f"{record.asset_exposure_status.value}."
        )

    use_cost = record.cost_tier_enabled if include_cost_tier is None else bool(include_cost_tier)
    if use_cost and not record.cost_tier_enabled:
        raise ValueError(
            "Cannot enable operational cost tier in objective key when record agent metrics "
            "are unavailable."
        )

    cont_rank = (
        0 if record.containment_status == ContainmentStatus.CONTAINED_WITHIN_HORIZON else 1
    )

    return LexicographicObjectiveKey(
        asset_tier_enabled=use_asset,
        cost_tier_enabled=use_cost,
        newly_exposed_criticality_sum=(
            record.rollout_new_exposed_criticality_sum if use_asset else None
        ),
        newly_exposed_assets_count=(
            record.rollout_new_exposed_assets_count if use_asset else None
        ),
        rollout_new_ignited_area_ha=record.rollout_new_ignited_area_ha,
        containment_status=record.containment_status,
        containment_rank=cont_rank,
        containment_time_minutes=(
            record.containment_time_minutes if cont_rank == 0 else None
        ),
        final_active_burning_area_ha=record.final_active_burning_area_ha,
        rollout_capacity_consumed_units=(
            record.rollout_capacity_consumed_units if use_cost else None
        ),
        rollout_travel_distance_m=(
            record.rollout_travel_distance_m if use_cost else None
        ),
        evaluation_horizon_steps=record.evaluation_horizon_steps,
        start_step=record.start_step,
        causal_mode=record.causal_mode,
        grid_cell_area_ha=record.grid_cell_area_ha,
        comparison_context=record.comparison_context,
    )


def validate_objective_keys_comparable(
    lhs: LexicographicObjectiveKey,
    rhs: LexicographicObjectiveKey,
) -> None:
    """Reject comparisons across mismatched decision contexts, schemas, grids, or tiers."""
    if not isinstance(lhs, LexicographicObjectiveKey) or not isinstance(
        rhs, LexicographicObjectiveKey
    ):
        raise TypeError(
            "lhs and rhs must be LexicographicObjectiveKey instances, got "
            f"{type(lhs).__name__} and {type(rhs).__name__}."
        )
    lc = lhs.comparison_context
    rc = rhs.comparison_context
    if lc.objective_schema_version != rc.objective_schema_version:
        raise ValueError(
            f"Incomparable objective keys: objective_schema_version mismatch "
            f"({lc.objective_schema_version!r} vs {rc.objective_schema_version!r})."
        )
    if lc.checkpoint_digest != rc.checkpoint_digest:
        raise ValueError(
            f"Incomparable objective keys: checkpoint_digest mismatch "
            f"({lc.checkpoint_digest!r} vs {rc.checkpoint_digest!r})."
        )
    if lc.grid_identity != rc.grid_identity:
        raise ValueError(
            f"Incomparable objective keys: grid_identity mismatch "
            f"({lc.grid_identity!r} vs {rc.grid_identity!r})."
        )
    if lc.start_step != rc.start_step or lhs.start_step != rhs.start_step:
        raise ValueError(
            f"Incomparable objective keys: start_step mismatch "
            f"({lhs.start_step} vs {rhs.start_step})."
        )
    if (
        lc.evaluation_horizon_steps != rc.evaluation_horizon_steps
        or lhs.evaluation_horizon_steps != rhs.evaluation_horizon_steps
    ):
        raise ValueError(
            f"Incomparable objective keys: evaluation_horizon_steps mismatch "
            f"({lhs.evaluation_horizon_steps} vs {rhs.evaluation_horizon_steps})."
        )
    if lc.causal_mode != rc.causal_mode or lhs.causal_mode != rhs.causal_mode:
        raise ValueError(
            f"Incomparable objective keys: causal_mode mismatch "
            f"({lhs.causal_mode.value} vs {rhs.causal_mode.value})."
        )
    if lc.asset_catalogue_digest != rc.asset_catalogue_digest:
        raise ValueError(
            f"Incomparable objective keys: asset_catalogue_digest mismatch "
            f"({lc.asset_catalogue_digest!r} vs {rc.asset_catalogue_digest!r})."
        )
    if lc.asset_provenance_kind != rc.asset_provenance_kind:
        raise ValueError(
            f"Incomparable objective keys: asset_provenance_kind mismatch "
            f"({lc.asset_provenance_kind!r} vs {rc.asset_provenance_kind!r})."
        )
    if lc.forbid_synthetic_assets != rc.forbid_synthetic_assets:
        raise ValueError(
            f"Incomparable objective keys: forbid_synthetic_assets policy mismatch "
            f"({lc.forbid_synthetic_assets} vs {rc.forbid_synthetic_assets})."
        )
    if lhs.asset_tier_enabled != rhs.asset_tier_enabled:
        raise ValueError(
            f"Incomparable objective keys: asset_tier_enabled mismatch "
            f"({lhs.asset_tier_enabled} vs {rhs.asset_tier_enabled})."
        )
    if lhs.cost_tier_enabled != rhs.cost_tier_enabled:
        raise ValueError(
            f"Incomparable objective keys: cost_tier_enabled mismatch "
            f"({lhs.cost_tier_enabled} vs {rhs.cost_tier_enabled})."
        )
    if abs(lhs.grid_cell_area_ha - rhs.grid_cell_area_ha) > _CONSISTENCY_ABS_TOL:
        raise ValueError(
            f"Incomparable objective keys: grid_cell_area_ha mismatch "
            f"({lhs.grid_cell_area_ha} vs {rhs.grid_cell_area_ha})."
        )


def compare_objective_keys(
    lhs: LexicographicObjectiveKey,
    rhs: LexicographicObjectiveKey,
    *,
    float_tol: float = DEFAULT_OBJECTIVE_FLOAT_TOL,
) -> int:
    """Compare two comparable minimization keys using transitive canonical ordering.

    Returns:
        `-1` if `lhs` is strictly better than `rhs`, `0` on tie, `+1` if `rhs` is better.

    Transitivity guarantee:
        Both keys are mapped independently via `as_comparison_tuple(float_tol=tol)`
        onto exact IEEE-754 float64 (`tol == 0.0`) or integer quantization buckets
        (`round(x / tol)` for `tol > 0.0`), then compared lexicographically.
    """
    tol = require_finite_non_negative_float(float_tol, "float_tol")
    assert tol is not None
    validate_objective_keys_comparable(lhs, rhs)

    t_lhs = lhs.as_comparison_tuple(float_tol=tol)
    t_rhs = rhs.as_comparison_tuple(float_tol=tol)
    if t_lhs < t_rhs:
        return -1
    if t_lhs > t_rhs:
        return 1
    return 0
