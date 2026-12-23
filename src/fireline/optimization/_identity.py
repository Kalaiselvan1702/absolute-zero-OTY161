"""Shared canonical SHA-256 identity helpers for Phase 7.2 optimization (D1, D3, D4, D5, D7).

Internal module factored out to avoid circular imports between `candidate_gen.py`
and `evaluator.py` without duplicating digest serialization logic.
"""
from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.layers import Layer2D
from fireline.optimization.contracts import compute_grid_identity
from fireline.simulation.checkpoint import SimulationCheckpoint


def _feed_canonical(h: "hashlib._Hash", obj: Any) -> None:
    """Deterministically stream typed canonical bytes into SHA-256 without pickle or hash()."""
    if obj is None:
        h.update(b"N;")
        return
    if isinstance(obj, (bool, np.bool_)):
        h.update(b"B1;" if bool(obj) else b"B0;")
        return
    if isinstance(obj, Enum):
        payload = f"E:{type(obj).__qualname__}:{obj.value};".encode("utf-8")
        h.update(payload)
        return
    if isinstance(obj, (int, np.integer)):
        h.update(f"I:{int(obj)};".encode("utf-8"))
        return
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if math.isnan(fv):
            h.update(b"F:NAN;")
        elif math.isinf(fv):
            h.update(b"F:+INF;" if fv > 0 else b"F:-INF;")
        else:
            h.update(b"F:" + struct.pack(">d", fv) + b";")
        return
    if isinstance(obj, bytes):
        h.update(f"Y:{len(obj)}:".encode("utf-8"))
        h.update(obj)
        h.update(b";")
        return
    if isinstance(obj, str):
        enc = obj.encode("utf-8")
        h.update(f"S:{len(enc)}:".encode("utf-8"))
        h.update(enc)
        h.update(b";")
        return
    if isinstance(obj, np.ndarray):
        h.update(f"A:{obj.dtype.str}:{obj.shape}:".encode("utf-8"))
        if obj.dtype == object:
            for item in obj.flat:
                _feed_canonical(h, item)
        else:
            arr_c = np.ascontiguousarray(obj)
            # Raw bytes preserve exact float values including NaN/Inf/-0.0/+0.0.
            h.update(arr_c.tobytes())
        h.update(b";")
        return
    if isinstance(obj, Mapping):
        h.update(f"M:{len(obj)}:".encode("utf-8"))
        items = sorted(obj.items(), key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
        for k, v in items:
            _feed_canonical(h, k)
            _feed_canonical(h, v)
        h.update(b";")
        return
    if isinstance(obj, (tuple, list)):
        # Preserve global distinction between tuples and lists (see D7 targeted normalization).
        tag = b"T:" if isinstance(obj, tuple) else b"L:"
        h.update(tag + f"{len(obj)}:".encode("utf-8"))
        for item in obj:
            _feed_canonical(h, item)
        h.update(b";")
        return
    if isinstance(obj, (set, frozenset)):
        elem_digests = []
        for item in obj:
            eh = hashlib.sha256()
            _feed_canonical(eh, item)
            elem_digests.append(eh.digest())
        elem_digests.sort()
        h.update(f"X:{len(elem_digests)}:".encode("utf-8"))
        for d in elem_digests:
            h.update(d)
        h.update(b";")
        return
    if isinstance(obj, pd.DataFrame):
        h.update(f"DF:{list(obj.columns)}:{[str(dt) for dt in obj.dtypes]}:".encode("utf-8"))
        for col in obj.columns:
            _feed_canonical(h, col)
            ser = obj[col]
            if not isinstance(ser.dtype, np.dtype) or ser.dtype == object:
                for val in ser.tolist():
                    _feed_canonical(h, val)
            else:
                _feed_canonical(h, ser.to_numpy(copy=False))
        h.update(b";")
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        h.update(f"DC:{type(obj).__qualname__}:".encode("utf-8"))
        for f in sorted(fields(obj), key=lambda x: x.name):
            _feed_canonical(h, f.name)
            _feed_canonical(h, getattr(obj, f.name))
        h.update(b";")
        return
    if hasattr(obj, "__dict__"):
        h.update(f"O:{type(obj).__qualname__}:".encode("utf-8"))
        for k in sorted(obj.__dict__):
            _feed_canonical(h, k)
            _feed_canonical(h, obj.__dict__[k])
        h.update(b";")
        return
    raise ValueError(
        f"Cannot canonically fingerprint unsupported object type {type(obj).__qualname__!r} "
        "without unsafe pickle serialization."
    )


def _feed_layer(h: "hashlib._Hash", name: str, lyr: Layer2D) -> None:
    """Canonically fingerprint one Layer2D (reused for both canonical and extra layers)."""
    _feed_canonical(h, name)
    _feed_canonical(h, lyr.name)
    _feed_canonical(h, lyr.units)
    _feed_canonical(h, lyr.is_categorical)
    _feed_canonical(h, lyr.nodata_value)
    _feed_canonical(h, lyr.derived_from)
    _feed_canonical(h, lyr.provenance)
    _feed_canonical(h, lyr.data)
    _feed_canonical(h, lyr.valid_mask)


def _feed_spread_model_snapshot(h: "hashlib._Hash", model: Any) -> None:
    """Hash spread model class, configuration, and all dynamic mutable runtime fields.

    Targeted semantic normalization (D7):
        `PhysicsInformedSpreadModel.clone_runtime()` converts `_wind_history`
        between `tuple[MappingProxyType, ...]` (frozen checkpoint) and
        `list[dict]` (unfrozen runnable clone). Only `_wind_history` is normalized
        via `tuple(...)`; global tuple-vs-list distinctions in `_feed_canonical()`
        remain strictly preserved.
    """
    h.update(f"SM:{type(model).__qualname__}:{getattr(model, 'model_name', '')}:".encode("utf-8"))
    cfg_attrs = getattr(model, "_CONFIG_ATTRS", None)
    dyn_attrs = getattr(model, "_DYNAMIC_MUTABLE_ATTRS", None)
    if cfg_attrs is not None and dyn_attrs is not None:
        all_names = sorted(set(cfg_attrs) | set(dyn_attrs))
        for name in all_names:
            val = getattr(model, name, None)
            if name == "_wind_history" and isinstance(val, (list, tuple)):
                val = tuple(val)
            _feed_canonical(h, name)
            _feed_canonical(h, val)
    else:
        _feed_canonical(h, model.__dict__)
    h.update(b";")


def _feed_controller_snapshot(h: "hashlib._Hash", ctrl: Any | None) -> None:
    """Hash controller configuration, effort grid, cumulative state, and all unit runtime states."""
    if ctrl is None:
        h.update(b"CTRL:NONE;")
        return
    h.update(b"CTRL:")
    _feed_canonical(h, ctrl.config)
    _feed_canonical(h, ctrl.total_capacity_consumed)
    _feed_canonical(h, ctrl.targets_suppressed_count)
    _feed_canonical(h, getattr(ctrl, "_suppressed_cells_seen", ()))
    _feed_canonical(h, getattr(ctrl, "_units_in_cooldown_at_step_start", ()))
    _feed_canonical(h, ctrl.suppression_effort)
    _feed_canonical(h, ctrl.states)
    h.update(b";")


def compute_full_checkpoint_state_digest(checkpoint: SimulationCheckpoint) -> str:
    """Compute a complete SHA-256 digest covering all future-simulation-relevant checkpoint state.

    Unlike legacy `SimulationCheckpoint.checkpoint_digest`, this explicitly covers
    controller unit states/assignments/capacities/cooldowns/effort, prepared pre-dispatch
    maps and events, spread-model config & dynamic runtime attributes (including
    `_edge_progress` and `_arrival_time`), RNG state, simulation config, and pending
    causal ignition records.
    """
    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError(
            f"checkpoint must be SimulationCheckpoint, got {type(checkpoint).__name__}."
        )
    h = hashlib.sha256()
    h.update(b"FIRELINE_FULL_CKPT_V1|")
    for field_name in (
        "checkpoint_digest",
        "simulation_id",
        "dataset_name",
        "scenario_id",
        "boundary",
        "causal_mode",
        "completed",
        "completion_reason",
        "original_horizon_steps",
        "steps_executed",
        "next_step_index",
        "ignition_event_count",
        "scenario_overrides",
        "config",
        "fuel_provenance",
        "rng_bit_generator_type",
        "rng_state",
        "seed",
        "step_indexed_crn",
        "active_ignition_ids",
        "resolved_ignition_records",
        "pending_ignitions_by_step",
        "external_suppression_cutoff_minutes",
        "total_capacity_consumed_units",
        "targets_suppressed_count",
        "initial_fuel_mass_kg",
        "current_consumed_mass_kg",
        "current_remaining_mass_kg",
    ):
        _feed_canonical(h, field_name)
        _feed_canonical(h, getattr(checkpoint, field_name))

    # Core dynamic arrays (current and initial states + ever-ignited mask).
    for st_name in ("initial_state", "current_state"):
        st = getattr(checkpoint, st_name)
        _feed_canonical(h, st_name)
        _feed_canonical(h, st.step)
        _feed_canonical(h, st.elapsed_minutes)
        _feed_canonical(h, st.cell_state)
        _feed_canonical(h, st.fuel_remaining)
        _feed_canonical(h, st.fuel_consumed)
        _feed_canonical(h, st.active_ignition_ids)
        _feed_canonical(h, st.seed)
        _feed_canonical(h, st.suppression_effort)
    _feed_canonical(h, "ever_ignited_mask")
    _feed_canonical(h, checkpoint.ever_ignited_mask)

    _feed_canonical(h, "prepared_pre_dispatch")
    _feed_canonical(h, checkpoint.prepared_pre_dispatch)
    _feed_controller_snapshot(h, checkpoint.controller_snapshot)
    _feed_spread_model_snapshot(h, checkpoint.spread_model_snapshot)
    return f"ckptfull_{h.hexdigest()[:24]}"


def compute_dataset_identity(dataset: FirelineDataset) -> str:
    """Compute a deterministic SHA-256 identity over dataset grid, layers, extra layers, weather, and units."""
    h = hashlib.sha256()
    h.update(b"FIRELINE_DS_V2|")
    _feed_canonical(h, dataset.dataset_name)
    _feed_canonical(h, dataset.dataset_status)
    _feed_canonical(h, compute_grid_identity(dataset.grid))

    _feed_canonical(h, "layers")
    _feed_canonical(h, len(dataset.layers))
    for name in sorted(dataset.layers):
        _feed_layer(h, name, dataset.layers[name])

    # D1: extra_layers (e.g., traversable_mask consumed by routing) hashed with identical logic.
    _feed_canonical(h, "extra_layers")
    _feed_canonical(h, len(dataset.extra_layers))
    for name in sorted(dataset.extra_layers):
        _feed_layer(h, name, dataset.extra_layers[name])

    if dataset.weather is not None:
        w = dataset.weather
        _feed_canonical(h, "weather")
        _feed_canonical(h, w.step_minutes)
        # D3: handle optional provenance=None explicitly without fabricating provenance.
        _feed_canonical(h, "weather_provenance")
        _feed_canonical(h, w.provenance)
        # D5: include weather interpretation metadata fields.
        _feed_canonical(h, "wind_reference_height_m")
        _feed_canonical(h, w.wind_reference_height_m)
        _feed_canonical(h, "wind_height_semantics")
        _feed_canonical(h, w.wind_height_semantics)
        _feed_canonical(h, "convention_note")
        _feed_canonical(h, w.convention_note)
        _feed_canonical(h, w.records)
    else:
        _feed_canonical(h, "weather:NONE")

    _feed_canonical(h, sorted(dataset.units, key=lambda u: u.unit_id))
    return f"ds_{h.hexdigest()[:24]}"


def compute_canonical_asset_catalogue_digest(assets: Any | None) -> str | None:
    """Compute a collision-free canonical SHA-256 digest over an AssetDataset catalogue.

    Hashes `FIRELINE_ASSET_CAT_V2|` with length-prefixed canonical typed primitives over:
    - `assets.dataset_name`
    - all fields of `assets.provenance` (`LayerProvenance`)
    - `len(assets.records)`
    - every field of every `AssetRecord` (including `name` and all `rec.provenance` fields),
      sorted deterministically by `asset_id`.

    Distinguishes `None` (`N;`) from `""` (`S:0:;`) and prevents delimiter collisions.
    """
    if assets is None:
        return None
    h = hashlib.sha256()
    h.update(b"FIRELINE_ASSET_CAT_V2|")
    _feed_canonical(h, "dataset_name")
    _feed_canonical(h, assets.dataset_name)
    _feed_canonical(h, "provenance")
    _feed_canonical(h, assets.provenance)
    sorted_recs = sorted(assets.records, key=lambda r: r.asset_id)
    _feed_canonical(h, "record_count")
    _feed_canonical(h, len(sorted_recs))
    for rec in sorted_recs:
        _feed_canonical(h, "record")
        _feed_canonical(h, rec)
    return f"assets_{h.hexdigest()[:16]}"
