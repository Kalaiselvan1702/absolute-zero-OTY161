# FIRELINE — Water Firebreak Topology Validation Report (Phase 2)

> **Scope & Status:** Phase 2 corrective topological hardening across FIRELINE's surface fire-spread engines (`PhysicsInformedSpreadModel`, `StochasticNeighborBaselineSpread`) and Moore-8 tactical/strategic topology consumers. No ember-spotting model, 10 m → 100 m raster-resampling rewrite, fleet expansion, or horizon extension was added in this phase.

---

## 1. Root Cause & Verified Before/After Defect Summary

Prior to Phase 2, ground-unit traversability (`TraversabilityGrid.can_step_diagonal` with `REQUIRE_BOTH_ORTHOGONAL_CLEAR`) prevented firefighting crews from crossing diagonally pinched corners, while both surface fire-spread engines checked destination burnability without verifying the two intervening orthogonal cells `(r, nc)` and `(nr, c)` for diagonal steps `(r, c) → (nr, nc)`:

- **`PhysicsInformedSpreadModel` (`src/fireline/simulation/spread_physics.py`):** `initialize_run` and `evaluate_neighbor_links` checked source/destination burnability and elevation validity, allowing surface fire to jump diagonally between diagonally touching burnable cells separated by two orthogonally flanking water (`landcover_code == 80`) or non-burnable cells.
- **`StochasticNeighborBaselineSpread` (`src/fireline/simulation/spread_baseline.py`):** Used an unconstrained 3×3 `scipy.ndimage.convolve` `_MOORE_KERNEL`, producing the same diagonal corner-bypass flaw.
- **Confirmed real Ooty pinch geometries (`real_ooty_public_v1`):**
  1. Pinch 1: permanent water at `(8, 35)` and `(9, 34)` separating `(8, 34)` and `(9, 35)`.
  2. Pinch 2: permanent water at `(37, 19)` and `(38, 20)` separating `(37, 20)` and `(38, 19)`.

Under the Phase 2 fix, every direct diagonal surface spread link `(r, c) → (r + dr, c + dc)` with `|dr| == 1` and `|dc| == 1` is rejected unless **both** intervening orthogonal cells `(r, c + dc)` and `(r + dr, c)` satisfy surface passability (`CellState != NON_BURNABLE` / burnable mask and valid elevation in physics).

---

## 2. Shared Connectivity Architecture & Modified Files

To preserve package layering without importing `fireline.agents` into `fireline.simulation`, pure geometric connectivity helpers live in `src/fireline/contracts/grid.py`:

| File | Exact Change | Complexity Impact |
| :--- | :--- | :--- |
| [grid.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/contracts/grid.py) | Added `is_diagonal_corner_clear(passable_mask, r0, c0, r1, c1, *, require_both_orthogonal=True)` and vectorized `diagonal_corner_clearance_slice(passable_mask, dr, dc, *, require_both_orthogonal=True)`. | `O(1)` scalar / `O(H·W)` single slice per diagonal offset |
| [traversability.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/agents/traversability.py) | Delegated `TraversabilityGrid.can_step_diagonal` corner checks to `is_diagonal_corner_clear`. | Unchanged (`O(1)`) |
| [spread_physics.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/spread_physics.py) | Masked static diagonal `valid_pair` / `dir_slope_factor` / `_link_valid_static` in `initialize_run` using `diagonal_corner_clearance_slice(elev_valid & burnable)`; gated `evaluate_neighbor_links` with explicit `blocked_reason="DIAGONAL_CORNER_OBSTRUCTED"` (and `"ELEVATION_NODATA"` for non-finite flank DEM); ensured `has_active_fronts` falls back safely when `_last_ros_grid is None`. | Computed once at `initialize_run`: `O(H·W)` across 4 diagonal offsets |
| [spread_baseline.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/simulation/spread_baseline.py) | Replaced `scipy.ndimage.convolve` `_MOORE_KERNEL` with explicit `_MOORE_OFFSETS` accumulation gated by `diagonal_corner_clearance_slice(surface_passable, dr, dc, require_both_orthogonal=True)` for both unclipped and `suppression_cutoff_minutes` paths; preserved `1 - (1 - p)^k` formula and `rng.random` step draws. | Same `O(8·H·W)` asymptotic work per step |
| [dispatch.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/agents/dispatch.py) | Updated `compute_target_spread_risk` to skip diagonal `UNBURNED` targets failing `is_diagonal_corner_clear`. | Unchanged (`O(8)` per target cell) |
| [candidate_gen.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/candidate_gen.py) | Updated `_count_unburned_moore_neighbors` to require `is_diagonal_corner_clear` against `cell_state != NON_BURNABLE`. | Unchanged (`O(8)` per burning cell) |
| [strategic.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/src/fireline/optimization/strategic.py) | Threaded `surface_passable` into `_compute_downstream_dag_attribution`, `_compute_forward_dag_cut_impact`, and `assess_strategic_containment` chokepoint neighbor counts via `is_diagonal_corner_clear`. | Unchanged (`O(N_front)` DAG) |
| [test_water_firebreak_topology.py](file:///e:/Ooty%20Hacks%202026/absolute_zero_fireline_package/tests/test_water_firebreak_topology.py) | Added 18 deterministic tests covering Cases A–J, real Ooty pinch geometries, `suppression_cutoff_minutes` baseline path, WorldCover category separation, and tactical/strategic Moore-8 consistency. | Offline test suite (`2.59s`) |

---

## 3. WorldCover Category & Connectivity Separation

- **Water vs non-water categories:** Permanent water retains `WATER_LANDCOVER_CODE == 80`. Built-up (`50`), bare/sparse vegetation (`60`), snow/ice (`70`), and wetland/moss categories remain distinct in `landcover_code` and `WorldCoverBurnabilityPolicy`. Non-burnable flanks (`50`, `60`, `70`) also block diagonal surface fire corner-cutting without being relabeled as water.
- **Fire-spread vs apparatus connectivity:** Built-up terrain (`50`) remains passable for ground firefighting apparatus under `TraversabilityPolicy` (`TraversabilityGrid.is_traversable(r, c) == True`), whereas permanent water (`80`) blocks apparatus access unless explicitly overridden. Surface fire treats all `NON_BURNABLE` flanks symmetrically as lacking surface fuel for corner bridging.

---

## 4. Before vs. After Verification Results

### 4.1 Controlled Topology Cases (`phase2_water_repro.py`)

Measured identically before edits and after all Phase 2 changes (using `StochasticNeighborBaselineSpread(0.95)`, `seed=42`, `PhysicsInformedSpreadModel()` with `enable_agents=False`, `horizon=6` unless noted):

| Case | Description | Before Fix (`phys_watch`, `stoch_watch`) | After Fix (`phys_watch`, `stoch_watch`) | Water Burned `(phys, stoch)` |
| :--- | :--- | :---: | :---: | :---: |
| `A_orthogonal_water_wall` | Full orthogonal water barrier `col == 3` | `(0, 0)` | `(0, 0)` | `(0, 0)` |
| `B_1cell_water_plus_1_builtup_pinch` | Corner flanks `(2,3)=80` & `(3,2)=50` | `(10, 10)` | `(0, 0)` | `(0, 0)` |
| `C_two_cell_water_pinch_2_3_and_3_2` | Two-cell diagonal water pinch `(2,3)=80` & `(3,2)=80` | `(10, 10)` | `(0, 0)` | `(0, 0)` |
| `D_diag_water_line_r_plus_c_5` | Synthetic diagonal ribbon `r + c == 5` | `(20, 28)` | `(0, 0)` | `(0, 0)` |
| `E1_ooty_pinch_8_35_and_9_34_iso` | Isolated Ooty pinch `(8,35)/(9,34)` | `(10, 10)` | `(0, 0)` | `(0, 0)` |
| `E2_ooty_pinch_37_19_and_38_20_iso` | Isolated Ooty pinch `(37,19)/(38,20)` | `(10, 10)` | `(0, 0)` | `(0, 0)` |
| `G_1step_nochain_target_3_3` | Single obstructed flank `(2,3)=80`, clear `(3,2)=40` (1-step direct) | — (direct jump allowed) | `phys=1, stoch_p1=1` (`UNBURNED`) | `(0, 0)` |
| `G_only_one_orth_obstructed_valid` | Same geometry over 6 steps (orthogonal detour via `(3,2)`) | `(10, 10)` (`parent=(2)` diag) | `(1, 1)` (detour via `(3,2)`) | `(0, 0)` |
| `F_open_diagonal_both_clear` | Both flanks burnable (diagonal preserved) | `(1, 1)` | `(1, 1)` | `(0, 0)` |
| `H_water_endpoint_wraparound` | Partial water wall `rows 1..5, col=3` | `(3, 21)` | `(2, 8)` | `(0, 0)` |

### 4.2 Curated 72-Step Scenario Impact (`seed=20261219`, `H=72`)

Rolling-horizon (`lookahead=8`, `replan_interval=6`, `max_candidates=8`, `max_targets=8`, `strategic_layer_enabled=True`, `replan_on_wind_shift=True`) vs. no-intervention (`HoldIdle`) baseline:

| Scenario | Before Fix (`HoldIdle` aff / burned) | After Fix (`HoldIdle` aff / burned) | Before Fix (`RH` aff / burned / burn / supp) | After Fix (`RH` aff / burned / burn / supp) |
| :--- | :---: | :---: | :---: | :---: |
| `WOODLAND_BASELINE` | `462 / 437` | `462 / 437` | `426 / 389 / 29 / 8` | `426 / 389 / 29 / 8` |
| `HIGH_WIND_SPREAD` | `751 / 722` | `751 / 722` | `718 / 685 / 25 / 8` | `718 / 685 / 25 / 8` |
| `TERRAIN_BOUNDARIES` | `1230 / 1156` | **`431 / 405`** | `572 / 527 / 28 / 17` | **`232 / 220 / 0 / 12`** |
| `RESOURCE_CONTAINMENT` | `558 / 550` | `558 / 550` | `556 / 540 / 8 / 8` | `556 / 540 / 8 / 8` |

Closing the diagonal water-pinch leak in `TERRAIN_BOUNDARIES` eliminated unphysical cross-water escape into the adjacent forest pocket, enabling clean `0`-burning-cell extinguishment under rolling-horizon dispatch (`burn=0`, `supp=12`). Scenarios without water-pinch escapes (`WOODLAND_BASELINE`, `HIGH_WIND_SPREAD`, `RESOURCE_CONTAINMENT`) are bit-for-bit identical before and after Phase 2.

### 4.3 Automated Test Suite Results

- Targeted water-topology suite: `.\.venv\Scripts\python.exe -m pytest tests\test_water_firebreak_topology.py -q` → **`18 passed in 2.59s`**.
- Complete offline regression suite: `.\.venv\Scripts\python.exe -m pytest -q` → **`435 passed, 2 warnings in 223.88s (0:03:43)`** (the 2 warnings are pre-existing Rasterio `NotGeoreferencedWarning` notices in `tests/test_raster_ingestion.py`).

---

## 5. Spotting-Mechanism Boundary & Required Future Interfaces

Ember spotting across water bodies remains **explicitly disabled** in Phase 2 (`PhysicsSpreadParameters` contains no spotting terms, and ordinary neighbor propagation never simulates long-range transport). Any future Stage 3/spotting module must run as an independent ignition-proposal mechanism separated from neighbor corner clearance, requiring:

1. **Source heat & lofting inputs:** `SimulationState.cell_state`, `burning` cell intensity/reaction rate (`fuel_consumed_mass` / flame length proxy), wind vector & speed at canopy/10 m height (`WeatherSeries`), and source landcover/canopy type (`landcover_code`).
2. **Transport & gap geometry:** Explicit water-body connectivity labels (`WATER_LANDCOVER_CODE == 80`) and directional shore-to-shore Euclidean gap distance in meters derived from `GridSpec.cell_size_m` (not uncalibrated cell-count shortcuts).
3. **Receptor fuel & moisture:** Downstream `burnable_mask`, `fuel_load_kg_m2`, `fuel_moisture_pct`, and `CellState == UNBURNED`.
4. **RNG & causal isolation:** An independent step-indexed RNG stream or draw separate from surface neighbor sampling so paired-seed CRN comparisons remain invariant when spotting is toggled.

---

## 6. Known Limitations

1. **100 m coarse grid discretization:** `GridSpec` uses `100 m` cell resolution (`1.0 ha`/cell). Narrow streams, irrigation channels, fire roads, or linear water bodies narrower than ~`100 m` may vanish under modal `10 m → 100 m` raster alignment or be dilated into full `100 m` barriers.
2. **No crossing infrastructure inventory:** Ground bridge/culvert crossings are not inferred from road masks without explicit verified crossing metadata.
3. **No spotting or plume transport:** Wind-driven firebrand jumps across wide or narrow water bodies are disabled; no real-world Ooty wildfire calibration or operational suppression guarantee is claimed.
