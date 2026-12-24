export type ProvenanceKind =
  | 'SYNTHETIC'
  | 'MEASURED'
  | 'OBSERVED'
  | 'DERIVED'
  | 'ESTIMATED'
  | 'UNKNOWN'
  | 'UNAVAILABLE'
  | 'EVALUATION_ONLY';
export type FindingSeverity = 'INFO' | 'WARNING' | 'ERROR';

export type DataModeId = 'MODE_A_SYNTHETIC' | 'MODE_B_REAL_CONTEXT' | 'MODE_C_REAL_DEMO_SIM';
export type MapViewMode = '2D' | '3D';

/**
 * Forward-compatible contract for THE BLACKOUT probabilistic outputs.
 * Kept explicitly null/unavailable until real backend inference outputs are exported.
 * Never populate with fabricated probabilities.
 */
export interface BlackoutProbabilisticState {
  scenario_id: 'CAL01' | 'BLIND01' | 'BLIND02';
  checkpoint_step: number;
  max_packet_available_step: number;
  evaluation_truth_exposed: false;
  p_burning: Float32Array | null;
  p_affected: Float32Array | null;
  p_newly_affected_plus_30m: Float32Array | null;
  p_newly_affected_plus_60m: Float32Array | null;
  uncertainty_entropy: Float32Array | null;
  source_disagreement: Float32Array | null;
}

export interface BlackoutPacketSummary {
  packet_id: string;
  source_id: string;
  event_step: number;
  available_step: number;
  reliability_state: 'TRUSTED' | 'DEGRADED' | 'CONFLICTING' | 'UNAVAILABLE';
}

export interface DatasetIdentity {
  dataset_id: string;
  dataset_status: string;
  provenance_kind: ProvenanceKind;
  grid_rows: number;
  grid_cols: number;
  cell_size_m: number;
  crs: string;
  transform: number[];
  landcover_source: string;
  burnable_mask_sha256: string;
  water_mask_sha256: string;
  burnable_count: number;
  non_burnable_count: number;
  water_count: number;
}

export interface ManifestDatasetEntry {
  label: string;
  mode: string;
  terrain_file: string;
  basemap_file?: string;
  identity: DatasetIdentity;
}

export interface GridSpec {
  rows: number;
  cols: number;
  cell_size_m: number;
  cell_area_ha: number;
  step_minutes: number;
  horizon_steps: number;
  crs: string;
  anchor_lat: number;
  anchor_lon: number;
  extent_lonlat: {
    west: number;
    south: number;
    east: number;
    north: number;
  };
}

export const CellState = {
  NON_BURNABLE: 0,
  UNBURNED: 1,
  BURNING: 2,
  BURNED: 3,
  SUPPRESSED: 4,
} as const;
export type CellStateCode = (typeof CellState)[keyof typeof CellState];

export type UnitStatus =
  | 'AVAILABLE'
  | 'DISPATCHED'
  | 'MOVING'
  | 'SUPPRESSING'
  | 'COOLDOWN'
  | 'UNAVAILABLE';

export type BaseLayerId =
  | 'terrain'
  | 'landcover'
  | 'burnable'
  | 'fuel'
  | 'moisture'
  | 'slope'
  | 'risk'
  | 'vulnerability'
  | 'partition';

export type AppViewId = 'twin' | 'containment' | 'analytics' | 'provenance' | 'blackout';

export type BlackoutLayerId =
  | 'p_burning_now'
  | 'p_affected_now'
  | 'p_new_affected_30m'
  | 'p_new_affected_60m'
  | 'predictive_entropy_now'
  | 'thermal_conflict_score'
  | 'coverage';

export interface BlackoutAdvisoryAssignment {
  unit_id: string;
  policy: string;
  target_cell: string | null;
  target_row: number | null;
  target_col: number | null;
  travel_distance_m: number;
  estimated_travel_min: number;
  expected_risk_score: number;
  p_burning_now: number | null;
  p_new_affected_30m: number | null;
  p_new_affected_60m: number | null;
  predictive_entropy_now: number | null;
  thermal_source_count: number | null;
  thermal_conflict_score: number | null;
  capacity_cells_allocated: number;
  feasible: boolean;
  reason: string;
}

export interface BlackoutAdvisoryPayload {
  scenario_id: string;
  checkpoint_step: number;
  advisory_only: true;
  mutates_simulation_state: false;
  mutates_phase7_3_dispatch: false;
  readiness_status: string;
  comparison: {
    baseline: Record<string, number>;
    belief_aware: Record<string, number>;
    delta_expected_risk_covered: number;
    delta_p_burning_covered: number;
    delta_p_new_30m_covered: number;
    delta_p_new_60m_covered: number;
    delta_travel_distance_m: number;
  };
  experimental_particle_summary: {
    label: string;
    n_particles: number;
    seed: number;
    baseline_mean_hits: number;
    belief_aware_mean_hits: number;
    delta_mean_hits: number;
    delta_p10_p90: [number, number];
    disclaimer: string;
  };
  baseline_assignments: BlackoutAdvisoryAssignment[];
  belief_aware_assignments: BlackoutAdvisoryAssignment[];
}

export interface BlackoutUnitRecord {
  unit_id: string;
  start_cell: string;
  start_row: number;
  start_col: number;
  speed_m_per_min: number;
  capacity_cells: number;
  cooldown_min: number;
}

export interface BlackoutFixtureManifest {
  source?: 'LIVE_PYTHON_BACKEND' | 'PYTHON_ENGINE_EXPORT';
  schema_version: string;
  generated_utc: string;
  dataset_id: string;
  grid_rows: number;
  grid_cols: number;
  cell_size_m: number;
  burnable_mask_sha256: string;
  evaluation_truth_exposed: false;
  current_state_readiness: string;
  forecast_model_selected: string;
  forecast_readiness: string;
  advisory_version: string;
  future_active_burning_status: string;
  scenarios: Array<'CAL01' | 'BLIND01' | 'BLIND02'>;
  checkpoints: number[];
  units: BlackoutUnitRecord[];
  entries: Array<{
    scenario_id: 'CAL01' | 'BLIND01' | 'BLIND02';
    checkpoint_step: number;
    checkpoint_minute: number;
    is_blind_scenario: boolean;
    file: string;
    eligible_thermal_packets: number;
    eligible_weather_packets: number;
  }>;
  limitations: string[];
}

export interface BlackoutSnapshotPayload {
  source?: 'LIVE_PYTHON_BACKEND' | 'PYTHON_ENGINE_EXPORT';
  schema_version: string;
  scenario_id: 'CAL01' | 'BLIND01' | 'BLIND02';
  checkpoint_step: number;
  checkpoint_minute: number;
  grid_rows: number;
  grid_cols: number;
  cell_size_m: number;
  burnable_mask_sha256: string;
  evaluation_truth_exposed: false;
  has_evaluation_labels: false;
  is_blind_scenario: boolean;
  readiness_status: string;
  current_state_readiness: string;
  calibration_status?: string;
  protected_region_vuln_exposure?: string | null;
  model_version: string;
  pipeline_sha256: string;
  replay_provenance_id: string;
  max_packet_available_step: number;
  eligible_thermal_packets: number;
  eligible_weather_packets: number;
  late_thermal_excluded: number;
  late_weather_excluded: number;
  future_active_burning_status: string;
  burnable: number[];
  p_unaffected_now: number[];
  p_affected_not_burning_now: number[];
  p_burning_now: number[];
  p_affected_now: number[];
  p_new_affected_30m: number[];
  p_new_affected_60m: number[];
  predictive_entropy_now: number[];
  thermal_source_count: number[];
  thermal_conflict_score: Array<number | null>;
  thermal_observation_age_steps: Array<number | null>;
  weather_summary?: {
    eligible_packets: number;
    valid_wind_packets: number;
    mean_wind_speed_m_s: number | null;
    mean_wind_from_deg: number | null;
    mean_temp_c: number | null;
    mean_humidity_pct: number | null;
    max_available_step: number | null;
  };
  units?: BlackoutUnitRecord[];
  terrain_elevation_m?: Array<number | null>;
  terrain_slope_deg?: Array<number | null>;
  advisory: BlackoutAdvisoryPayload;
}

export interface WeatherStep {
  step: number;
  elapsed_minutes: number;
  temperature_c: number;
  relative_humidity_pct: number;
  wind_speed_m_s: number;
  wind_direction_from_deg: number;
  wind_direction_to_deg: number;
  wind_drow: number;
  wind_dcol: number;
  precipitation_mm_per_10min: number;
}

export type ResourceCategory =
  | 'ABSTRACT_LEGACY_UNIT'
  | 'GROUND_CREW'
  | 'FIRE_ENGINE'
  | 'WATER_TENDER'
  | 'SPECIALIST_SUPPRESSION_TEAM'
  | 'CUSTOM_SUPPRESSION_RESOURCE';

export type ResourceLifecycleState =
  | 'AVAILABLE'
  | 'MOBILISING'
  | 'TRAVELLING'
  | 'ASSIGNED'
  | 'SUPPRESSING'
  | 'RETURNING'
  | 'REFILLING'
  | 'COOLDOWN'
  | 'RECOVERING'
  | 'UNAVAILABLE';

export interface UnitSpec {
  unit_id: string;
  row: number;
  col: number;
  travel_speed_m_s: number;
  suppression_capacity_units: number;
  suppression_rate_units_per_min: number;
  cooldown_minutes: number;
  initial_status: UnitStatus;
  lifecycle_state?: ResourceLifecycleState;
  partition: string;
  starts_on_non_burnable: boolean;
  landcover_code: number;
  operating_profile_provenance: string;
  resource_category?: ResourceCategory;
  is_abstract_legacy?: boolean;
  personnel_headcount?: number | null;
  crew_id?: string | null;
  apparatus_id?: string | null;
  apparatus_type?: string | null;
  water_tank_capacity_litres?: number | null;
  remaining_water_litres?: number | null;
  supported_task_categories?: string[];
  unknown_capabilities?: string[];
}

export interface UnitSnapshot {
  unit_id: string;
  row: number;
  col: number;
  status: UnitStatus;
  lifecycle_state?: ResourceLifecycleState;
  resource_category?: ResourceCategory;
  is_abstract_legacy?: boolean;
  personnel_headcount?: number | null;
  apparatus_id?: string | null;
  apparatus_type?: string | null;
  water_tank_capacity_litres?: number | null;
  remaining_water_litres?: number | null;
  remaining_capacity_units: number;
  total_capacity_units: number;
  remaining_cooldown_minutes: number;
  fire_cell: [number, number] | null;
  engagement_cell: [number, number] | null;
  accumulated_travel_distance_m: number;
  accumulated_suppression_effort_units: number;
  targets_suppressed_count: number;
}

export interface RouteOverlay {
  unit_id: string;
  start_step: number;
  from_cell: [number, number];
  engagement_cell: [number, number];
  fire_cell: [number, number] | null;
  total_distance_m: number;
  estimated_travel_minutes: number;
  waypoints: [number, number][];
}

export interface AgentEventRecord {
  step: number;
  elapsed_minutes: number;
  type: string;
  unit_id: string;
  position: [number, number] | null;
  target_cell: [number, number] | null;
  engagement_cell: [number, number] | null;
  reason: string;
}

export interface SimulationFrameRaw {
  step: number;
  elapsed_minutes: number;
  cell_state_rle: number[];
  burning_cells: number;
  burned_cells: number;
  suppressed_cells: number;
  unburned_cells: number;
  non_burnable_cells: number;
  affected_area_ha: number;
  burned_area_ha: number;
  suppressed_area_ha: number;
  fuel_consumed_kg: number;
  fuel_remaining_kg: number;
  units: UnitSnapshot[];
}

export interface SimulationRun {
  run_id: string;
  label: string;
  policy_name: string;
  description: string;
  dataset_identity?: DatasetIdentity;
  simulation_id: string;
  spread_model_name: string;
  agents_enabled: boolean;
  source: 'LIVE_PYTHON_BACKEND' | 'PYTHON_ENGINE_EXPORT';
  completion_reason: string;
  steps_executed: number;
  dispatch_checkpoint_step?: number;
  calibration_status?: string;
  protected_region_vuln_exposure?: string | null;
  asset_exposure_status?: string | null;
  final_metrics: {
    burning_cells: number;
    burned_cells: number;
    suppressed_cells: number;
    total_affected_cells: number;
    burned_area_ha: number;
    suppressed_area_ha: number;
    suppression_capacity_consumed_units: number;
    targets_suppressed_count: number;
    fuel_consumed_mass_kg_informational: number;
    fuel_mass_within_tolerance: boolean;
    fuel_mass_conservation_error_kg: number;
  };
  routes: Record<string, RouteOverlay>;
  agent_events: AgentEventRecord[];
  frames: SimulationFrameRaw[];
}

export interface StrategyAssignment {
  unit_id: string;
  from_cell: [number, number];
  fire_cell: [number, number] | null;
  engagement_cell: [number, number] | null;
  reason: string;
  waypoints: [number, number][];
}

export interface RankedCandidate {
  candidate_id: string;
  label: string;
  category: string;
  secondary_categories: string[];
  is_mandatory_anchor: boolean;
  mandatory_anchor_roles: string[];
  objective_rank: number;
  dense_objective_rank: number;
  is_official_winner: boolean;
  tied_with_candidate_ids: string[];
  deciding_tier_name: string | null;
  deciding_metric_name: string | null;
  empirical_relation: string | null;
  metrics: {
    new_exposed_criticality_sum: number | null;
    new_exposed_assets_count: number | null;
    new_ignited_area_ha: number | null;
    non_containment_rate: number | null;
    containment_rate: number | null;
    containment_time_minutes: number | null;
    final_active_burning_area_ha: number | null;
    capacity_consumed_units: number | null;
    travel_distance_m: number | null;
    fuel_consumed_mass_kg_informational: number | null;
  };
  assignments: StrategyAssignment[];
}

export interface OptimizationResult {
  checkpoint_step: number;
  checkpoint_elapsed_minutes: number;
  rollout_horizon_steps: number;
  search_mode: string;
  official_winner_candidate_id: string | null;
  official_ranking_eligible: boolean;
  batch_completeness: string;
  inference_applicability: string;
  confirmatory_inference: 'SUPPRESSED' | 'ENABLED';
  confirmatory_suppression_reasons: string[];
  operational_certification: boolean;
  effective_asset_tier_enabled: boolean;
  effective_cost_tier_enabled: boolean;
  spread_model_crn_mode: string;
  follow_on_policy_name: string;
  calibration_status?: string;
  protected_region_vuln_exposure?: string | null;
  limitations: string[];
  warnings: string[];
  ranked_candidates: RankedCandidate[];
}

export interface RawAnomalyNote {
  raw_scenario_id: string;
  finding_code: string;
  raw_cell: [number, number];
  landcover_code: number;
  policy: string;
  note: string;
}

export interface IgnitionSpec {
  row: number;
  col: number;
  step: number;
  intensity: number;
}

export interface ScenarioData {
  scenario_id: string;
  dataset_id?: string;
  dataset_identity?: DatasetIdentity;
  display_name: string;
  short_name: string;
  description: string;
  demonstration_objective?: string;
  provenance_banner?: string;
  environmental_config?: string;
  terrain_fuel_provenance?: string;
  weather_wind_config?: string;
  resource_config?: string;
  seed?: number;
  deterministic?: boolean;
  is_demo_variant: boolean;
  raw_anomaly: RawAnomalyNote | null;
  fuel_moisture_multiplier: number;
  ignitions: IgnitionSpec[];
  wind_shift_step: number | null;
  source: 'LIVE_PYTHON_BACKEND' | 'PYTHON_ENGINE_EXPORT';
  calibration_status?: string;
  protected_region_vuln_exposure?: string | null;
  runs: SimulationRun[];
  hcmapc?: HcmapcComparisonArm | null;
  optimization: OptimizationResult | null;
}

export interface LayerProvenanceRow {
  name: string;
  kind: ProvenanceKind;
  provenance?: ProvenanceKind | string;
  source_name: string;
  units: string;
  native_resolution: string;
  nodata_pct: number | null;
  coverage_pct: number | null;
  coverage_status?: 'MEASURED' | 'ESTIMATED' | 'UNAVAILABLE';
  limitations: string;
}

export interface ValidationFinding {
  code: string;
  severity: FindingSeverity;
  component: string;
  message: string;
}

export interface PartitionStats {
  code: number;
  cell_count: number;
  units: string[];
}

export interface TerrainPayloadRaw {
  source: 'LIVE_PYTHON_BACKEND' | 'PYTHON_ENGINE_EXPORT';
  dataset_id?: string;
  dataset_identity?: DatasetIdentity;
  dataset_name: string;
  dataset_status: string;
  provenance_kind: ProvenanceKind;
  grid: GridSpec;
  layers: {
    elevation_m: (number | null)[];
    slope_deg: (number | null)[];
    landcover_code: number[];
    burnable_mask: number[];
    partition_mask: number[];
    effective_fuel_load_kg_m2: (number | null)[];
    fuel_moisture_pct: (number | null)[];
    heuristic_ignition_risk_score: (number | null)[];
    risk_category: number[];
    vulnerability_score_s01_proxy: (number | null)[];
  };
  landcover_labels: Record<string, string>;
  partition_stats: Record<string, PartitionStats>;
  risk_semantics: string;
  risk_active_weights: Record<string, number>;
  risk_missing_features: Record<string, string>;
  vulnerability_semantics: string;
  calibration_status?: string;
  protected_region_vuln_exposure?: string | null;
  weather: WeatherStep[];
  units: UnitSpec[];
  resource_catalogue_summary?: Record<string, unknown>;
  logistics?: {
    configured: boolean;
    depots: Array<Record<string, unknown>>;
    water_sources: Array<Record<string, unknown>>;
    water_access_points: Array<Record<string, unknown>>;
  };
  layer_provenance: LayerProvenanceRow[];
  validation_findings: ValidationFinding[];
}

/** Decoded typed arrays for blazing-fast Canvas 2D rendering */
export interface TerrainDecoded extends Omit<TerrainPayloadRaw, 'layers'> {
  layers: {
    elevation_m: Float32Array;
    slope_deg: Float32Array;
    landcover_code: Uint8Array;
    burnable_mask: Uint8Array;
    partition_mask: Uint8Array;
    effective_fuel_load_kg_m2: Float32Array;
    fuel_moisture_pct: Float32Array;
    heuristic_ignition_risk_score: Float32Array;
    risk_category: Int8Array;
    vulnerability_score_s01_proxy: Float32Array;
  };
  elevationRange: [number, number];
  slopeRange: [number, number];
  fuelRange: [number, number];
  moistureRange: [number, number];
}

export interface ManifestScenarioEntry {
  scenario_id: string;
  dataset_id?: string;
  display_name: string;
  short_name: string;
  description: string;
  demonstration_objective?: string;
  provenance_banner?: string;
  environmental_config?: string;
  terrain_fuel_provenance?: string;
  weather_wind_config?: string;
  resource_config?: string;
  seed?: number;
  deterministic?: boolean;
  wind_shift_step?: number | null;
  checkpoint_step?: number;
  is_demo_variant: boolean;
  has_raw_anomaly: boolean;
  has_optimization: boolean;
  run_count: number;
  max_steps: number;
  ignition_count: number;
  file: string;
}

export interface FixtureManifest {
  source?: 'LIVE_PYTHON_BACKEND' | 'PYTHON_ENGINE_EXPORT';
  fireline_version: string;
  exported_at_utc: string;
  generator: string;
  dataset_status: string;
  grid_shape: [number, number];
  cell_size_m: number;
  horizon_steps: number;
  step_minutes: number;
  total_area_ha: number;
  non_claims: string[];
  terrain_file: string;
  datasets?: Record<string, ManifestDatasetEntry>;
  scenarios: ManifestScenarioEntry[];
}

export type ComplianceStatus =
  | 'IMPLEMENTED'
  | 'PARTIALLY IMPLEMENTED'
  | 'NOT IMPLEMENTED'
  | 'NOT AVAILABLE / BLOCKED';

export interface ComplianceMatrixRow {
  id: string;
  requirement: string;
  status: ComplianceStatus;
  evidence: string;
}

export interface Mission01Evidence {
  canonical_grid_contract: {
    rows: number;
    cols: number;
    cell_size_m: number;
    cell_area_ha: number;
    total_area_ha: number;
    simulation_interval_minutes: number;
    standard_horizon_steps: number;
    standard_horizon_minutes: number;
    crs: string;
    transform: number[];
    anchor_name: string;
    anchor_lat: number;
    anchor_lon: number;
  };
  real_imagery_layer: {
    file: string;
    width_px: number;
    height_px: number;
    display_pixel_size_m: number;
    simulation_resolution_m: number;
    crs: string;
    acquired_at_utc: string;
    elevation_range_m: [number, number];
    worldcover_percent_by_code: Record<string, number>;
    sources: Array<{
      name: string;
      native_resolution: string;
      crs: string;
      attribution: string;
    }>;
    scope_warning: string;
  };
  benchmark_phase_7_2_4: {
    suite_version: string;
    timestamp_utc: string;
    python_version: string;
    deterministic_repeat_identical: boolean | null;
    stochastic_crn_repeat_identical: boolean | null;
    input_order_invariant: boolean | null;
    budget_truncated_rejected_default: boolean | null;
    zero_fire_rejected_default: boolean | null;
    disjoint_r4_seed_sets_agree: boolean | null;
    distinct_winners_across_sweeps: string[];
    seed_sweeps: Array<{
      name: string | null;
      replications: number | null;
      seeds: number[] | null;
      winner: string | null;
      confirmatory: string | null;
      holm_rejections: number | null;
    }>;
    note: string;
  };
  mission01_compliance_matrix: ComplianceMatrixRow[];
}

export type SimulationSessionStatus =
  | 'READY'
  | 'RUNNING'
  | 'PAUSED'
  | 'PAUSED_WEATHER_UNAVAILABLE'
  | 'COMPLETED'
  | 'FAILED';

export interface BackendHealthPayload {
  status: string;
  source: 'LIVE_PYTHON_BACKEND';
  fireline_version: string;
  python_version: string;
  uptime_seconds: number;
  engine_ready: boolean;
  curated_scenario_count: number;
  datasets: Record<
    string,
    { available: boolean; error?: string | null; burnable_mask_sha256: string | null }
  >;
  blackout: {
    available: boolean;
    initialized: boolean;
    data_dir_name: string | null;
    error: string | null;
    scenarios: string[];
    checkpoints: number[];
    current_state_readiness: string | null;
    forecast_model_selected: string | null;
    forecast_readiness: string | null;
    evaluation_truth_exposed: false;
  };
  analyst: {
    enabled: boolean;
    configured: boolean;
    sdk_installed: boolean;
    available: boolean;
    status: string;
    reason: string;
    model_id: string;
    ai_generated_label?: string;
  };
}

export type PolicyMode =
  | 'rolling_horizon'
  | 'rolling_horizon_fixed'
  | 'adaptive_multi_agent'
  | 'dispatch_from_checkpoint'
  | 'nearest_feasible'
  | 'risk_aware_dispatch'
  | 'no_new_dispatch'
  | 'hcmapc'
  | 'cooperative_predictive';

export type VerifiedExtinctionStatus =
  | 'ACTIVE'
  | 'SUPPRESSED'
  | 'CONTAINED'
  | 'RESIDUAL_BURNING'
  | 'MOP_UP'
  | 'VERIFIED_EXTINCTION'
  | 'RESOURCE_LIMITED'
  | 'UNREACHABLE'
  | 'UNSAFE_TO_ATTACK'
  | 'HORIZON_REACHED'
  | 'WEATHER_INPUT_EXHAUSTED';

export type SyntheticReservesStatus =
  | 'SYNTHETIC_UNCALIBRATED_ACTIVE'
  | 'UNAVAILABLE'
  | 'DISABLED'
  | 'NOT_APPLICABLE';

export interface HcmapcFleetInventoryLedger {
  total_configured: number;
  initial_active: number;
  deployable_reserves: number;
  mobilising: number;
  travelling: number;
  committed: number;
  unavailable: number;
  fatigued_resting: number;
  refilling_maintenance: number;
  unfulfilled_external_requests: number;
  by_resource_category: Record<string, number>;
  resource_ids_by_bucket: Record<string, string[]>;
}

export interface HcmapcOperationalCosts {
  personnel_hours: number;
  apparatus_hours: number;
  water_consumed_litres: number;
  water_replenished_litres: number;
  mobilisation_cost: number;
  travel_distance_m: number;
  idle_steps: number;
  total_capacity_consumed_units: number;
  overdeployment_waste_units: number;
  total_estimated_cost: number;
}

export interface HcmapcSessionSummary {
  verified_extinction_status: VerifiedExtinctionStatus;
  terminal_status: IncidentTerminalStatus;
  synthetic_reserves_status?: SyntheticReservesStatus | string;
  fleet_inventory_ledger: HcmapcFleetInventoryLedger;
  operational_costs: HcmapcOperationalCosts;
}

export interface HcmapcComparisonArm extends SimulationRun {
  synthetic_reserves_status?: SyntheticReservesStatus | string;
  verified_extinction_status?: VerifiedExtinctionStatus;
  terminal_status?: IncidentTerminalStatus;
  extinction_verified?: boolean;
  extinction_step?: number | null;
  extinction_elapsed_minutes?: number | null;
  operational_costs?: HcmapcOperationalCosts;
  final_ledger?: HcmapcFleetInventoryLedger;
}

export interface HcmapcRefillState {
  is_refilling: boolean;
  refill_remaining_minutes: number;
  water_access_id: string | null;
  water_source_id: string | null;
}

export interface HcmapcActiveUnit {
  unit_id: string;
  category: ResourceCategory | string;
  apparatus_type: string | null;
  status: UnitStatus;
  lifecycle_state: ResourceLifecycleState | string;
  location_kind: string;
  is_reserve_mobilised: boolean;
  depot_id: string | null;
  coordinates: [number, number];
  row: number;
  col: number;
  planned_route: [number, number][];
  destination: [number, number] | null;
  target_fire_cell: [number, number] | null;
  distance_remaining_m: number | null;
  effective_speed_mps: number | null;
  dispatch_step: number | null;
  eta_step: number | null;
  actual_arrival_step: number | null;
  current_tactic: string;
  task_id: string | null;
  is_coalition_member: boolean;
  fatigue_fraction: number | null;
  water_remaining_litres: number | null;
  water_capacity_litres: number | null;
  refill_state: HcmapcRefillState;
  remaining_capacity_units: number | null;
  total_capacity_units: number | null;
  remaining_cooldown_minutes: number | null;
}

export interface HcmapcShortfallReport {
  request_id: string;
  requested_step: number;
  target_cell: [number, number];
  requested_count: number;
  fulfilled_count: number;
  shortfall: number;
  missing_category: string;
  estimated_lead_time_min: number | null;
  infeasible_reason: string;
  dataset_status: string;
  provenance_note: string;
}

export interface HcmapcResourceShortfall {
  has_shortfall: boolean;
  unfulfilled_external_requests: number;
  unclaimed_tasks_count: number;
  synthetic_reserves_status: SyntheticReservesStatus | string;
  refusal_reason: string | null;
  shortfall_reports: HcmapcShortfallReport[];
}

export interface HcmapcHorizonSnapshot {
  horizon_minutes: number;
  horizon_steps: number;
  available: boolean;
  unavailable_reason: string | null;
  predicted_perimeter_count: number;
  predicted_perimeter_cells: [number, number][];
  predicted_newly_ignited_count: number;
  predicted_burning_count: number;
  predicted_burning_cells?: [number, number][];
  predicted_affected_area_ha: number;
  predicted_affected_area_ha_std: number;
  predicted_new_ignited_area_ha: number;
  predicted_new_ignited_area_ha_std: number;
  expected_perimeter_growth_ha_per_step: number;
  head_fire_cells: [number, number][];
  flank_fire_cells: [number, number][];
  rear_fire_cells: [number, number][];
  spot_fire_risk_cells: [number, number][];
  high_risk_corridor_cells: [number, number][];
  wind_to_vector_drow_dcol: [number, number] | null;
  spread_vector_drow_dcol: [number, number];
}

export interface HcmapcSpotFireRiskCell {
  cell: [number, number];
  source_cell: [number, number];
  distance_m: number;
  water_crossing: boolean;
  water_gap_m: number;
  source_intensity_kw_per_m: number;
  transport_likelihood: number;
  ember_viability: number;
  ignition_probability: number;
  combined_risk: number;
  spotting_enabled_in_model: boolean;
}

export interface HcmapcInterceptionOpportunity {
  unit_id: string;
  unit_category: string;
  target_cell: [number, number];
  engagement_cell: [number, number];
  sector_role: string | null;
  safe_and_feasible: boolean;
  rejection_reasons: string[];
  predicted_fire_arrival_minutes: number;
  predicted_arrival_std_minutes: number;
  conservative_arrival_minutes: number;
  resource_eta_minutes: number;
  route_distance_m: number;
  setup_overhead_minutes: number;
  suppression_work_minutes: number;
  setup_duration_minutes: number;
  remaining_intervention_window_minutes: number;
  conservative_intervention_window_minutes: number;
  required_effort_units: number;
  predicted_intensity_kw_per_m: number;
  unit_max_intensity_kw_per_m: number | null;
  intensity_compatible: boolean;
  approach_safe: boolean;
  is_anchored: boolean;
  anchor_barrier_count: number;
  anchor_types: string[];
  ignition_probability: number;
  expected_downwind_spread_prevented_ha: number;
  interception_score: number;
}

export interface HcmapcPredictedFireFronts {
  available: boolean;
  reason?: string;
  causal_mode: string;
  decision_step: number;
  observed_cells: {
    burning: [number, number][];
    burned: [number, number][];
    suppressed: [number, number][];
    burning_count: number;
    burned_count: number;
    suppressed_count: number;
    affected_area_ha: number;
  };
  horizons: Record<string, HcmapcHorizonSnapshot>;
  expected_perimeter_growth_ha_per_step: number;
  spread_uncertainty: Record<string, unknown> | null;
  spot_fire_risk_cells: HcmapcSpotFireRiskCell[];
  sectors: Array<Record<string, unknown>>;
  interception_opportunities: {
    safe_opportunities: HcmapcInterceptionOpportunity[];
    rejected_count: number;
    recommended_assignments_by_unit: Record<string, HcmapcInterceptionOpportunity>;
    unassigned_unit_reasons: Record<string, string>;
  };
}

export interface HcmapcTask {
  task_id: string;
  fire_cell: [number, number];
  sector_id: string;
  sector_type: string;
  tactic: string;
  required_effort_units: number;
  remaining_effort_units: number;
  burnout_elapsed_min: number | null;
  predicted_intensity_kw_per_m: number;
  downstream_spread_cells: number;
  is_spot: boolean;
  priority_score: number;
  merged_cells?: [number, number][];
  status: string;
}

export interface HcmapcEvaluatedPackage {
  package_id: string;
  initial_units_count: number;
  reserves_mobilised_count: number;
  extinction_verified: boolean;
  verified_status: VerifiedExtinctionStatus | string;
  terminal_status: IncidentTerminalStatus | string;
  total_estimated_cost: number;
  total_configured: number;
}

export interface HcmapcMinimumFeasibleFleet {
  feasible: boolean;
  selected_package_id: string | null;
  evaluated_packages: HcmapcEvaluatedPackage[];
  shortfalls: HcmapcShortfallReport[];
  synthetic_uncalibrated: boolean;
  not_global_optimum_proof: true;
  optimality_scope: string;
  calibration_status: string;
}

export interface HcmapcStatePayload {
  source: 'LIVE_PYTHON_BACKEND';
  session_id: string;
  scenario_id: string;
  dataset_id: string;
  policy_mode: PolicyMode | string;
  hcmapc_active: boolean;
  status: SimulationSessionStatus;
  current_step: number;
  elapsed_minutes: number;
  completed: boolean;
  completion_reason: string;
  detection_delay_steps: number;
  incident_detected: boolean;
  earliest_detection_step: number | null;
  use_synthetic_reserves_requested: boolean;
  use_synthetic_reserves_active: boolean;
  synthetic_reserves_status: SyntheticReservesStatus | string;
  synthetic_reserves_refused_reason: string | null;
  verified_extinction_status: VerifiedExtinctionStatus;
  terminal_status: IncidentTerminalStatus;
  extinction_verified: boolean;
  pending_ignitions_remaining: number;
  fleet_inventory_ledger: HcmapcFleetInventoryLedger;
  active_units: HcmapcActiveUnit[];
  mobilisation_requests: Array<Record<string, unknown>>;
  refill_requests: Array<Record<string, unknown>>;
  resource_demand: Record<string, unknown> | null;
  resource_shortfall: HcmapcResourceShortfall;
  predicted_fire_fronts: HcmapcPredictedFireFronts;
  active_tasks: HcmapcTask[];
  coalition_cells: [number, number][];
  operational_costs: HcmapcOperationalCosts;
  minimum_feasible_fleet: HcmapcMinimumFeasibleFleet | null;
  disclosure_metadata: {
    calibration_status: string;
    asset_exposure_status: string;
    protected_region_vuln_exposure: string;
    not_global_optimum_proof: boolean;
    limitations: string[];
  };
}

export interface SimulationSessionPayload {
  source: 'LIVE_PYTHON_BACKEND';
  session_id: string;
  engine_simulation_id: string;
  scenario_id: string;
  dataset_id: string;
  dataset_identity: DatasetIdentity;
  seed: number;
  policy_mode: PolicyMode | string;
  status: SimulationSessionStatus;
  current_step: number;
  steps_completed: number;
  total_steps: number;
  operational_horizon_steps?: number;
  max_operational_horizon_steps?: number;
  weather_continuation_policy?: string | null;
  weather_missing_report?: Record<string, unknown> | null;
  weather_coverage?: WeatherCoverageSummary | null;
  pause_reason?: string | null;
  terminal_status?: IncidentTerminalStatus | null;
  terminal_reason_detail?: string | null;
  verified_extinction_status?: VerifiedExtinctionStatus | null;
  detection_delay_steps?: number;
  use_synthetic_reserves?: boolean;
  synthetic_reserves_status?: SyntheticReservesStatus | string;
  hcmapc_summary?: HcmapcSessionSummary | null;
  calibration_status?: string;
  protected_region_vuln_exposure?: string | null;
  asset_exposure_status?: string | null;
  completed: boolean;
  completion_reason: string;
  error_message: string | null;
  created_utc: string;
  updated_utc: string;
  current_frame: SimulationFrameRaw | null;
  live_run: SimulationRun;
  optimization: OptimizationResult | null;
  logistics_configured?: boolean;
  extinction_decision?: UnifiedExtinctionDecisionPayload | null;
  scenario_bundle?: ScenarioData;
}

export type IncidentTerminalStatus =
  | 'EXTINGUISHED'
  | 'CONTAINED'
  | 'RESOURCE_LIMITED'
  | 'UNREACHABLE'
  | 'UNSAFE_TO_ATTACK'
  | 'HORIZON_REACHED'
  | 'WEATHER_INPUT_EXHAUSTED'
  | 'ACTIVE';

export interface UnifiedExtinctionDecisionPayload {
  source?: 'LIVE_PYTHON_BACKEND';
  session_id?: string;
  scenario_id?: string;
  step: number;
  elapsed_minutes: number;
  replan_trigger: {
    step: number;
    trigger_codes: string[];
    should_replan: boolean;
    summary: string;
  };
  terminal_status: IncidentTerminalStatus;
  terminal_reason_detail: string;
  extinction_feasible: boolean;
  task_plan: Record<string, unknown> | null;
  assignment_plan: Record<string, unknown> | null;
  logistics_plan: Record<string, unknown> | null;
  demand_summary: Record<string, unknown>;
  total_step_wall_time_ms: number;
}

export interface SessionLogisticsResource {
  resource_id: string;
  resource_category: ResourceCategory;
  is_abstract_legacy: boolean;
  crew: Record<string, unknown> | null;
  apparatus: Record<string, unknown> | null;
  lifecycle_state: ResourceLifecycleState;
  location_kind: string;
  depot_id: string | null;
  current_location: [number, number];
  destination: [number, number] | null;
  route: {
    waypoints: [number, number][];
    total_distance_m: number;
    estimated_travel_minutes: number;
  } | null;
  mobilisation_started_step: number | null;
  mobilisation_delay_remaining_min: number;
  eta_minutes: number | null;
  arrival_step: number | null;
  remaining_suppression_capacity_units: number | null;
  remaining_water_litres: number | null;
  water_calibration_present: boolean;
  replenishment_status: string;
  water_access_id: string | null;
  refill_remaining_minutes: number;
  recovery_status: {
    active: boolean;
    recovery_kind: string | null;
    recovery_remaining_minutes: number;
    maintenance_cleared: boolean;
    fatigue_cleared: boolean;
  };
  unavailability_reason: string | null;
}

export interface SessionLogisticsPayload {
  source: 'LIVE_PYTHON_BACKEND';
  configured: boolean;
  session_id: string;
  scenario_id: string;
  step: number;
  elapsed_minutes: number;
  depots: Array<Record<string, unknown>>;
  water_sources: Array<Record<string, unknown>>;
  water_access_points: Array<Record<string, unknown>>;
  resources: SessionLogisticsResource[];
  availability_forecast: Record<string, unknown> | null;
  recent_events: Array<Record<string, unknown>>;
}

export interface WeatherCoverageSummary {
  current_step: number;
  requested_horizon_steps: number;
  step_minutes: number;
  contiguous_horizon_steps: number;
  available_steps_in_window: number;
  covered_until_step: number | null;
  first_missing_step: number | null;
  observed_count: number;
  forecast_count: number;
  synthetic_count: number;
  missing_count: number;
  covers_requested_horizon: boolean;
  continuation_available: boolean;
  continuation_policy: string;
  active_sources: string[];
  causal_only: boolean;
  decision_step: number | null;
  is_real_dataset: boolean;
  synthetic_permitted: boolean;
  first_missing_report: Record<string, unknown> | null;
}

export type WeatherCategoryTag = 'OBSERVED' | 'FORECAST' | 'SYNTHETIC_FUTURE' | 'ESTIMATED';

export interface SessionWeatherRecordPoint {
  step: number;
  elapsed_minutes: number;
  temperature_c: number;
  relative_humidity_pct: number;
  wind_speed_m_s: number;
  wind_direction_from_deg: number;
  wind_direction_to_deg: number;
  category: WeatherCategoryTag;
  uncertainty_wind_speed_std?: number | null;
  uncertainty_wind_dir_std_deg?: number | null;
  source?: string;
}

export interface AnalystStructuredContent {
  situation_summary?: string;
  verified_findings?: string[];
  estimates_and_readiness?: string[];
  uncertainties?: string[];
  operational_implications?: string[];
  unknowns?: string[];
  limitations?: string[];
  evidence_refs?: string[];
  dropped_unverified_refs_count?: number;
  raw_text?: string;
  disclaimer: string;
}

export interface AnalystApiResponse {
  status: string;
  response_format?: 'STRUCTURED_JSON' | 'UNSTRUCTURED_ANALYST_RESPONSE';
  content?: AnalystStructuredContent;
  model_id?: string;
  response_id?: string | null;
  prompt_version?: string;
  latency_ms?: number;
  usage?: {
    input_tokens: number | null;
    output_tokens: number | null;
    total_tokens: number | null;
  };
  provenance?: {
    scenario_id: string;
    checkpoint_step: number;
    current_state_readiness: string;
    forecast_readiness: string;
    replay_provenance_id: string;
    context_sha256: string;
  };
  generated_utc?: string;
  cached?: boolean;
  explanatory_only?: boolean;
  ai_generated_label?: string;
  error_code?: string;
  message?: string;
}
