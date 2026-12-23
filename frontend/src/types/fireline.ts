export type ProvenanceKind =
  | 'SYNTHETIC'
  | 'MEASURED'
  | 'OBSERVED'
  | 'DERIVED'
  | 'ESTIMATED'
  | 'UNKNOWN'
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

export interface UnitSpec {
  unit_id: string;
  row: number;
  col: number;
  travel_speed_m_s: number;
  suppression_capacity_units: number;
  suppression_rate_units_per_min: number;
  cooldown_minutes: number;
  initial_status: UnitStatus;
  partition: 'WEST' | 'EAST';
  starts_on_non_burnable: boolean;
  landcover_code: number;
  operating_profile_provenance: string;
}

export interface UnitSnapshot {
  unit_id: string;
  row: number;
  col: number;
  status: UnitStatus;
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
  runs: SimulationRun[];
  optimization: OptimizationResult | null;
}

export interface LayerProvenanceRow {
  name: string;
  kind: ProvenanceKind;
  source_name: string;
  units: string;
  native_resolution: string;
  nodata_pct: number | null;
  coverage_pct: number | null;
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
  weather: WeatherStep[];
  units: UnitSpec[];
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

export type SimulationSessionStatus = 'READY' | 'RUNNING' | 'PAUSED' | 'COMPLETED' | 'FAILED';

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

export interface SimulationSessionPayload {
  source: 'LIVE_PYTHON_BACKEND';
  session_id: string;
  engine_simulation_id: string;
  scenario_id: string;
  dataset_id: string;
  dataset_identity: DatasetIdentity;
  seed: number;
  policy_mode: string;
  status: SimulationSessionStatus;
  current_step: number;
  steps_completed: number;
  total_steps: number;
  completed: boolean;
  completion_reason: string;
  error_message: string | null;
  created_utc: string;
  updated_utc: string;
  current_frame: SimulationFrameRaw | null;
  live_run: SimulationRun;
  optimization: OptimizationResult | null;
  scenario_bundle?: ScenarioData;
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
