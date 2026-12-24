import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { getFirelineAdapter } from '../adapters';
import { BackendUnavailableError, firelineApiClient } from '../api/client';
import type {
  AppViewId,
  BackendHealthPayload,
  BaseLayerId,
  DataModeId,
  FixtureManifest,
  HcmapcSessionSummary,
  HcmapcStatePayload,
  IncidentTerminalStatus,
  MapViewMode,
  Mission01Evidence,
  PolicyMode,
  ScenarioData,
  SessionLogisticsPayload,
  SessionWeatherRecordPoint,
  SimulationFrameRaw,
  SimulationRun,
  SimulationSessionPayload,
  SimulationSessionStatus,
  SyntheticReservesStatus,
  TerrainDecoded,
  UnifiedExtinctionDecisionPayload,
  VerifiedExtinctionStatus,
  WeatherCoverageSummary,
} from '../types/fireline';
import {
  checkDatasetCompatibility,
  type DatasetCompatibilityResult,
} from '../utils/datasetIdentity';
import { decodeRleU8 } from '../utils/format';

export interface SessionHorizonMeta {
  operationalHorizonSteps: number | null;
  maxOperationalHorizonSteps: number | null;
  weatherContinuationPolicy: string | null;
  weatherMissingReport: Record<string, unknown> | null;
  weatherCoverage: WeatherCoverageSummary | null;
  pauseReason: string | null;
  terminalStatus: IncidentTerminalStatus | null;
  terminalReasonDetail: string | null;
  completionReason: string | null;
}

export interface WeatherUpdatePayload {
  timeline?: Record<string, unknown>;
  records?: Array<Record<string, unknown>>;
  continuation_policy?: string;
  require_humidity?: boolean;
  require_temperature?: boolean;
}

export interface CommandContextValue {
  loading: boolean;
  loadingStage: 'boot' | 'scenario' | 'simulation';
  error: string | null;
  clearError: () => void;
  backendHealth: BackendHealthPayload | null;
  backendConnected: boolean;
  backendDisconnectedError: string | null;
  retryingConnection: boolean;
  retryBackendConnection: () => void;
  sessionId: string | null;
  engineSimulationId: string | null;
  sessionStatus: SimulationSessionStatus | null;
  sessionProgress: { stepsCompleted: number; totalSteps: number };
  sessionMeta: SessionHorizonMeta;
  sessionBusy: boolean;
  manifest: FixtureManifest | null;
  terrain: TerrainDecoded | null;
  evidence: Mission01Evidence | null;
  scenario: ScenarioData | null;
  scenarioLoading: boolean;
  activeView: AppViewId;
  setActiveView: (v: AppViewId) => void;
  provenanceFocusNonce: number;
  openScientificScope: () => void;
  dataMode: DataModeId;
  selectDataMode: (mode: DataModeId) => void;
  compatibility: DatasetCompatibilityResult;
  simulationOverlaysEnabled: boolean;
  selectedScenarioId: string;
  selectScenario: (
    id: string,
    opts?: { policyMode?: PolicyMode; useSyntheticReserves?: boolean },
  ) => void;
  policyMode: PolicyMode;
  selectPolicyMode: (mode: PolicyMode) => Promise<void>;
  useSyntheticReserves: boolean;
  setUseSyntheticReserves: (enabled: boolean) => Promise<void>;
  verifiedExtinctionStatus: VerifiedExtinctionStatus | null;
  syntheticReservesStatus: SyntheticReservesStatus | string | null;
  hcmapcSummary: HcmapcSessionSummary | null;
  hcmapcState: HcmapcStatePayload | null;
  hcmapcLoading: boolean;
  refreshHcmapcState: () => Promise<void>;
  showPredictedFronts: boolean;
  setShowPredictedFronts: (v: boolean) => void;
  predictionHorizonMin: 30 | 60 | 90;
  setPredictionHorizonMin: (h: 30 | 60 | 90) => void;
  selectedRunId: string;
  selectRun: (id: string) => void;
  activeRun: SimulationRun | null;
  currentStep: number;
  setStep: (step: number) => void;
  maxStep: number;
  isPlaying: boolean;
  togglePlay: () => void;
  resetPlayback: () => void;
  advanceLiveStep: (steps?: number) => Promise<void>;
  executeFullSimulation: () => Promise<void>;
  extendHorizon: (additionalSteps?: number) => Promise<void>;
  weatherModalOpen: boolean;
  setWeatherModalOpen: (open: boolean) => void;
  sessionWeatherSteps: SessionWeatherRecordPoint[];
  updateSessionWeather: (
    payload: WeatherUpdatePayload,
    submittedSteps?: SessionWeatherRecordPoint[],
  ) => Promise<SimulationSessionPayload>;
  extinctionDecision: UnifiedExtinctionDecisionPayload | null;
  logisticsSnapshot: SessionLogisticsPayload | null;
  diagnosticsLoading: boolean;
  fetchDiagnostics: () => Promise<void>;
  playbackSpeed: number;
  setPlaybackSpeed: (spd: number) => void;
  currentFrame: SimulationFrameRaw | null;
  currentCellState: Uint8Array | null;
  baseLayer: BaseLayerId;
  setBaseLayer: (l: BaseLayerId) => void;
  showFire: boolean;
  setShowFire: (v: boolean) => void;
  showGrid: boolean;
  setShowGrid: (v: boolean) => void;
  showWaterOutline: boolean;
  setShowWaterOutline: (v: boolean) => void;
  showUnits: boolean;
  setShowUnits: (v: boolean) => void;
  showRoutes: boolean;
  setShowRoutes: (v: boolean) => void;
  showIgnitions: boolean;
  setShowIgnitions: (v: boolean) => void;
  showWindVectors: boolean;
  setShowWindVectors: (v: boolean) => void;
  showRealContext: boolean;
  smoothFireContours: boolean;
  setSmoothFireContours: (v: boolean) => void;
  mapViewMode: MapViewMode;
  setMapViewMode: (m: MapViewMode) => void;
  selectedCell: [number, number] | null;
  setSelectedCell: (cell: [number, number] | null) => void;
  selectedCandidateId: string | null;
  setSelectedCandidateId: (id: string | null) => void;
  previewCandidateRoutes: boolean;
  setPreviewCandidateRoutes: (v: boolean) => void;
}

const DEFAULT_SCENARIO_ID = 'RESOURCE_CONTAINMENT';
const CommandContext = createContext<CommandContextValue | null>(null);

export function CommandProvider({ children }: { children: ReactNode }) {
  const adapter = useMemo(() => getFirelineAdapter(), []);

  const [loading, setLoading] = useState(true);
  const [loadingStage, setLoadingStage] = useState<'boot' | 'scenario' | 'simulation'>('boot');
  const [scenarioLoading, setScenarioLoading] = useState(false);
  const [sessionBusy, setSessionBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [backendHealth, setBackendHealth] = useState<BackendHealthPayload | null>(null);
  const [backendConnected, setBackendConnected] = useState(false);
  const [backendDisconnectedError, setBackendDisconnectedError] = useState<string | null>(null);
  const [retryingConnection, setRetryingConnection] = useState(false);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [engineSimulationId, setEngineSimulationId] = useState<string | null>(null);
  const [sessionStatus, setSessionStatus] = useState<SimulationSessionStatus | null>(null);
  const [sessionProgress, setSessionProgress] = useState<{ stepsCompleted: number; totalSteps: number }>({
    stepsCompleted: 0,
    totalSteps: 72,
  });
  const [sessionMeta, setSessionMeta] = useState<SessionHorizonMeta>({
    operationalHorizonSteps: null,
    maxOperationalHorizonSteps: null,
    weatherContinuationPolicy: null,
    weatherMissingReport: null,
    weatherCoverage: null,
    pauseReason: null,
    terminalStatus: null,
    terminalReasonDetail: null,
    completionReason: null,
  });

  const [manifest, setManifest] = useState<FixtureManifest | null>(null);
  const [terrain, setTerrain] = useState<TerrainDecoded | null>(null);
  const [evidence, setEvidence] = useState<Mission01Evidence | null>(null);
  const [scenario, setScenario] = useState<ScenarioData | null>(null);

  const [activeView, setActiveView] = useState<AppViewId>('twin');
  const [provenanceFocusNonce, setProvenanceFocusNonce] = useState(0);
  const openScientificScope = useCallback(() => {
    setActiveView('provenance');
    setProvenanceFocusNonce((n) => n + 1);
  }, []);
  const [dataMode, setDataMode] = useState<DataModeId>('MODE_A_SYNTHETIC');
  const [selectedScenarioId, setSelectedScenarioId] = useState(DEFAULT_SCENARIO_ID);
  const [policyMode, setPolicyMode] = useState<PolicyMode>('rolling_horizon');
  const [useSyntheticReserves, setUseSyntheticReservesState] = useState<boolean>(true);
  const [verifiedExtinctionStatus, setVerifiedExtinctionStatus] =
    useState<VerifiedExtinctionStatus | null>(null);
  const [syntheticReservesStatus, setSyntheticReservesStatus] = useState<
    SyntheticReservesStatus | string | null
  >(null);
  const [hcmapcSummary, setHcmapcSummary] = useState<HcmapcSessionSummary | null>(null);
  const [hcmapcState, setHcmapcState] = useState<HcmapcStatePayload | null>(null);
  const [hcmapcLoading, setHcmapcLoading] = useState(false);
  const [showPredictedFronts, setShowPredictedFrontsState] = useState(false);
  const [predictionHorizonMin, setPredictionHorizonMin] = useState<30 | 60 | 90>(30);
  const [selectedRunId, setSelectedRunId] = useState('rolling_horizon');

  const [currentStep, setCurrentStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);

  const [baseLayer, setBaseLayer] = useState<BaseLayerId>('terrain');
  const [showFire, setShowFire] = useState(true);
  const [showGrid, setShowGrid] = useState(false);
  const [showWaterOutline, setShowWaterOutline] = useState(true);
  const [showUnits, setShowUnits] = useState(true);
  const [showRoutes, setShowRoutes] = useState(true);
  const [showIgnitions, setShowIgnitions] = useState(true);
  const [showWindVectors, setShowWindVectors] = useState(true);
  const [smoothFireContours, setSmoothFireContours] = useState(true);
  const [mapViewMode, setMapViewMode] = useState<MapViewMode>('2D');

  const [selectedCell, setSelectedCell] = useState<[number, number] | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);
  const [previewCandidateRoutes, setPreviewCandidateRoutes] = useState(false);
  const [weatherModalOpen, setWeatherModalOpen] = useState(false);
  const [sessionWeatherSteps, setSessionWeatherSteps] = useState<SessionWeatherRecordPoint[]>([]);
  const [extinctionDecision, setExtinctionDecision] =
    useState<UnifiedExtinctionDecisionPayload | null>(null);
  const [logisticsSnapshot, setLogisticsSnapshot] = useState<SessionLogisticsPayload | null>(null);
  const [diagnosticsLoading, setDiagnosticsLoading] = useState(false);
  const [tabVisible, setTabVisible] = useState<boolean>(() =>
    typeof document === 'undefined' ? true : !document.hidden,
  );

  useEffect(() => {
    const onVis = () => setTabVisible(!document.hidden);
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, []);

  const requestSeqRef = useRef(0);
  const bootstrapInFlightRef = useRef(false);
  const bootstrapStartedRef = useRef(false);
  const stepRef = useRef(currentStep);
  stepRef.current = currentStep;
  const sessionIdRef = useRef(sessionId);
  sessionIdRef.current = sessionId;
  const policyModeRef = useRef(policyMode);
  policyModeRef.current = policyMode;
  const useSyntheticReservesRef = useRef(useSyntheticReserves);
  useSyntheticReservesRef.current = useSyntheticReserves;
  const showPredictedFrontsRef = useRef(showPredictedFronts);
  showPredictedFrontsRef.current = showPredictedFronts;

  const showRealContext = dataMode === 'MODE_B_REAL_CONTEXT' || dataMode === 'MODE_C_REAL_DEMO_SIM';

  const clearError = useCallback(() => {
    setError(null);
  }, []);

  const applySessionEnvelope = useCallback((payload: SimulationSessionPayload) => {
    setSessionId(payload.session_id);
    setEngineSimulationId(payload.engine_simulation_id);
    setSessionStatus(payload.status);
    setSessionProgress({
      stepsCompleted: payload.steps_completed,
      totalSteps: payload.total_steps,
    });
    setSessionMeta({
      operationalHorizonSteps: payload.operational_horizon_steps ?? payload.total_steps ?? null,
      maxOperationalHorizonSteps: payload.max_operational_horizon_steps ?? null,
      weatherContinuationPolicy: payload.weather_continuation_policy ?? null,
      weatherMissingReport: payload.weather_missing_report ?? null,
      weatherCoverage: payload.weather_coverage ?? null,
      pauseReason: payload.pause_reason ?? null,
      terminalStatus: payload.terminal_status ?? null,
      terminalReasonDetail: payload.terminal_reason_detail ?? null,
      completionReason: payload.completion_reason ?? null,
    });
    setVerifiedExtinctionStatus(payload.verified_extinction_status ?? null);
    setSyntheticReservesStatus(payload.synthetic_reserves_status ?? null);
    setHcmapcSummary(payload.hcmapc_summary ?? null);
    if (payload.extinction_decision) {
      setExtinctionDecision(payload.extinction_decision);
    }
  }, []);

  const syncHcmapcForSession = useCallback(
    async (sid: string, sessionPolicy: string, reqId: number) => {
      if (sessionPolicy !== 'hcmapc' && !showPredictedFrontsRef.current) {
        return;
      }
      setHcmapcLoading(true);
      try {
        const hc = await firelineApiClient.getSimulationHcmapc(sid);
        if (sid !== sessionIdRef.current || reqId !== requestSeqRef.current) return;
        setHcmapcState(hc);
        setVerifiedExtinctionStatus(hc.verified_extinction_status);
        setSyntheticReservesStatus(hc.synthetic_reserves_status);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        // Keep session operational; surface non-abort errors only if HC-MAPC is primary
        if (sessionPolicy === 'hcmapc' && sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          const msg = err instanceof Error ? err.message : String(err);
          setError(msg);
        }
      } finally {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          setHcmapcLoading(false);
        }
      }
    },
    [],
  );

  const refreshHcmapcState = useCallback(async () => {
    const sid = sessionIdRef.current;
    const reqId = requestSeqRef.current;
    if (!sid) return;
    await syncHcmapcForSession(sid, 'hcmapc', reqId);
  }, [syncHcmapcForSession]);

  const setShowPredictedFronts = useCallback(
    (v: boolean) => {
      setShowPredictedFrontsState(v);
      showPredictedFrontsRef.current = v;
      if (v && sessionIdRef.current) {
        const sid = sessionIdRef.current;
        const reqId = requestSeqRef.current;
        void syncHcmapcForSession(sid, 'hcmapc', reqId);
      }
    },
    [syncHcmapcForSession],
  );

  const handleApiError = useCallback((err: unknown): boolean => {
    if (err instanceof DOMException && err.name === 'AbortError') return true;
    const msg = err instanceof Error ? err.message : String(err);
    setIsPlaying(false);
    if (err instanceof BackendUnavailableError) {
      setBackendConnected(false);
      setBackendDisconnectedError(msg);
      return false;
    }
    setError(msg);
    return false;
  }, []);

  const bootstrapBackend = useCallback(async (forceRetry = false) => {
    // Prevent duplicate initial session creation from React StrictMode double-mount or overlapping retries.
    if (bootstrapInFlightRef.current) return;
    if (!forceRetry && bootstrapStartedRef.current) return;
    bootstrapStartedRef.current = true;
    bootstrapInFlightRef.current = true;
    const reqId = ++requestSeqRef.current;
    try {
      setLoading(true);
      setLoadingStage('boot');
      setError(null);
      setBackendDisconnectedError(null);

      // 1. Live backend health handshake
      const health = await firelineApiClient.getHealth();
      if (reqId !== requestSeqRef.current) return;
      setBackendHealth(health);
      setBackendConnected(true);

      // 2. Load authoritative curated catalogue, terrain & evidence
      setLoadingStage('scenario');
      const [m, t, ev] = await Promise.all([
        adapter.loadManifest(),
        adapter.loadTerrain('synthetic_dev_v0_1'),
        adapter.loadMission01Evidence(),
      ]);
      if (reqId !== requestSeqRef.current) return;
      setManifest(m);
      setTerrain(t);
      setEvidence(ev);

      // 3. Create authoritative Step-0 simulation session WITHOUT running the full 72-step horizon
      // or comparison bundle synchronously on boot. Users step/play live or click Run Full on demand.
      const defaultId =
        m.scenarios.find((s) => s.scenario_id === DEFAULT_SCENARIO_ID)?.scenario_id ??
        m.scenarios[0]?.scenario_id;
      if (defaultId) {
        const meta = m.scenarios.find((s) => s.scenario_id === defaultId);
        setSelectedScenarioId(defaultId);
        setLoadingStage('simulation');
        const created = await firelineApiClient.createSimulation(defaultId, {
          policyMode: 'rolling_horizon',
          cancelKey: 'session-init',
        });
        if (reqId !== requestSeqRef.current) return;
        applySessionEnvelope(created);
        setScenario({
          scenario_id: created.scenario_id,
          dataset_id: created.dataset_id,
          dataset_identity: created.dataset_identity,
          display_name: meta?.display_name ?? created.scenario_id,
          short_name: meta?.short_name ?? created.scenario_id,
          description: meta?.description ?? '',
          demonstration_objective: meta?.demonstration_objective,
          provenance_banner: meta?.provenance_banner,
          environmental_config: meta?.environmental_config,
          terrain_fuel_provenance: meta?.terrain_fuel_provenance,
          weather_wind_config: meta?.weather_wind_config,
          resource_config: meta?.resource_config,
          seed: created.seed,
          is_demo_variant: Boolean(meta?.is_demo_variant),
          raw_anomaly: null,
          fuel_moisture_multiplier: 1.0,
          ignitions: [],
          wind_shift_step: meta?.wind_shift_step ?? null,
          source: 'LIVE_PYTHON_BACKEND',
          runs: [created.live_run],
          optimization: created.optimization,
        });
        setSelectedRunId(created.live_run.run_id);
        setSelectedCandidateId(null);
        setCurrentStep(created.current_step);
      }
      setBackendDisconnectedError(null);
      setError(null);
    } catch (err) {
      if (reqId !== requestSeqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      bootstrapStartedRef.current = false;
      const msg = err instanceof Error ? err.message : String(err);
      setBackendConnected(false);
      setBackendDisconnectedError(msg);
      setError(msg);
    } finally {
      bootstrapInFlightRef.current = false;
      if (reqId === requestSeqRef.current) {
        setLoading(false);
        setRetryingConnection(false);
      }
    }
  }, [adapter]);

  useEffect(() => {
    void bootstrapBackend(false);
  }, [bootstrapBackend]);

  const retryBackendConnection = useCallback(() => {
    if (bootstrapInFlightRef.current) return;
    setRetryingConnection(true);
    void bootstrapBackend(true);
  }, [bootstrapBackend]);

  const loadCuratedScenarioSession = useCallback(
    async (
      id: string,
      opts?: {
        initialStep?: number;
        modeOverride?: DataModeId;
        createFreshOnly?: boolean;
        policyModeOverride?: PolicyMode;
        useSyntheticReservesOverride?: boolean;
      },
    ) => {
      const reqId = ++requestSeqRef.current;
      setIsPlaying(false);
      setScenarioLoading(true);
      setPreviewCandidateRoutes(false);
      setSelectedCell(null);
      try {
        const meta = manifest?.scenarios.find((s) => s.scenario_id === id);
        const targetDsId = meta?.dataset_id ?? 'synthetic_dev_v0_1';
        const isRealDs = targetDsId === 'real_ooty_public_v1';
        const rawPolicy = opts?.policyModeOverride ?? policyModeRef.current;
        const effPolicy: PolicyMode =
          rawPolicy === 'cooperative_predictive' ? 'hcmapc' : rawPolicy;
        const effSynthReserves = isRealDs
          ? false
          : (opts?.useSyntheticReservesOverride ?? useSyntheticReservesRef.current);

        const t = await adapter.loadTerrain(targetDsId);
        const created = await firelineApiClient.createSimulation(id, {
          policyMode: effPolicy,
          useSyntheticReserves: effSynthReserves,
          cancelKey: 'scenario-switch',
        });
        // Transition immediately with the authoritative Step-0 checkpoint rather than
        // blocking the UI on full 72-step rolling-horizon + comparison execution.
        const sessionResp =
          opts?.createFreshOnly === false
            ? await firelineApiClient.executeSimulation(created.session_id, 'scenario-switch')
            : created;
        if (reqId !== requestSeqRef.current) return;

        setBackendConnected(true);
        setBackendDisconnectedError(null);
        setTerrain(t);
        const nextMode: DataModeId =
          opts?.modeOverride ??
          (isRealDs ? 'MODE_C_REAL_DEMO_SIM' : 'MODE_A_SYNTHETIC');
        setDataMode(nextMode);
        if (nextMode !== 'MODE_A_SYNTHETIC') {
          setBaseLayer((prev) => (prev === 'vulnerability' ? 'terrain' : prev));
        }

        setPolicyMode(effPolicy);
        policyModeRef.current = effPolicy;
        setUseSyntheticReservesState(effSynthReserves);
        useSyntheticReservesRef.current = effSynthReserves;

        setSelectedScenarioId(id);
        setSessionWeatherSteps([]);
        setExtinctionDecision(null);
        setLogisticsSnapshot(null);
        setHcmapcState(null);
        sessionIdRef.current = sessionResp.session_id;
        applySessionEnvelope(sessionResp);

        if (sessionResp.scenario_bundle) {
          const sc = sessionResp.scenario_bundle;
          const mergedRuns = sc.runs.some((r) => r.run_id === sessionResp.live_run.run_id)
            ? sc.runs.map((r) => (r.run_id === sessionResp.live_run.run_id ? sessionResp.live_run : r))
            : [sessionResp.live_run, ...sc.runs];
          setScenario({ ...sc, runs: mergedRuns });
          const prefRun =
            mergedRuns.find((r) => r.run_id === sessionResp.live_run.run_id) ??
            mergedRuns.find((r) => r.run_id === 'rolling_horizon') ??
            mergedRuns.find((r) => r.run_id === 'rolling_horizon_fixed') ??
            mergedRuns.find((r) => r.run_id === 'dispatch_from_checkpoint') ??
            mergedRuns[0];
          setSelectedRunId(prefRun?.run_id ?? sessionResp.live_run.run_id);
          setSelectedCandidateId(sc.optimization?.official_winner_candidate_id ?? null);
          const maxF = prefRun ? Math.max(0, prefRun.frames.length - 1) : 0;
          setCurrentStep(Math.min(opts?.initialStep ?? 0, maxF));
        } else {
          // Live fresh step-0 session before full execute
          setScenario({
            scenario_id: sessionResp.scenario_id,
            dataset_id: sessionResp.dataset_id,
            dataset_identity: sessionResp.dataset_identity,
            display_name: meta?.display_name ?? sessionResp.scenario_id,
            short_name: meta?.short_name ?? sessionResp.scenario_id,
            description: meta?.description ?? '',
            demonstration_objective: meta?.demonstration_objective,
            provenance_banner: meta?.provenance_banner,
            environmental_config: meta?.environmental_config,
            terrain_fuel_provenance: meta?.terrain_fuel_provenance,
            weather_wind_config: meta?.weather_wind_config,
            resource_config: meta?.resource_config,
            seed: sessionResp.seed,
            is_demo_variant: Boolean(meta?.is_demo_variant),
            raw_anomaly: null,
            fuel_moisture_multiplier: 1.0,
            ignitions: [],
            wind_shift_step: meta?.wind_shift_step ?? null,
            source: 'LIVE_PYTHON_BACKEND',
            runs: [sessionResp.live_run],
            optimization: sessionResp.optimization,
          });
          setSelectedRunId(sessionResp.live_run.run_id);
          setSelectedCandidateId(null);
          setCurrentStep(sessionResp.current_step);
        }
        setError(null);
        if (effPolicy === 'hcmapc' || showPredictedFrontsRef.current) {
          void syncHcmapcForSession(sessionResp.session_id, effPolicy, reqId);
        }
      } catch (err) {
        if (reqId === requestSeqRef.current) {
          handleApiError(err);
        }
      } finally {
        if (reqId === requestSeqRef.current) {
          setScenarioLoading(false);
        }
      }
    },
    [adapter, manifest, applySessionEnvelope, handleApiError, syncHcmapcForSession],
  );

  const selectDataMode = useCallback(
    async (mode: DataModeId) => {
      if (mode === 'MODE_A_SYNTHETIC') {
        await loadCuratedScenarioSession('RESOURCE_CONTAINMENT', {
          initialStep: 0,
          modeOverride: 'MODE_A_SYNTHETIC',
        });
      } else if (mode === 'MODE_B_REAL_CONTEXT') {
        const reqId = ++requestSeqRef.current;
        setIsPlaying(false);
        setPreviewCandidateRoutes(false);
        setSelectedCell(null);
        setScenarioLoading(true);
        try {
          const t = await adapter.loadTerrain('real_ooty_public_v1');
          if (reqId !== requestSeqRef.current) return;
          setBackendConnected(true);
          setBackendDisconnectedError(null);
          setDataMode(mode);
          setTerrain(t);
          setScenario(null);
          setSelectedScenarioId('');
          setSelectedRunId('');
          setSessionId(null);
          setEngineSimulationId(null);
          setSessionStatus(null);
          setVerifiedExtinctionStatus(null);
          setSyntheticReservesStatus(null);
          setHcmapcSummary(null);
          setHcmapcState(null);
          setSelectedCandidateId(null);
          setCurrentStep(0);
          setBaseLayer('terrain');
          setError(null);
        } catch (err) {
          if (reqId === requestSeqRef.current) handleApiError(err);
        } finally {
          if (reqId === requestSeqRef.current) setScenarioLoading(false);
        }
      } else {
        await loadCuratedScenarioSession('TERRAIN_BOUNDARIES', {
          initialStep: 0,
          modeOverride: 'MODE_C_REAL_DEMO_SIM',
          useSyntheticReservesOverride: false,
        });
      }
    },
    [adapter, loadCuratedScenarioSession, handleApiError],
  );

  const selectScenario = useCallback(
    async (
      id: string,
      opts?: { policyMode?: PolicyMode; useSyntheticReserves?: boolean },
    ) => {
      if (!id) return;
      await loadCuratedScenarioSession(id, {
        initialStep: 0,
        policyModeOverride: opts?.policyMode,
        useSyntheticReservesOverride: opts?.useSyntheticReserves,
      });
    },
    [loadCuratedScenarioSession],
  );

  const selectPolicyMode = useCallback(
    async (mode: PolicyMode) => {
      const canonical: PolicyMode = mode === 'cooperative_predictive' ? 'hcmapc' : mode;
      setPolicyMode(canonical);
      policyModeRef.current = canonical;
      const targetScenario =
        selectedScenarioId ||
        (dataMode === 'MODE_C_REAL_DEMO_SIM' ? 'TERRAIN_BOUNDARIES' : 'RESOURCE_CONTAINMENT');
      await loadCuratedScenarioSession(targetScenario, {
        initialStep: 0,
        policyModeOverride: canonical,
      });
    },
    [selectedScenarioId, dataMode, loadCuratedScenarioSession],
  );

  const setUseSyntheticReserves = useCallback(
    async (enabled: boolean) => {
      setUseSyntheticReservesState(enabled);
      useSyntheticReservesRef.current = enabled;
      if (!selectedScenarioId || dataMode === 'MODE_B_REAL_CONTEXT') return;
      await loadCuratedScenarioSession(selectedScenarioId, {
        initialStep: 0,
        policyModeOverride: policyModeRef.current,
        useSyntheticReservesOverride: enabled,
      });
    },
    [selectedScenarioId, dataMode, loadCuratedScenarioSession],
  );

  const selectRun = useCallback(
    (id: string) => {
      setIsPlaying(false);
      setSelectedRunId(id);
      setPreviewCandidateRoutes(false);
      setCurrentStep((prev) => {
        if (!scenario) return 0;
        const run = scenario.runs.find((r) => r.run_id === id);
        if (!run) return 0;
        return Math.min(prev, Math.max(0, run.frames.length - 1));
      });
    },
    [scenario],
  );

  const activeRun = useMemo(() => {
    if (!scenario || dataMode === 'MODE_B_REAL_CONTEXT') return null;
    return scenario.runs.find((r) => r.run_id === selectedRunId) ?? scenario.runs[0] ?? null;
  }, [scenario, selectedRunId, dataMode]);

  const compatibility = useMemo<DatasetCompatibilityResult>(() => {
    if (dataMode === 'MODE_B_REAL_CONTEXT') {
      return {
        compatible: false,
        reasons: ['Mode B is context-only preview (no simulation run attached).'],
      };
    }
    return checkDatasetCompatibility(terrain?.dataset_identity, activeRun?.dataset_identity);
  }, [dataMode, terrain, activeRun]);

  const simulationOverlaysEnabled =
    dataMode !== 'MODE_B_REAL_CONTEXT' && activeRun !== null && compatibility.compatible;

  const maxStep = simulationOverlaysEnabled && activeRun ? Math.max(0, activeRun.frames.length - 1) : 0;

  const advanceLiveStep = useCallback(
    async (steps = 1) => {
      const sid = sessionIdRef.current;
      const reqId = requestSeqRef.current;
      if (!sid) return;
      setSessionBusy(true);
      try {
        const updated = await firelineApiClient.advanceSimulation(sid, steps, 'session-advance');
        if (sid !== sessionIdRef.current || reqId !== requestSeqRef.current) return;
        setBackendConnected(true);
        setBackendDisconnectedError(null);
        applySessionEnvelope(updated);
        setScenario((prev) => {
          if (!prev) return prev;
          return {
            ...prev,
            runs: [updated.live_run],
            optimization: updated.optimization ?? prev.optimization,
          };
        });
        setSelectedRunId(updated.live_run.run_id);
        setCurrentStep(updated.current_step);
        setError(null);
        if (updated.policy_mode === 'hcmapc' || showPredictedFrontsRef.current) {
          void syncHcmapcForSession(sid, updated.policy_mode, reqId);
        }
      } catch (err) {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          handleApiError(err);
        }
      } finally {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          setSessionBusy(false);
        }
      }
    },
    [applySessionEnvelope, handleApiError, syncHcmapcForSession],
  );

  const executeFullSimulation = useCallback(async () => {
    const sid = sessionIdRef.current;
    const reqId = requestSeqRef.current;
    if (!sid) return;
    setIsPlaying(false);
    setSessionBusy(true);
    try {
      const executed = await firelineApiClient.executeSimulation(sid, 'session-execute');
      if (sid !== sessionIdRef.current || reqId !== requestSeqRef.current) return;
      setBackendConnected(true);
      setBackendDisconnectedError(null);
      applySessionEnvelope(executed);
      if (executed.scenario_bundle) {
        const sc = executed.scenario_bundle;
        const mergedRuns = sc.runs.some((r) => r.run_id === executed.live_run.run_id)
          ? sc.runs.map((r) => (r.run_id === executed.live_run.run_id ? executed.live_run : r))
          : [executed.live_run, ...sc.runs];
        setScenario({ ...sc, runs: mergedRuns });
        const prefRun =
          mergedRuns.find((r) => r.run_id === executed.live_run.run_id) ??
          mergedRuns.find((r) => r.run_id === 'rolling_horizon') ??
          mergedRuns.find((r) => r.run_id === 'rolling_horizon_fixed') ??
          mergedRuns.find((r) => r.run_id === 'dispatch_from_checkpoint') ??
          mergedRuns[0];
        setSelectedRunId(prefRun?.run_id ?? executed.live_run.run_id);
        setSelectedCandidateId(sc.optimization?.official_winner_candidate_id ?? null);
        const mx = prefRun ? Math.max(0, prefRun.frames.length - 1) : 0;
        setCurrentStep(mx);
      } else if (executed.live_run) {
        setScenario((prev) =>
          prev
            ? {
                ...prev,
                runs: [executed.live_run],
                optimization: executed.optimization ?? prev.optimization,
              }
            : prev,
        );
        setSelectedRunId(executed.live_run.run_id);
        setCurrentStep(executed.current_step);
      }
      setError(null);
      if (executed.policy_mode === 'hcmapc' || showPredictedFrontsRef.current) {
        void syncHcmapcForSession(sid, executed.policy_mode, reqId);
      }
    } catch (err) {
      if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
        handleApiError(err);
      }
    } finally {
      if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
        setSessionBusy(false);
      }
    }
  }, [applySessionEnvelope, handleApiError, syncHcmapcForSession]);

  const extendHorizon = useCallback(
    async (additionalSteps = 24) => {
      const sid = sessionIdRef.current;
      const reqId = requestSeqRef.current;
      if (!sid) return;
      setIsPlaying(false);
      setSessionBusy(true);
      try {
        const ext = await firelineApiClient.extendSimulationHorizon(sid, { additionalSteps });
        if (sid !== sessionIdRef.current || reqId !== requestSeqRef.current) return;
        setBackendConnected(true);
        setBackendDisconnectedError(null);
        applySessionEnvelope(ext);
        setScenario((prev) =>
          prev
            ? {
                ...prev,
                runs: prev.runs.some((r) => r.run_id === ext.live_run.run_id)
                  ? prev.runs.map((r) => (r.run_id === ext.live_run.run_id ? ext.live_run : r))
                  : [ext.live_run, ...prev.runs],
                optimization: ext.optimization ?? prev.optimization,
              }
            : prev,
        );
        setError(null);
        if (ext.policy_mode === 'hcmapc' || showPredictedFrontsRef.current) {
          void syncHcmapcForSession(sid, ext.policy_mode, reqId);
        }
      } catch (err) {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          handleApiError(err);
        }
      } finally {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          setSessionBusy(false);
        }
      }
    },
    [applySessionEnvelope, handleApiError, syncHcmapcForSession],
  );

  const updateSessionWeather = useCallback(
    async (
      payload: WeatherUpdatePayload,
      submittedSteps?: SessionWeatherRecordPoint[],
    ): Promise<SimulationSessionPayload> => {
      const sid = sessionIdRef.current;
      const reqId = requestSeqRef.current;
      if (!sid) {
        throw new Error('No active simulation session.');
      }
      setIsPlaying(false);
      setSessionBusy(true);
      try {
        const updated = await firelineApiClient.updateSimulationWeather(sid, payload);
        if (sid !== sessionIdRef.current || reqId !== requestSeqRef.current) return updated;
        setBackendConnected(true);
        setBackendDisconnectedError(null);
        applySessionEnvelope(updated);
        if (updated.live_run) {
          setScenario((prev) =>
            prev
              ? {
                  ...prev,
                  runs: prev.runs.some((r) => r.run_id === updated.live_run.run_id)
                    ? prev.runs.map((r) =>
                        r.run_id === updated.live_run.run_id ? updated.live_run : r,
                      )
                    : [updated.live_run, ...prev.runs],
                  optimization: updated.optimization ?? prev.optimization,
                }
              : prev,
          );
        }
        if (submittedSteps && submittedSteps.length > 0) {
          setSessionWeatherSteps((prev) => {
            const byStep = new Map<number, SessionWeatherRecordPoint>();
            for (const p of prev) byStep.set(p.step, p);
            for (const p of submittedSteps) byStep.set(p.step, p);
            return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
          });
        }
        setError(null);
        if (updated.policy_mode === 'hcmapc' || showPredictedFrontsRef.current) {
          void syncHcmapcForSession(sid, updated.policy_mode, reqId);
        }
        return updated;
      } catch (err) {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          if (err instanceof BackendUnavailableError) {
            setBackendConnected(false);
            setBackendDisconnectedError(err.message);
          }
        }
        throw err;
      } finally {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          setSessionBusy(false);
        }
      }
    },
    [applySessionEnvelope, syncHcmapcForSession],
  );

  const fetchDiagnostics = useCallback(async () => {
    const sid = sessionIdRef.current;
    if (!sid) return;
    setDiagnosticsLoading(true);
    try {
      const [extDec, logSnap] = await Promise.all([
        firelineApiClient.getSimulationExtinction(sid),
        firelineApiClient.getSimulationLogistics(sid),
      ]);
      if (sid !== sessionIdRef.current) return;
      setExtinctionDecision(extDec);
      setLogisticsSnapshot(logSnap);
    } catch (err) {
      if (sid === sessionIdRef.current) {
        handleApiError(err);
      }
    } finally {
      if (sid === sessionIdRef.current) {
        setDiagnosticsLoading(false);
      }
    }
  }, [handleApiError]);

  const resetPlayback = useCallback(() => {
    setIsPlaying(false);
    firelineApiClient.cancel('session-advance');
    firelineApiClient.cancel('session-execute');
    const reqId = ++requestSeqRef.current;
    setSelectedCandidateId(null);
    setPreviewCandidateRoutes(false);
    setError(null);
    const sid = sessionIdRef.current;
    if (!sid) {
      setCurrentStep(0);
      return;
    }
    setSessionBusy(true);
    void firelineApiClient
      .resetSimulation(sid)
      .then((resetResp) => {
        if (sid !== sessionIdRef.current || reqId !== requestSeqRef.current) return;
        setBackendConnected(true);
        setBackendDisconnectedError(null);
        applySessionEnvelope(resetResp);
        setScenario((prev) => {
          if (!prev) return prev;
          return {
            ...prev,
            runs: [resetResp.live_run],
            optimization: null,
          };
        });
        setSelectedRunId(resetResp.live_run.run_id);
        setSessionWeatherSteps([]);
        setExtinctionDecision(null);
        setLogisticsSnapshot(null);
        setCurrentStep(0);
        if (resetResp.policy_mode === 'hcmapc' || showPredictedFrontsRef.current) {
          void syncHcmapcForSession(sid, resetResp.policy_mode, reqId);
        }
      })
      .catch((err) => {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          handleApiError(err);
        }
      })
      .finally(() => {
        if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
          setSessionBusy(false);
        }
      });
  }, [applySessionEnvelope, handleApiError, syncHcmapcForSession]);

  const setStep = useCallback(
    (s: number) => {
      setCurrentStep(Math.max(0, Math.min(maxStep, Math.round(s))));
    },
    [maxStep],
  );

  const togglePlay = useCallback(() => {
    if (!simulationOverlaysEnabled) return;
    if (isPlaying) {
      setIsPlaying(false);
      const sid = sessionIdRef.current;
      const reqId = requestSeqRef.current;
      if (sid && sessionStatus !== 'COMPLETED' && sessionStatus !== 'PAUSED_WEATHER_UNAVAILABLE') {
        void firelineApiClient.pauseSimulation(sid).catch((err) => {
          if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
            handleApiError(err);
          }
        });
      }
    } else {
      const sid = sessionIdRef.current;
      const reqId = requestSeqRef.current;
      if (sid && sessionStatus === 'PAUSED_WEATHER_UNAVAILABLE') {
        return;
      }
      if (sid && sessionStatus !== 'COMPLETED') {
        void firelineApiClient.resumeSimulation(sid).catch((err) => {
          if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
            handleApiError(err);
          }
        });
      }
      if (currentStep >= maxStep && maxStep > 0 && sessionStatus === 'COMPLETED') {
        setCurrentStep(0);
      }
      setIsPlaying(true);
    }
  }, [simulationOverlaysEnabled, isPlaying, currentStep, maxStep, sessionStatus, handleApiError]);

  useEffect(() => {
    if (!isPlaying || !simulationOverlaysEnabled || !tabVisible) return;
    if (sessionStatus === 'PAUSED_WEATHER_UNAVAILABLE') {
      setIsPlaying(false);
      return;
    }
    if (sessionStatus !== 'COMPLETED' && sessionIdRef.current) {
      if (sessionBusy) return;
      const ms = Math.max(180, Math.round(520 / playbackSpeed));
      const t = window.setTimeout(() => {
        void advanceLiveStep(1);
      }, ms);
      return () => window.clearTimeout(t);
    }
    if (maxStep <= 0) {
      setIsPlaying(false);
      return;
    }
    const ms = Math.max(90, Math.round(420 / playbackSpeed));
    const id = window.setInterval(() => {
      if (stepRef.current >= maxStep) {
        setIsPlaying(false);
        return;
      }
      setCurrentStep((s) => {
        if (s >= maxStep) {
          setIsPlaying(false);
          return s;
        }
        return s + 1;
      });
    }, ms);
    return () => window.clearInterval(id);
  }, [
    isPlaying,
    maxStep,
    playbackSpeed,
    simulationOverlaysEnabled,
    sessionStatus,
    sessionBusy,
    tabVisible,
    advanceLiveStep,
  ]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      // Ignore playback shortcuts when a modal dialog is open or on views without timeline playback
      if (document.querySelector('[role="dialog"]')) return;
      if (activeView === 'blackout' || activeView === 'provenance') return;
      const target = e.target instanceof HTMLElement ? e.target : null;
      const tag = target?.tagName;
      if (
        tag === 'INPUT' ||
        tag === 'SELECT' ||
        tag === 'TEXTAREA' ||
        tag === 'BUTTON' ||
        tag === 'A' ||
        target?.isContentEditable ||
        target?.getAttribute('role') === 'button' ||
        target?.hasAttribute('data-3d-canvas')
      ) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        setIsPlaying(false);
        if (stepRef.current >= maxStep && sessionStatus !== 'COMPLETED' && sessionIdRef.current) {
          if (!sessionBusy) {
            void advanceLiveStep(1);
          }
        } else {
          setStep(stepRef.current + 1);
        }
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        setIsPlaying(false);
        setStep(stepRef.current - 1);
      } else if (e.key === 'r' || e.key === 'R') {
        resetPlayback();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeView, togglePlay, setStep, resetPlayback, maxStep, sessionStatus, sessionBusy, advanceLiveStep]);

  const currentFrame = useMemo(() => {
    if (!simulationOverlaysEnabled || !activeRun || activeRun.frames.length === 0) return null;
    const idx = Math.max(0, Math.min(activeRun.frames.length - 1, currentStep));
    return activeRun.frames[idx];
  }, [simulationOverlaysEnabled, activeRun, currentStep]);

  const currentCellState = useMemo(() => {
    if (!currentFrame || !terrain) return null;
    return decodeRleU8(
      currentFrame.cell_state_rle,
      terrain.grid.rows * terrain.grid.cols,
    );
  }, [currentFrame, terrain]);

  const value: CommandContextValue = {
    loading,
    loadingStage,
    error,
    clearError,
    backendHealth,
    backendConnected,
    backendDisconnectedError,
    retryingConnection,
    retryBackendConnection,
    sessionId,
    engineSimulationId,
    sessionStatus,
    sessionProgress,
    sessionMeta,
    sessionBusy,
    manifest,
    terrain,
    evidence,
    scenario,
    scenarioLoading,
    activeView,
    setActiveView,
    provenanceFocusNonce,
    openScientificScope,
    dataMode,
    selectDataMode,
    compatibility,
    simulationOverlaysEnabled,
    selectedScenarioId,
    selectScenario,
    policyMode,
    selectPolicyMode,
    useSyntheticReserves,
    setUseSyntheticReserves,
    verifiedExtinctionStatus,
    syntheticReservesStatus,
    hcmapcSummary,
    hcmapcState,
    hcmapcLoading,
    refreshHcmapcState,
    showPredictedFronts,
    setShowPredictedFronts,
    predictionHorizonMin,
    setPredictionHorizonMin,
    selectedRunId,
    selectRun,
    activeRun,
    currentStep,
    setStep,
    maxStep,
    isPlaying,
    togglePlay,
    resetPlayback,
    advanceLiveStep,
    executeFullSimulation,
    extendHorizon,
    weatherModalOpen,
    setWeatherModalOpen,
    sessionWeatherSteps,
    updateSessionWeather,
    extinctionDecision,
    logisticsSnapshot,
    diagnosticsLoading,
    fetchDiagnostics,
    playbackSpeed,
    setPlaybackSpeed,
    currentFrame,
    currentCellState,
    baseLayer,
    setBaseLayer,
    showFire,
    setShowFire,
    showGrid,
    setShowGrid,
    showWaterOutline,
    setShowWaterOutline,
    showUnits,
    setShowUnits,
    showRoutes,
    setShowRoutes,
    showIgnitions,
    setShowIgnitions,
    showWindVectors,
    setShowWindVectors,
    showRealContext,
    smoothFireContours,
    setSmoothFireContours,
    mapViewMode,
    setMapViewMode,
    selectedCell,
    setSelectedCell,
    selectedCandidateId,
    setSelectedCandidateId,
    previewCandidateRoutes,
    setPreviewCandidateRoutes,
  };

  return <CommandContext.Provider value={value}>{children}</CommandContext.Provider>;
}

export function useCommand(): CommandContextValue {
  const ctx = useContext(CommandContext);
  if (!ctx) throw new Error('useCommand must be used inside CommandProvider');
  return ctx;
}
