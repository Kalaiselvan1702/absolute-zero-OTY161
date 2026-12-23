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
  MapViewMode,
  Mission01Evidence,
  ScenarioData,
  SimulationFrameRaw,
  SimulationRun,
  SimulationSessionStatus,
  TerrainDecoded,
} from '../types/fireline';
import {
  checkDatasetCompatibility,
  type DatasetCompatibilityResult,
} from '../utils/datasetIdentity';
import { decodeRleU8 } from '../utils/format';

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
  sessionBusy: boolean;
  manifest: FixtureManifest | null;
  terrain: TerrainDecoded | null;
  evidence: Mission01Evidence | null;
  scenario: ScenarioData | null;
  scenarioLoading: boolean;
  activeView: AppViewId;
  setActiveView: (v: AppViewId) => void;
  dataMode: DataModeId;
  selectDataMode: (mode: DataModeId) => void;
  compatibility: DatasetCompatibilityResult;
  simulationOverlaysEnabled: boolean;
  selectedScenarioId: string;
  selectScenario: (id: string) => void;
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

  const [manifest, setManifest] = useState<FixtureManifest | null>(null);
  const [terrain, setTerrain] = useState<TerrainDecoded | null>(null);
  const [evidence, setEvidence] = useState<Mission01Evidence | null>(null);
  const [scenario, setScenario] = useState<ScenarioData | null>(null);

  const [activeView, setActiveView] = useState<AppViewId>('twin');
  const [dataMode, setDataMode] = useState<DataModeId>('MODE_A_SYNTHETIC');
  const [selectedScenarioId, setSelectedScenarioId] = useState(DEFAULT_SCENARIO_ID);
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

  const showRealContext = dataMode === 'MODE_B_REAL_CONTEXT' || dataMode === 'MODE_C_REAL_DEMO_SIM';

  const clearError = useCallback(() => {
    setError(null);
  }, []);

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
        setSessionId(created.session_id);
        setEngineSimulationId(created.engine_simulation_id);
        setSessionStatus(created.status);
        setSessionProgress({ stepsCompleted: created.steps_completed, totalSteps: created.total_steps });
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
      opts?: { initialStep?: number; modeOverride?: DataModeId; createFreshOnly?: boolean },
    ) => {
      const reqId = ++requestSeqRef.current;
      setIsPlaying(false);
      setScenarioLoading(true);
      setPreviewCandidateRoutes(false);
      setSelectedCell(null);
      try {
        const meta = manifest?.scenarios.find((s) => s.scenario_id === id);
        const targetDsId = meta?.dataset_id ?? 'synthetic_dev_v0_1';
        const t = await adapter.loadTerrain(targetDsId);
        const created = await firelineApiClient.createSimulation(id, {
          policyMode: 'rolling_horizon',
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
          (targetDsId === 'real_ooty_public_v1' ? 'MODE_C_REAL_DEMO_SIM' : 'MODE_A_SYNTHETIC');
        setDataMode(nextMode);
        if (nextMode !== 'MODE_A_SYNTHETIC') {
          setBaseLayer((prev) => (prev === 'vulnerability' ? 'terrain' : prev));
        }

        setSelectedScenarioId(id);
        setSessionId(sessionResp.session_id);
        setEngineSimulationId(sessionResp.engine_simulation_id);
        setSessionStatus(sessionResp.status);
        setSessionProgress({
          stepsCompleted: sessionResp.steps_completed,
          totalSteps: sessionResp.total_steps,
        });

        if (sessionResp.scenario_bundle) {
          const sc = sessionResp.scenario_bundle;
          setScenario(sc);
          const prefRun =
            sc.runs.find((r) => r.run_id === 'rolling_horizon') ??
            sc.runs.find((r) => r.run_id === 'rolling_horizon_fixed') ??
            sc.runs.find((r) => r.run_id === 'dispatch_from_checkpoint') ??
            sc.runs[0];
          setSelectedRunId(prefRun?.run_id ?? 'rolling_horizon');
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
    [adapter, manifest, handleApiError],
  );

  const selectDataMode = useCallback(
    async (mode: DataModeId) => {
      if (mode === 'MODE_A_SYNTHETIC') {
        await loadCuratedScenarioSession('RESOURCE_CONTAINMENT', {
          initialStep: 14,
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
          initialStep: 22,
          modeOverride: 'MODE_C_REAL_DEMO_SIM',
        });
      }
    },
    [adapter, loadCuratedScenarioSession, handleApiError],
  );

  const selectScenario = useCallback(
    async (id: string) => {
      if (!id) return;
      await loadCuratedScenarioSession(id, { initialStep: 0 });
    },
    [loadCuratedScenarioSession],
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
        setSessionId(updated.session_id);
        setEngineSimulationId(updated.engine_simulation_id);
        setSessionStatus(updated.status);
        setSessionProgress({
          stepsCompleted: updated.steps_completed,
          totalSteps: updated.total_steps,
        });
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
    [handleApiError],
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
      setSessionId(executed.session_id);
      setEngineSimulationId(executed.engine_simulation_id);
      setSessionStatus(executed.status);
      setSessionProgress({
        stepsCompleted: executed.steps_completed,
        totalSteps: executed.total_steps,
      });
      if (executed.scenario_bundle) {
        const sc = executed.scenario_bundle;
        setScenario(sc);
        const prefRun =
          sc.runs.find((r) => r.run_id === 'rolling_horizon') ??
          sc.runs.find((r) => r.run_id === 'rolling_horizon_fixed') ??
          sc.runs.find((r) => r.run_id === 'dispatch_from_checkpoint') ??
          sc.runs[0];
        setSelectedRunId(prefRun?.run_id ?? 'rolling_horizon');
        setSelectedCandidateId(sc.optimization?.official_winner_candidate_id ?? null);
        setCurrentStep((prev) => {
          const mx = prefRun ? Math.max(0, prefRun.frames.length - 1) : 0;
          return Math.min(prev, mx);
        });
      }
      setError(null);
    } catch (err) {
      if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
        handleApiError(err);
      }
    } finally {
      if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
        setSessionBusy(false);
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
        setSessionId(resetResp.session_id);
        setEngineSimulationId(resetResp.engine_simulation_id);
        setSessionStatus(resetResp.status);
        setSessionProgress({
          stepsCompleted: resetResp.steps_completed,
          totalSteps: resetResp.total_steps,
        });
        setScenario((prev) => {
          if (!prev) return prev;
          return {
            ...prev,
            runs: [resetResp.live_run],
            optimization: null,
          };
        });
        setSelectedRunId(resetResp.live_run.run_id);
        setCurrentStep(0);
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
  }, [handleApiError]);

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
      if (sid && sessionStatus !== 'COMPLETED') {
        void firelineApiClient.pauseSimulation(sid).catch((err) => {
          if (sid === sessionIdRef.current && reqId === requestSeqRef.current) {
            handleApiError(err);
          }
        });
      }
    } else {
      const sid = sessionIdRef.current;
      const reqId = requestSeqRef.current;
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
    sessionBusy,
    manifest,
    terrain,
    evidence,
    scenario,
    scenarioLoading,
    activeView,
    setActiveView,
    dataMode,
    selectDataMode,
    compatibility,
    simulationOverlaysEnabled,
    selectedScenarioId,
    selectScenario,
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
