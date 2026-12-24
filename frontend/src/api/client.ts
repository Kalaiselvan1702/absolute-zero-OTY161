import type {
  AnalystApiResponse,
  BackendHealthPayload,
  BlackoutFixtureManifest,
  BlackoutSnapshotPayload,
  FixtureManifest,
  HcmapcStatePayload,
  Mission01Evidence,
  PolicyMode,
  ScenarioData,
  SessionLogisticsPayload,
  SimulationSessionPayload,
  TerrainPayloadRaw,
} from '../types/fireline';

export class BackendUnavailableError extends Error {
  readonly code = 'BACKEND_UNAVAILABLE';
  constructor(message: string, readonly causeError?: unknown) {
    super(message);
    this.name = 'BackendUnavailableError';
  }
}

export class FirelineApiError extends Error {
  constructor(
    message: string,
    readonly httpStatus: number,
    readonly errorCode: string,
  ) {
    super(message);
    this.name = 'FirelineApiError';
  }
}

interface RequestOptions {
  method?: 'GET' | 'POST';
  body?: unknown;
  timeoutMs?: number;
  cancelKey?: string;
  dedupeKey?: string;
  signal?: AbortSignal;
}

const DEFAULT_TIMEOUT_MS = 45_000;
const HEALTH_TIMEOUT_MS = 8_000;
const CREATE_SESSION_TIMEOUT_MS = 15_000;
const EXECUTION_TIMEOUT_MS = 120_000;

const FORBIDDEN_TRUTH_KEYS = [
  'burning_now',
  'affected_now',
  'new_affected_3',
  'new_affected_6',
  'state_code',
  'state_label',
  'calibration_truth',
];

function assertObject(val: unknown, label: string): Record<string, unknown> {
  if (!val || typeof val !== 'object' || Array.isArray(val)) {
    throw new FirelineApiError(`Invalid backend payload for ${label}: expected object.`, 502, 'SCHEMA_ERROR');
  }
  return val as Record<string, unknown>;
}

const FORBIDDEN_TRUTH_KEY_SET = new Set(FORBIDDEN_TRUTH_KEYS);

function findForbiddenTruthKey(value: unknown, seen = new WeakSet<object>()): string | null {
  if (!value || typeof value !== 'object') return null;
  if (seen.has(value)) return null;
  seen.add(value);
  if (Array.isArray(value)) {
    for (const item of value) {
      const hit = findForbiddenTruthKey(item, seen);
      if (hit !== null) return hit;
    }
    return null;
  }
  const rec = value as Record<string, unknown>;
  for (const [k, v] of Object.entries(rec)) {
    if (FORBIDDEN_TRUTH_KEY_SET.has(k)) return k;
    const hit = findForbiddenTruthKey(v, seen);
    if (hit !== null) return hit;
  }
  return null;
}

function validateBlackoutSnapshot(data: unknown): BlackoutSnapshotPayload {
  const obj = assertObject(data, 'BLACKOUT snapshot');
  const leakedKey = findForbiddenTruthKey(obj);
  if (leakedKey !== null) {
    throw new FirelineApiError(
      `Rejected BLACKOUT payload: forbidden truth key "${leakedKey}" detected.`,
      502,
      'TRUTH_LEAK_GUARD',
    );
  }
  if (obj.evaluation_truth_exposed !== false || obj.has_evaluation_labels !== false) {
    throw new FirelineApiError(
      'Rejected BLACKOUT payload: evaluation_truth_exposed and has_evaluation_labels must be false.',
      502,
      'TRUTH_LEAK_GUARD',
    );
  }
  if (obj.grid_rows !== 64 || obj.grid_cols !== 64) {
    throw new FirelineApiError('Rejected BLACKOUT payload: grid must be 64x64.', 502, 'SCHEMA_ERROR');
  }
  const burnable = obj.burnable;
  if (!Array.isArray(burnable) || burnable.length !== 4096) {
    throw new FirelineApiError('Rejected BLACKOUT payload: expected 4,096 burnable cells.', 502, 'SCHEMA_ERROR');
  }
  return data as BlackoutSnapshotPayload;
}

function validateSessionPayload(data: unknown): SimulationSessionPayload {
  const obj = assertObject(data, 'simulation session');
  if (typeof obj.session_id !== 'string' || !obj.session_id) {
    throw new FirelineApiError('Invalid session payload: missing session_id.', 502, 'SCHEMA_ERROR');
  }
  if (typeof obj.engine_simulation_id !== 'string' || !obj.engine_simulation_id) {
    throw new FirelineApiError('Invalid session payload: missing engine_simulation_id.', 502, 'SCHEMA_ERROR');
  }
  return data as SimulationSessionPayload;
}

function normalizeBaseUrl(): string {
  const envUrl = import.meta.env.VITE_API_BASE_URL;
  if (typeof envUrl === 'string' && envUrl.trim().length > 0) {
    return envUrl.trim().replace(/\/+$/, '');
  }
  return '';
}

export class FirelineApiClient {
  readonly baseUrl: string;
  private inFlightGets = new Map<string, Promise<unknown>>();
  private cancelControllers = new Map<string, AbortController>();

  constructor(baseUrl: string = normalizeBaseUrl()) {
    this.baseUrl = baseUrl;
  }

  get apiDisplayOrigin(): string {
    return this.baseUrl || `${window.location.origin}/api (proxied → 127.0.0.1:8787)`;
  }

  cancel(cancelKey: string): void {
    const prev = this.cancelControllers.get(cancelKey);
    if (prev) {
      prev.abort();
      this.cancelControllers.delete(cancelKey);
    }
  }

  private async request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
    const method = opts.method ?? 'GET';
    const url = `${this.baseUrl}${path}`;

    if (method === 'GET' && opts.dedupeKey && this.inFlightGets.has(opts.dedupeKey)) {
      return this.inFlightGets.get(opts.dedupeKey) as Promise<T>;
    }

    if (opts.cancelKey) {
      this.cancel(opts.cancelKey);
    }

    const controller = new AbortController();
    if (opts.cancelKey) {
      this.cancelControllers.set(opts.cancelKey, controller);
    }

    const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    const timer = window.setTimeout(() => controller.abort(new DOMException('Timeout', 'TimeoutError')), timeoutMs);

    const onExternalAbort = () => controller.abort(opts.signal?.reason);
    if (opts.signal) {
      if (opts.signal.aborted) {
        onExternalAbort();
      } else {
        opts.signal.addEventListener('abort', onExternalAbort, { once: true });
      }
    }

    const run = (async (): Promise<T> => {
      try {
        const res = await fetch(url, {
          method,
          headers: opts.body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
          body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
          signal: controller.signal,
          cache: 'no-store',
        });

        const text = await res.text();
        let parsed: unknown = null;
        if (text) {
          try {
            parsed = JSON.parse(text);
          } catch {
            if (!res.ok) {
              throw new BackendUnavailableError(
                `Backend returned non-JSON HTTP ${res.status} for ${path}. Start the FIRELINE API server on 127.0.0.1:8787.`,
              );
            }
            throw new FirelineApiError(`Invalid JSON response from ${path}.`, 502, 'INVALID_JSON');
          }
        }

        if (!res.ok) {
          // Vite proxy returns 502/504/500 with empty/plain text when backend process is down.
          const pObj = parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
          if (!pObj?.error_code && (res.status === 502 || res.status === 504)) {
            throw new BackendUnavailableError(
              `FIRELINE Python backend is unreachable (HTTP ${res.status}).`,
            );
          }
          const code = typeof pObj?.error_code === 'string' ? pObj.error_code : `HTTP_${res.status}`;
          const msg =
            typeof pObj?.message === 'string'
              ? pObj.message
              : `Backend request failed (${res.status}) for ${path}.`;
          throw new FirelineApiError(msg, res.status, code);
        }

        return parsed as T;
      } catch (err) {
        if (err instanceof BackendUnavailableError || err instanceof FirelineApiError) {
          throw err;
        }
        if (err instanceof DOMException && err.name === 'AbortError') {
          throw err;
        }
        if (err instanceof DOMException && err.name === 'TimeoutError') {
          throw new BackendUnavailableError(
            `Backend request timed out after ${Math.round(timeoutMs / 1000)}s for ${path}.`,
            err,
          );
        }
        throw new BackendUnavailableError(
          `Cannot reach FIRELINE Python backend at ${this.apiDisplayOrigin}. Ensure the server is running.`,
          err,
        );
      } finally {
        window.clearTimeout(timer);
        if (opts.signal) opts.signal.removeEventListener('abort', onExternalAbort);
        if (opts.cancelKey && this.cancelControllers.get(opts.cancelKey) === controller) {
          this.cancelControllers.delete(opts.cancelKey);
        }
        if (method === 'GET' && opts.dedupeKey) {
          this.inFlightGets.delete(opts.dedupeKey);
        }
      }
    })();

    if (method === 'GET' && opts.dedupeKey) {
      this.inFlightGets.set(opts.dedupeKey, run);
    }
    return run;
  }

  async getHealth(signal?: AbortSignal): Promise<BackendHealthPayload> {
    const data = await this.request<BackendHealthPayload>('/api/health', {
      timeoutMs: HEALTH_TIMEOUT_MS,
      signal,
    });
    const obj = assertObject(data, 'health');
    if (obj.status !== 'OK' || obj.source !== 'LIVE_PYTHON_BACKEND') {
      throw new BackendUnavailableError('Invalid health response from backend.');
    }
    return data;
  }

  async getCatalogue(): Promise<FixtureManifest> {
    const data = await this.request<FixtureManifest>('/api/scenarios', {
      dedupeKey: 'GET:/api/scenarios',
    });
    const obj = assertObject(data, 'catalogue');
    if (!Array.isArray(obj.scenarios)) {
      throw new FirelineApiError('Invalid catalogue payload: missing scenarios array.', 502, 'SCHEMA_ERROR');
    }
    return data;
  }

  async getTerrain(datasetId = 'synthetic_dev_v0_1'): Promise<TerrainPayloadRaw> {
    const safeId = encodeURIComponent(datasetId);
    const data = await this.request<TerrainPayloadRaw>(`/api/terrain/${safeId}`, {
      dedupeKey: `GET:/api/terrain/${safeId}`,
    });
    const obj = assertObject(data, 'terrain');
    const grid = assertObject(obj.grid, 'terrain.grid');
    if (grid.rows !== 64 || grid.cols !== 64) {
      throw new FirelineApiError('Invalid terrain grid dimensions; expected 64x64.', 502, 'SCHEMA_ERROR');
    }
    return data;
  }

  async getEvidence(): Promise<Mission01Evidence> {
    return this.request<Mission01Evidence>('/api/evidence', {
      dedupeKey: 'GET:/api/evidence',
    });
  }

  async getScenarioBundle(scenarioId: string): Promise<ScenarioData> {
    const safeId = encodeURIComponent(scenarioId);
    return this.request<ScenarioData>(`/api/scenarios/${safeId}`, {
      timeoutMs: EXECUTION_TIMEOUT_MS,
      dedupeKey: `GET:/api/scenarios/${safeId}`,
    });
  }

  async createSimulation(
    scenarioId: string,
    opts?: {
      seed?: number;
      horizonSteps?: number;
      policyMode?: PolicyMode | string;
      useSyntheticReserves?: boolean;
      detectionDelaySteps?: number;
      cancelKey?: string;
    },
  ): Promise<SimulationSessionPayload> {
    const body: Record<string, unknown> = { scenario_id: scenarioId };
    if (opts?.seed !== undefined) body.seed = opts.seed;
    if (opts?.horizonSteps !== undefined) body.horizon_steps = opts.horizonSteps;
    if (opts?.policyMode !== undefined) body.policy_mode = opts.policyMode;
    if (opts?.useSyntheticReserves !== undefined) {
      body.use_synthetic_reserves = opts.useSyntheticReserves;
    }
    if (opts?.detectionDelaySteps !== undefined) {
      body.detection_delay_steps = opts.detectionDelaySteps;
    }
    const data = await this.request<unknown>('/api/simulations', {
      method: 'POST',
      body,
      timeoutMs: CREATE_SESSION_TIMEOUT_MS,
      cancelKey: opts?.cancelKey,
    });
    return validateSessionPayload(data);
  }

  async getSimulationHcmapc(sessionId: string): Promise<HcmapcStatePayload> {
    const safeId = encodeURIComponent(sessionId);
    const data = await this.request<HcmapcStatePayload>(
      `/api/simulations/${safeId}/hcmapc`,
    );
    assertObject(data, 'simulation hcmapc');
    return data;
  }

  async getSimulation(sessionId: string, includeComparison = false): Promise<SimulationSessionPayload> {
    const safeId = encodeURIComponent(sessionId);
    const data = await this.request<unknown>(
      `/api/simulations/${safeId}?include_comparison=${includeComparison ? 'true' : 'false'}`,
    );
    return validateSessionPayload(data);
  }

  async getSimulationLogistics(sessionId: string): Promise<SessionLogisticsPayload> {
    const safeId = encodeURIComponent(sessionId);
    const data = await this.request<SessionLogisticsPayload>(
      `/api/simulations/${safeId}/logistics`,
      { dedupeKey: `GET:/api/simulations/${safeId}/logistics` },
    );
    assertObject(data, 'simulation logistics');
    return data;
  }

  async getSimulationExtinction(sessionId: string): Promise<import('../types/fireline').UnifiedExtinctionDecisionPayload> {
    const safeId = encodeURIComponent(sessionId);
    const data = await this.request<import('../types/fireline').UnifiedExtinctionDecisionPayload>(
      `/api/simulations/${safeId}/extinction`,
      { dedupeKey: `GET:/api/simulations/${safeId}/extinction` },
    );
    assertObject(data, 'simulation extinction');
    return data;
  }

  async advanceSimulation(
    sessionId: string,
    steps = 1,
    cancelKey?: string,
  ): Promise<SimulationSessionPayload> {
    const safeId = encodeURIComponent(sessionId);
    const data = await this.request<unknown>(`/api/simulations/${safeId}/advance`, {
      method: 'POST',
      body: { steps },
      timeoutMs: EXECUTION_TIMEOUT_MS,
      cancelKey,
    });
    return validateSessionPayload(data);
  }

  async executeSimulation(
    sessionId: string,
    cancelKey?: string,
    opts?: { includeComparison?: boolean },
  ): Promise<SimulationSessionPayload> {
    const safeId = encodeURIComponent(sessionId);
    const data = await this.request<unknown>(`/api/simulations/${safeId}/execute`, {
      method: 'POST',
      body: opts?.includeComparison === undefined ? {} : { include_comparison: opts.includeComparison },
      timeoutMs: EXECUTION_TIMEOUT_MS,
      cancelKey,
    });
    return validateSessionPayload(data);
  }

  async pauseSimulation(sessionId: string): Promise<SimulationSessionPayload> {
    const data = await this.request<unknown>(
      `/api/simulations/${encodeURIComponent(sessionId)}/pause`,
      { method: 'POST', body: {} },
    );
    return validateSessionPayload(data);
  }

  async resumeSimulation(sessionId: string): Promise<SimulationSessionPayload> {
    const data = await this.request<unknown>(
      `/api/simulations/${encodeURIComponent(sessionId)}/resume`,
      { method: 'POST', body: {} },
    );
    return validateSessionPayload(data);
  }

  async resetSimulation(sessionId: string): Promise<SimulationSessionPayload> {
    const data = await this.request<unknown>(
      `/api/simulations/${encodeURIComponent(sessionId)}/reset`,
      { method: 'POST', body: {} },
    );
    return validateSessionPayload(data);
  }

  async extendSimulationHorizon(
    sessionId: string,
    opts: { targetHorizonSteps?: number; additionalSteps?: number },
  ): Promise<SimulationSessionPayload> {
    const body: Record<string, unknown> = {};
    if (opts.targetHorizonSteps !== undefined) {
      body.target_horizon_steps = opts.targetHorizonSteps;
    }
    if (opts.additionalSteps !== undefined) {
      body.additional_steps = opts.additionalSteps;
    }
    const data = await this.request<unknown>(
      `/api/simulations/${encodeURIComponent(sessionId)}/extend`,
      { method: 'POST', body },
    );
    return validateSessionPayload(data);
  }

  async updateSimulationWeather(
    sessionId: string,
    payload: {
      timeline?: Record<string, unknown>;
      records?: Array<Record<string, unknown>>;
      continuation_policy?: string;
      require_humidity?: boolean;
      require_temperature?: boolean;
    },
  ): Promise<SimulationSessionPayload> {
    const data = await this.request<unknown>(
      `/api/simulations/${encodeURIComponent(sessionId)}/weather`,
      { method: 'POST', body: payload },
    );
    return validateSessionPayload(data);
  }

  async getBlackoutCatalogue(cancelKey?: string): Promise<BlackoutFixtureManifest> {
    const data = await this.request<BlackoutFixtureManifest>('/api/blackout/catalogue', {
      timeoutMs: EXECUTION_TIMEOUT_MS,
      cancelKey,
      dedupeKey: 'GET:/api/blackout/catalogue',
    });
    const obj = assertObject(data, 'BLACKOUT catalogue');
    if (obj.evaluation_truth_exposed !== false) {
      throw new FirelineApiError(
        'Rejected BLACKOUT catalogue: evaluation_truth_exposed must be false.',
        502,
        'TRUTH_LEAK_GUARD',
      );
    }
    return data;
  }

  async replayBlackoutCheckpoint(
    scenarioId: 'CAL01' | 'BLIND01' | 'BLIND02',
    checkpointStep: number,
    opts?: { forceRecompute?: boolean; cancelKey?: string },
  ): Promise<BlackoutSnapshotPayload> {
    const data = await this.request<unknown>('/api/blackout/replay', {
      method: 'POST',
      body: {
        scenario_id: scenarioId,
        checkpoint_step: checkpointStep,
        force_recompute: Boolean(opts?.forceRecompute),
      },
      timeoutMs: EXECUTION_TIMEOUT_MS,
      cancelKey: opts?.cancelKey,
    });
    return validateBlackoutSnapshot(data);
  }

  async getOpsAnalystStatus(): Promise<BackendHealthPayload['analyst']> {
    return this.request<BackendHealthPayload['analyst']>('/api/blackout/analyst/status', {
      timeoutMs: HEALTH_TIMEOUT_MS,
    });
  }

  async askOpsAnalyst(payload: {
    scenario_id: 'CAL01' | 'BLIND01' | 'BLIND02';
    checkpoint_step: number;
    question: string;
    selected_cell?: [number, number] | null;
  }): Promise<AnalystApiResponse> {
    const body: Record<string, unknown> = {
      scenario_id: payload.scenario_id,
      checkpoint_step: payload.checkpoint_step,
      question: payload.question,
    };
    if (payload.selected_cell) {
      body.selected_cell = payload.selected_cell;
    }
    return this.request<AnalystApiResponse>('/api/blackout/analyst', {
      method: 'POST',
      body,
      timeoutMs: EXECUTION_TIMEOUT_MS,
    });
  }
}

export const firelineApiClient = new FirelineApiClient();
