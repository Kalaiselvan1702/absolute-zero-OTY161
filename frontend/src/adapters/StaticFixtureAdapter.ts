import type {
  BlackoutFixtureManifest,
  BlackoutSnapshotPayload,
  FixtureManifest,
  Mission01Evidence,
  ScenarioData,
  TerrainDecoded,
  TerrainPayloadRaw,
} from '../types/fireline';
import { decodeRleU8, finiteRange, toFloat32 } from '../utils/format';
import type { FirelineDataAdapter } from './FirelineDataAdapter';

/**
 * Offline adapter reading genuine pre-exported Python FIRELINE engine JSON snapshots
 * bundled in frontend/public/fixtures/. Zero TypeScript wildfire simulation is performed.
 */
export class StaticFixtureAdapter implements FirelineDataAdapter {
  readonly mode = 'OFFLINE_PYTHON_SNAPSHOTS' as const;
  readonly description =
    'Reads read-only offline JSON snapshots exported from the Python FIRELINE engine (synthetic input dataset).';

  private manifestCache: FixtureManifest | null = null;
  private terrainCache = new Map<string, TerrainDecoded>();
  private evidenceCache: Mission01Evidence | null = null;
  private scenarioCache = new Map<string, ScenarioData>();
  private blackoutManifestCache: BlackoutFixtureManifest | null = null;
  private blackoutSnapshotCache = new Map<string, BlackoutSnapshotPayload>();

  private resolveUrl(relPath: string): string {
    const clean = relPath.replace(/^\.?\//, '');
    return `${import.meta.env.BASE_URL}${clean}`;
  }

  async loadManifest(): Promise<FixtureManifest> {
    if (this.manifestCache) return this.manifestCache;
    const res = await fetch(this.resolveUrl('fixtures/manifest.json'));
    if (!res.ok) {
      throw new Error(`Failed to load offline manifest.json (${res.status}).`);
    }
    const data = (await res.json()) as FixtureManifest;
    this.manifestCache = data;
    return data;
  }

  async loadTerrain(datasetId = 'synthetic_dev_v0_1'): Promise<TerrainDecoded> {
    const cached = this.terrainCache.get(datasetId);
    if (cached) return cached;
    const manifest = await this.loadManifest();
    const dsEntry = manifest.datasets?.[datasetId];
    const terrainFile = dsEntry?.terrain_file ?? manifest.terrain_file;
    const res = await fetch(this.resolveUrl(terrainFile));
    if (!res.ok) {
      throw new Error(`Failed to load offline terrain fixture "${terrainFile}" (${res.status}).`);
    }
    const raw = (await res.json()) as TerrainPayloadRaw;
    const total = raw.grid.rows * raw.grid.cols;
    const elev = toFloat32(raw.layers.elevation_m);
    const slope = toFloat32(raw.layers.slope_deg);
    const fuel = toFloat32(raw.layers.effective_fuel_load_kg_m2);
    const moisture = toFloat32(raw.layers.fuel_moisture_pct);
    const riskCatRaw = decodeRleU8(raw.layers.risk_category, total);
    const riskCat = new Int8Array(total);
    for (let i = 0; i < total; i++) riskCat[i] = riskCatRaw[i] - 1;

    const decoded: TerrainDecoded = {
      ...raw,
      layers: {
        elevation_m: elev,
        slope_deg: slope,
        landcover_code: decodeRleU8(raw.layers.landcover_code, total),
        burnable_mask: decodeRleU8(raw.layers.burnable_mask, total),
        partition_mask: decodeRleU8(raw.layers.partition_mask, total),
        effective_fuel_load_kg_m2: fuel,
        fuel_moisture_pct: moisture,
        heuristic_ignition_risk_score: toFloat32(raw.layers.heuristic_ignition_risk_score),
        risk_category: riskCat,
        vulnerability_score_s01_proxy: toFloat32(raw.layers.vulnerability_score_s01_proxy),
      },
      elevationRange: finiteRange(elev),
      slopeRange: finiteRange(slope),
      fuelRange: finiteRange(fuel),
      moistureRange: finiteRange(moisture),
    };
    this.terrainCache.set(datasetId, decoded);
    return decoded;
  }

  async loadScenario(scenarioId: string): Promise<ScenarioData> {
    const cached = this.scenarioCache.get(scenarioId);
    if (cached) return cached;
    const manifest = await this.loadManifest();
    const entry = manifest.scenarios.find((s) => s.scenario_id === scenarioId);
    if (!entry) {
      throw new Error(`Unknown scenario_id "${scenarioId}".`);
    }
    const res = await fetch(this.resolveUrl(entry.file));
    if (!res.ok) {
      throw new Error(`Failed to load scenario "${scenarioId}" (${res.status}).`);
    }
    const data = (await res.json()) as ScenarioData;
    this.scenarioCache.set(scenarioId, data);
    return data;
  }

  async loadMission01Evidence(): Promise<Mission01Evidence> {
    if (this.evidenceCache) return this.evidenceCache;
    const res = await fetch(this.resolveUrl('fixtures/mission01_evidence.json'));
    if (!res.ok) {
      throw new Error(`Failed to load mission01_evidence.json (${res.status}).`);
    }
    const data = (await res.json()) as Mission01Evidence;
    this.evidenceCache = data;
    return data;
  }

  async loadBlackoutManifest(): Promise<BlackoutFixtureManifest> {
    if (this.blackoutManifestCache) return this.blackoutManifestCache;
    const res = await fetch(this.resolveUrl('fixtures/blackout/manifest.json'));
    if (!res.ok) {
      throw new Error(`Failed to load blackout/manifest.json (${res.status}).`);
    }
    const data = (await res.json()) as BlackoutFixtureManifest;
    this.blackoutManifestCache = data;
    return data;
  }

  async loadBlackoutSnapshot(
    scenarioId: 'CAL01' | 'BLIND01' | 'BLIND02',
    checkpointStep: number,
  ): Promise<BlackoutSnapshotPayload> {
    const key = `${scenarioId}_T${checkpointStep}`;
    const cached = this.blackoutSnapshotCache.get(key);
    if (cached) return cached;
    const manifest = await this.loadBlackoutManifest();
    const entry = manifest.entries.find(
      (e) => e.scenario_id === scenarioId && e.checkpoint_step === checkpointStep,
    );
    if (!entry) {
      throw new Error(`Unknown BLACKOUT snapshot: ${scenarioId} T${checkpointStep}.`);
    }
    const res = await fetch(this.resolveUrl(entry.file));
    if (!res.ok) {
      throw new Error(`Failed to load BLACKOUT snapshot "${entry.file}" (${res.status}).`);
    }
    const data = (await res.json()) as BlackoutSnapshotPayload;
    if (data.evaluation_truth_exposed !== false) {
      throw new Error('Rejected BLACKOUT fixture: evaluation_truth_exposed must be false.');
    }
    this.blackoutSnapshotCache.set(key, data);
    return data;
  }
}
