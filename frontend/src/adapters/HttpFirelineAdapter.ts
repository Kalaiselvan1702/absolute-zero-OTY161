import { firelineApiClient, type FirelineApiClient } from '../api/client';
import type {
  BlackoutFixtureManifest,
  BlackoutSnapshotPayload,
  FixtureManifest,
  Mission01Evidence,
  ScenarioData,
  TerrainDecoded,
} from '../types/fireline';
import { decodeRleU8, finiteRange, toFloat32 } from '../utils/format';
import type { FirelineDataAdapter } from './FirelineDataAdapter';

/**
 * Authoritative live HTTP adapter communicating with the Python FIRELINE API server.
 * Zero silent fallback to static fixtures or synthetic values.
 */
export class HttpFirelineAdapter implements FirelineDataAdapter {
  readonly mode = 'LIVE_HTTP_API' as const;
  readonly description =
    'Connected to authoritative live Python FIRELINE backend API (simulation engine, BLACKOUT replay, and optional analyst).';

  private terrainCache = new Map<string, TerrainDecoded>();

  constructor(private readonly client: FirelineApiClient = firelineApiClient) {}

  async loadManifest(): Promise<FixtureManifest> {
    return this.client.getCatalogue();
  }

  async loadTerrain(datasetId = 'synthetic_dev_v0_1'): Promise<TerrainDecoded> {
    const cached = this.terrainCache.get(datasetId);
    if (cached) return cached;
    const raw = await this.client.getTerrain(datasetId);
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
    return this.client.getScenarioBundle(scenarioId);
  }

  async loadMission01Evidence(): Promise<Mission01Evidence> {
    return this.client.getEvidence();
  }

  async loadBlackoutManifest(): Promise<BlackoutFixtureManifest> {
    return this.client.getBlackoutCatalogue();
  }

  async loadBlackoutSnapshot(
    scenarioId: 'CAL01' | 'BLIND01' | 'BLIND02',
    checkpointStep: number,
  ): Promise<BlackoutSnapshotPayload> {
    return this.client.replayBlackoutCheckpoint(scenarioId, checkpointStep, {
      cancelKey: 'blackout-replay',
    });
  }
}
