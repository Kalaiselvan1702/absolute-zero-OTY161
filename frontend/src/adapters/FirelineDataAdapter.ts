import type {
  BlackoutFixtureManifest,
  BlackoutSnapshotPayload,
  FixtureManifest,
  Mission01Evidence,
  ScenarioData,
  TerrainDecoded,
} from '../types/fireline';

/**
 * Strict frontend-backend boundary interface.
 * UI components depend ONLY on this contract — never on raw URLs or Python internals.
 */
export interface FirelineDataAdapter {
  readonly mode: 'OFFLINE_PYTHON_SNAPSHOTS' | 'LIVE_HTTP_API';
  readonly description: string;
  loadManifest(): Promise<FixtureManifest>;
  loadTerrain(datasetId?: string): Promise<TerrainDecoded>;
  loadScenario(scenarioId: string): Promise<ScenarioData>;
  loadMission01Evidence(): Promise<Mission01Evidence>;
  loadBlackoutManifest(): Promise<BlackoutFixtureManifest>;
  loadBlackoutSnapshot(
    scenarioId: 'CAL01' | 'BLIND01' | 'BLIND02',
    checkpointStep: number,
  ): Promise<BlackoutSnapshotPayload>;
}
