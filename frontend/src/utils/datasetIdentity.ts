import type { DatasetIdentity } from '../types/fireline';

export interface DatasetCompatibilityResult {
  compatible: boolean;
  reasons: string[];
}

const TRANSFORM_TOL = 1e-6;

/**
 * Fail-closed spatial & analytical compatibility check.
 * A matching 64x64 shape alone does NOT establish alignment — dataset_id,
 * CRS, affine transform, cell size, burnable-mask SHA-256, and water-mask SHA-256
 * must ALL match before any simulation/route/unit overlay may be rendered.
 */
export function checkDatasetCompatibility(
  terrainId: DatasetIdentity | null | undefined,
  runId: DatasetIdentity | null | undefined,
): DatasetCompatibilityResult {
  const reasons: string[] = [];
  if (!terrainId) {
    return { compatible: false, reasons: ['Missing terrain dataset_identity metadata.'] };
  }
  if (!runId) {
    return { compatible: false, reasons: ['Missing simulation run dataset_identity metadata.'] };
  }
  if (terrainId.dataset_id !== runId.dataset_id) {
    reasons.push(
      `dataset_id mismatch: terrain=${terrainId.dataset_id} vs run=${runId.dataset_id}`,
    );
  }
  if (terrainId.grid_rows !== runId.grid_rows || terrainId.grid_cols !== runId.grid_cols) {
    reasons.push(
      `grid shape mismatch: terrain=${terrainId.grid_rows}×${terrainId.grid_cols} vs run=${runId.grid_rows}×${runId.grid_cols}`,
    );
  }
  if (Math.abs(terrainId.cell_size_m - runId.cell_size_m) > TRANSFORM_TOL) {
    reasons.push(
      `cell_size_m mismatch: terrain=${terrainId.cell_size_m} vs run=${runId.cell_size_m}`,
    );
  }
  if (terrainId.crs !== runId.crs) {
    reasons.push(`CRS mismatch: terrain=${terrainId.crs} vs run=${runId.crs}`);
  }
  if (
    terrainId.transform.length !== runId.transform.length ||
    terrainId.transform.some((v, i) => Math.abs(v - runId.transform[i]) > TRANSFORM_TOL)
  ) {
    reasons.push('Affine transform mismatch between terrain and simulation run.');
  }
  if (terrainId.burnable_mask_sha256 !== runId.burnable_mask_sha256) {
    reasons.push(
      `burnable_mask_sha256 mismatch: terrain=${terrainId.burnable_mask_sha256} vs run=${runId.burnable_mask_sha256}`,
    );
  }
  if (terrainId.water_mask_sha256 !== runId.water_mask_sha256) {
    reasons.push(
      `water_mask_sha256 mismatch: terrain=${terrainId.water_mask_sha256} vs run=${runId.water_mask_sha256}`,
    );
  }
  return { compatible: reasons.length === 0, reasons };
}
