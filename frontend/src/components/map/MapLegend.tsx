import { useCommand } from '../../state/CommandContext';
import { hasFiniteValues } from '../../utils/format';

export function MapLegend() {
  const {
    baseLayer,
    terrain,
    showRealContext,
    simulationOverlaysEnabled,
    dataMode,
    showPredictedFronts,
    predictionHorizonMin,
    policyMode,
  } = useCommand();

  // Detect constant/uniform moisture or fuel arrays directly (finiteRange pads min===max by +1)
  const moistureUniformVal = (() => {
    if (!terrain) return null;
    const arr = terrain.layers.fuel_moisture_pct;
    let first: number | null = null;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (first === null) first = v;
      else if (Math.abs(v - first) > 1e-3) return null;
    }
    return first;
  })();

  const hasElev =
    !terrain ||
    (hasFiniteValues(terrain.layers.elevation_m) &&
      Number.isFinite(terrain.elevationRange[0]) &&
      Number.isFinite(terrain.elevationRange[1]));
  const hasSlope =
    !terrain ||
    (hasFiniteValues(terrain.layers.slope_deg) &&
      Number.isFinite(terrain.slopeRange[0]) &&
      Number.isFinite(terrain.slopeRange[1]));
  const hasFuel =
    !terrain ||
    (hasFiniteValues(terrain.layers.effective_fuel_load_kg_m2) &&
      Number.isFinite(terrain.fuelRange[0]) &&
      Number.isFinite(terrain.fuelRange[1]));
  const hasMoisture =
    !terrain ||
    (hasFiniteValues(terrain.layers.fuel_moisture_pct) &&
      Number.isFinite(terrain.moistureRange[0]) &&
      Number.isFinite(terrain.moistureRange[1]));
  const hasRisk = !terrain || hasFiniteValues(terrain.layers.heuristic_ignition_risk_score);
  const hasVuln =
    dataMode === 'MODE_A_SYNTHETIC' &&
    (!terrain || hasFiniteValues(terrain.layers.vulnerability_score_s01_proxy));

  const baseDesc: Record<
    string,
    { title: string; gradient?: string; labels?: [string, string]; unavailable?: boolean }
  > = {
    terrain: hasElev
      ? {
          title: showRealContext ? 'Copernicus DEM + WC 2021' : 'Elevation (Hillshaded)',
          gradient: showRealContext
            ? undefined
            : 'linear-gradient(90deg, #18262A, #223430, #34443A, #4E5448, #76726A)',
          labels: [
            `${Math.round(terrain?.elevationRange[0] ?? 1800)} m`,
            `${Math.round(terrain?.elevationRange[1] ?? 2450)} m`,
          ],
        }
      : { title: 'Elevation', unavailable: true },
    slope: hasSlope
      ? {
          title: 'Slope',
          gradient: 'linear-gradient(90deg, #141F29, #2C475C, #886C42, #C45C38)',
          labels: ['0°', `${Math.round(terrain?.slopeRange[1] ?? 27)}°`],
        }
      : { title: 'Slope', unavailable: true },
    fuel: hasFuel
      ? {
          title: 'Eff. Fuel Load',
          gradient: 'linear-gradient(90deg, #18222B, #283E34, #546A3E, #987836, #BC622E)',
          labels: ['0', `${(terrain?.fuelRange[1] ?? 2).toFixed(1)} kg/m²`],
        }
      : { title: 'Eff. Fuel Load', unavailable: true },
    moisture: !hasMoisture
      ? { title: 'Fuel Moisture', unavailable: true }
      : moistureUniformVal !== null
        ? {
            title: `Fuel Moisture: uniform ${moistureUniformVal.toFixed(0)}% (est.)`,
          }
        : {
            title: 'Fuel Moisture',
            gradient: 'linear-gradient(90deg, #AE522C, #8E763A, #34685C, #247086)',
            labels: [
              `${Math.round(terrain?.moistureRange[0] ?? 7)}%`,
              `${Math.round(terrain?.moistureRange[1] ?? 31)}%`,
            ],
          },
    risk: hasRisk
      ? {
          title: 'Heuristic Risk (Not Prob.)',
          gradient: 'linear-gradient(90deg, #162430, #2C5C58, #A8842C, #D46626, #D43A32)',
          labels: ['0 Low', '100 High'],
        }
      : { title: 'Heuristic Risk (Not Prob.)', unavailable: true },
    vulnerability: hasVuln
      ? {
          title: 'Vulnerability Proxy (S01)',
          gradient: 'linear-gradient(90deg, #14202C, #364E76, #8A5C94, #D67034, #DC3E36)',
          labels: ['0 Low', '100 High'],
        }
      : {
          title: 'Protected-Region Vulnerability',
          unavailable: true,
        },
    landcover: { title: 'ESA WorldCover Codes' },
    burnable: { title: 'Burnable Mask (1=burn, 0=masked)' },
    partition: { title: 'Traversability Partition' },
  };

  const info = baseDesc[baseLayer];

  return (
    <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1.5 font-mono text-[11px] text-text-secondary">
      {simulationOverlaysEnabled && (
        <>
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span
              className="h-3 w-3 rounded-[2px] border border-[#F0B44C] bg-[#EA6A25]"
              aria-hidden="true"
            />
            <span>Burning</span>
          </div>
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span
              className="h-3 w-3 rounded-[2px] border border-[#B94A40] bg-[#6C2824]"
              aria-hidden="true"
            />
            <span>Burned</span>
          </div>
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span
              className="h-3 w-3 rounded-[2px] border border-[#7CE2D6] bg-[#3AA99C]"
              aria-hidden="true"
            />
            <span>Suppressed</span>
          </div>
          {showPredictedFronts && (
            <>
              <div className="flex items-center gap-1.5 whitespace-nowrap">
                <span
                  className="h-3 w-3 rounded-[2px] border border-dashed border-[#F0B44C]"
                  style={{
                    backgroundImage:
                      'repeating-linear-gradient(135deg, rgba(240,180,76,0.36) 0 2px, rgba(240,180,76,0.08) 2px 4px)',
                  }}
                  aria-hidden="true"
                />
                <span>Pred. Front (+{predictionHorizonMin}m)</span>
              </div>
              <div className="flex items-center gap-1.5 whitespace-nowrap">
                <span
                  className="inline-flex h-3 w-3 items-center justify-center rounded-full border border-[#70CFC2]"
                  aria-hidden="true"
                >
                  <span className="h-1.5 w-1.5 rotate-45 bg-[#70CFC2]" />
                </span>
                <span>Interception</span>
              </div>
              <div className="flex items-center gap-1.5 whitespace-nowrap">
                <span
                  className="h-3 w-3 rounded-[2px] border border-dotted border-[#EAB1D4] bg-[#EAB1D4]/15"
                  aria-hidden="true"
                />
                <span>Spot Risk</span>
              </div>
            </>
          )}
          {policyMode === 'hcmapc' && (
            <div className="flex items-center gap-1.5 whitespace-nowrap">
              <span
                className="h-3 w-3 rounded-full border border-dashed border-[#F0B44C] bg-[#121C25]"
                aria-hidden="true"
              />
              <span>Reserve / Planned ETA</span>
            </div>
          )}
        </>
      )}
      <div className="flex items-center gap-1.5 whitespace-nowrap">
        <span
          className="h-3 w-3 rounded-[2px] border border-[#60A9D8] bg-[#1C4A70]"
          aria-hidden="true"
        />
        <span>Water (non-burnable)</span>
      </div>
      {baseLayer === 'burnable' && (
        <>
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-3 w-3 rounded-[2px] border border-[#4CC0A0] bg-[#244E38]" aria-hidden="true" />
            <span>Burnable</span>
          </div>
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-3 w-3 rounded-[2px] border border-[#5D6B7A] bg-[#3A4256]" aria-hidden="true" />
            <span>Non-burnable</span>
          </div>
        </>
      )}
      {info?.gradient && info.labels ? (
        <div className="flex items-center gap-2 2xl:border-l 2xl:border-border-subtle 2xl:pl-3 whitespace-nowrap">
          <span className="text-text-muted">{info.title}</span>
          <span className="text-text-dim tabular-nums">{info.labels[0]}</span>
          <span
            className="h-2.5 w-20 rounded-full border border-border-strong"
            style={{ background: info.gradient }}
            aria-hidden="true"
          />
          <span className="text-text-dim tabular-nums">{info.labels[1]}</span>
        </div>
      ) : info?.unavailable ? (
        <div className="flex items-center gap-1.5 2xl:border-l 2xl:border-border-subtle 2xl:pl-3 text-text-secondary whitespace-nowrap">
          <span>{info.title}:</span>
          <span className="font-mono text-text-muted" aria-label="Unavailable (not 0)">
            —
          </span>
        </div>
      ) : (
        <div className="flex items-center gap-1.5 2xl:border-l 2xl:border-border-subtle 2xl:pl-3 text-[#7DD9BE] whitespace-nowrap">
          <span>{info?.title}</span>
          {showRealContext && baseLayer === 'terrain' && info?.labels && (
            <span className="text-text-dim">({info.labels[0]}–{info.labels[1]})</span>
          )}
        </div>
      )}
    </div>
  );
}
