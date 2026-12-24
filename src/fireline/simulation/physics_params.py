"""Parameters, provenance classification, and capability assessment for Phase 4 physics.

Scientific & literature references for the reduced-order formulation:
    - Rothermel, R. C. (1972). A mathematical model for predicting fire spread in
      wildland fuels. USDA Forest Service Research Paper INT-115. (Physical basis
      for wind/slope amplification and moisture damping of reaction intensity.)
    - Noble, I. R., Bary, G. A. V., & Gill, A. M. (1980). McArthur's fire-danger
      meters expressed as equations. Australian Journal of Ecology, 5(2), 201-203.
      (Reports 1D wind-aligned head-fire slope equation F_Noble = exp(0.069 * theta_deg)
      = exp((0.069 * 180 / pi) * atan(s)) ~= exp(3.9534 * atan(s)) over McArthur's
      empirical [-10 deg, +20 deg] effective-slope range. FIRELINE instead implements
      an uncalibrated reduced-order tangent-gradient heuristic exp(3.533 * tan(theta)),
      which is NOT mathematically equivalent to Noble et al. 1980.)
    - Finney, M. A. (2002). Fire growth using minimum travel time methods.
      Canadian Journal of Forest Research, 32(8), 1420-1424. (Minimum-travel-time
      shortest-path arrival over directed graph links.)
    - Alexandridis, A., Vakalis, D., Siettos, C. I., & Bafas, G. V. (2008). A
      cellular automata model for forest fire spread prediction: The case of the
      wildfire that swept through Spetses Island in 1998. Applied Mathematics and
      Computation, 204(1), 191-201. (Factorized directional wind/slope/fuel rules.)

Honest scientific scope:
    This is a reduced-order physics-informed model. It is NOT a calibrated
    Rothermel (1972) fuel-bed implementation because surface-area-to-volume ratio,
    packing ratio, mineral content, heat of combustion, and dead/live fuel-size
    classes are not supplied by either the synthetic package or the public Ooty layers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from fireline.contracts.dataset import FirelineDataset
from fireline.contracts.provenance import ProvenanceKind
from fireline.contracts.validation import (
    DatasetValidationError,
    FindingSeverity,
    ValidationFinding,
)
from fireline.simulation.spotting import SpottingParameters


class PhysicsInputMode(str, Enum):
    """Explicit data-provenance policy for running the physics spread model."""

    STRICT_PHYSICAL_INPUTS = "strict_physical_inputs"
    EXPLICIT_ESTIMATED_SCENARIO = "explicit_estimated_scenario"
    SYNTHETIC_DEVELOPMENT = "synthetic_development"


class FrontPersistencePolicy(str, Enum):
    """Policy governing unfinished outgoing edge progress when a source cell burns out."""

    CANCEL_ON_BURNOUT = "cancel_on_burnout"
    PERSIST_PAST_BOUNDARY = "persist_past_boundary"
    PERSIST_AFTER_LAUNCH = "persist_after_launch"


class ParameterProvenanceKind(str, Enum):
    """Origin classification of numerical spread-model coefficients."""

    MEASURED = "MEASURED"
    LITERATURE_DERIVED = "LITERATURE_DERIVED"
    LITERATURE_INSPIRED_ESTIMATE = "LITERATURE_INSPIRED_ESTIMATE"
    MODEL_ASSUMPTION = "MODEL_ASSUMPTION"
    ESTIMATED = "ESTIMATED"
    SYNTHETIC_TEST = "SYNTHETIC_TEST"


@dataclass(frozen=True)
class EstimatedFuelWeatherProfile:
    """Explicitly named, uncalibrated profile for missing fuel/moisture/wind inputs.

    Used ONLY when PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO is selected.
    Never silently substituted under STRICT_PHYSICAL_INPUTS.
    """

    profile_name: str
    fuel_load_kg_m2: float | None = None
    landcover_fuel_load_kg_m2: dict[int, float] = field(default_factory=dict)
    fuel_moisture_pct: float | None = None
    wind_speed_m_s: float | None = None
    wind_direction_from_deg: float | None = None
    wind_reference_height_m: float | None = 10.0
    allow_synthetic_in_estimated: bool = False
    rationale: str = "Explicit uncalibrated scenario estimate for demonstration/testing."

    def __post_init__(self) -> None:
        if not self.profile_name or not self.profile_name.strip():
            raise ValueError("EstimatedFuelWeatherProfile.profile_name must be non-empty")
        if self.fuel_load_kg_m2 is not None and (
            not math.isfinite(self.fuel_load_kg_m2) or self.fuel_load_kg_m2 <= 0.0
        ):
            raise ValueError(f"fuel_load_kg_m2 must be finite and > 0, got {self.fuel_load_kg_m2}")
        for code, val in self.landcover_fuel_load_kg_m2.items():
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"landcover_fuel_load_kg_m2[{code}] must be finite and >= 0, got {val}"
                )
        object.__setattr__(
            self, "landcover_fuel_load_kg_m2", dict(self.landcover_fuel_load_kg_m2)
        )
        if self.fuel_moisture_pct is not None and (
            not math.isfinite(self.fuel_moisture_pct)
            or not (0.0 <= self.fuel_moisture_pct <= 100.0)
        ):
            raise ValueError(
                f"fuel_moisture_pct must be in [0, 100], got {self.fuel_moisture_pct}"
            )
        if self.wind_speed_m_s is not None and (
            not math.isfinite(self.wind_speed_m_s) or self.wind_speed_m_s < 0.0
        ):
            raise ValueError(f"wind_speed_m_s must be finite and >= 0, got {self.wind_speed_m_s}")
        if self.wind_direction_from_deg is not None and (
            not math.isfinite(self.wind_direction_from_deg)
            or not (0.0 <= self.wind_direction_from_deg <= 360.0)
        ):
            raise ValueError(
                f"wind_direction_from_deg must be in [0, 360], got {self.wind_direction_from_deg}"
            )
        if self.wind_reference_height_m is not None and (
            not math.isfinite(self.wind_reference_height_m)
            or self.wind_reference_height_m <= 0.0
        ):
            raise ValueError(
                f"wind_reference_height_m must be finite and > 0, got {self.wind_reference_height_m}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "fuel_load_kg_m2": self.fuel_load_kg_m2,
            "landcover_fuel_load_kg_m2": {
                str(k): v for k, v in sorted(self.landcover_fuel_load_kg_m2.items())
            },
            "fuel_moisture_pct": self.fuel_moisture_pct,
            "wind_speed_m_s": self.wind_speed_m_s,
            "wind_direction_from_deg": self.wind_direction_from_deg,
            "wind_reference_height_m": self.wind_reference_height_m,
            "allow_synthetic_in_estimated": self.allow_synthetic_in_estimated,
            "rationale": self.rationale,
        }


PARAMETER_PROVENANCE_CATALOG: dict[str, dict[str, Any]] = {
    "base_ros_m_per_min": {
        "default_value": 4.0,
        "units": "m/min",
        "valid_range": "(0.0, 50.0]",
        "scientific_role": "Baseline flat-terrain, zero-wind rate of spread at reference fuel and dry moisture.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Order-of-magnitude grass/shrub reference ROS (~0.067 m/s = 4 m/min) for 100 m cells; "
            "NOT calibrated to Rothermel (1972) Nilgiris fuel-bed measurements."
        ),
    },
    "max_ros_m_per_min": {
        "default_value": 60.0,
        "units": "m/min",
        "valid_range": "[base_ros_m_per_min, 200.0]",
        "scientific_role": "Upper numerical guardrail preventing explosive exponential blow-up.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Numerical stability cap (1.0 m/s upper bound across extreme wind+slope).",
    },
    "min_effective_ros_m_per_min": {
        "default_value": 1e-4,
        "units": "m/min",
        "valid_range": "(0.0, 1.0]",
        "scientific_role": "Lower non-zero ROS floor for positive-ROS travel-time finite division.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Numerical stability floor preventing inf travel times on faint positive links.",
    },
    "wind_coeff_downwind_s_per_m": {
        "default_value": 0.18,
        "units": "s/m",
        "valid_range": "[0.0, 1.0]",
        "scientific_role": "Exponential wind amplification coefficient along cos_align > 0 against 10 m wind.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Inspired by Alexandridis et al. (2008) & McArthur exponential 10 m wind scaling "
            "(~3.0x at 6 m/s); NOT a Rothermel midflame wind power-law coefficient."
        ),
    },
    "wind_coeff_upwind_s_per_m": {
        "default_value": 0.08,
        "units": "s/m",
        "valid_range": "[0.0, 1.0]",
        "scientific_role": "Exponential backing-fire attenuation coefficient along cos_align < 0.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": (
            "Reduced-order asymmetric damping keeping backing spread slower than flanking/heading."
        ),
    },
    "max_effective_wind_m_s": {
        "default_value": 25.0,
        "units": "m/s",
        "valid_range": "(0.0, 60.0]",
        "scientific_role": "Effective wind-speed ceiling applied inside exponential wind factor.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Numerical domain bound mirroring physical high-wind plateau (~90 km/h).",
    },
    "wind_factor_bounds": {
        "default_value": [0.15, 8.0],
        "units": "dimensionless",
        "valid_range": "0 < lo <= 1 <= hi",
        "scientific_role": "Multiplicative bounds clipping F_wind.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Stability clamp keeping exponential wind multiplier bounded and finite.",
    },
    "expected_wind_reference_height_m": {
        "default_value": 10.0,
        "units": "m",
        "valid_range": "(0.0, 100.0]",
        "scientific_role": "Reference anemometer/reanalysis height for which wind coefficients are parameterized.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Matches WMO/ECMWF ERA5-Land 10 m regional wind components (u10, v10).",
    },
    "wind_adjustment_factor": {
        "default_value": None,
        "units": "dimensionless",
        "valid_range": "None or (0.0, 1.0]",
        "scientific_role": "Optional explicit scalar reducing open/10 m wind before evaluating wind factor.",
        "provenance_category": ParameterProvenanceKind.ESTIMATED.value,
        "classification": "estimated scenario parameter (opt-in)",
        "source_or_justification": (
            "Defaults to None (WAF=1.0, direct 10 m regional parameterization). Never silently invented; "
            "requires explicit user/scenario provenance when non-None."
        ),
    },
    "wind_adjustment_provenance": {
        "default_value": "none (reduced-order coefficients parameterized directly for 10 m regional wind; NOT midflame Rothermel)",
        "units": "text",
        "valid_range": "non-empty string",
        "scientific_role": "Audit trail describing whether/why wind_adjustment_factor was applied.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Required provenance metadata preventing silent midflame-wind claims.",
    },
    "slope_coeff_uphill": {
        "default_value": 3.533,
        "units": "dimensionless (per unit m/m directional gradient s = tan(theta))",
        "valid_range": "[0.0, 10.0]",
        "scientific_role": "Uncalibrated exponential upslope factor in directional tangent-gradient space.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate (uncalibrated reduced-order heuristic)",
        "source_or_justification": (
            "Implemented equation is clip(exp(3.533 * s_eff), 0.25, 6.0) for directional gradient "
            "s = (elev_B - elev_A) / L_AB = tan(theta) >= 0. This is NOT a mathematical transformation "
            "of Noble, Bary & Gill (1980) Eq. 7 exp(0.069 * theta_deg): the exact gradient-space form "
            "of Noble et al. is exp(0.069 * (180/pi) * atan(s)) ~= exp(3.9534 * atan(s)) (small-angle "
            "derivative 3.9534), formulated originally for 1D wind-aligned head-fire effective slope "
            "over [-10 deg, +20 deg]. Instead, 3.533 is an uncalibrated reduced-order secant heuristic "
            "chosen below 3.9534 to moderate tan(theta) > theta convexity across 0-25 deg slopes "
            "(1.362x at 5 deg, 1.864x at 10 deg, 2.577x at 15 deg, 3.618x at 20 deg, clipping at 6.0x "
            "above 26.89 deg) and is bracketed by sensitivity sweeps [2.0, 5.0]."
        ),
    },
    "slope_coeff_downhill": {
        "default_value": 1.20,
        "units": "dimensionless (per unit m/m directional gradient s = tan(theta))",
        "valid_range": "[0.0, 10.0]",
        "scientific_role": "Exponential downslope moderation factor on negative gradients.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Gentle backing/downslope attenuation inspired by Alexandridis et al. (2008) & McArthur "
            "asymmetry (~0.62x at -22 deg); not calibrated from local plot burns."
        ),
    },
    "max_abs_directional_slope": {
        "default_value": 1.732,
        "units": "m/m (tan(theta))",
        "valid_range": "(0.0, 5.0]",
        "scientific_role": "Absolute directional slope gradient clamp (~tan(60 deg)).",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Numerical stability clamp on cliff-like DEM steps.",
    },
    "slope_factor_bounds": {
        "default_value": [0.25, 6.0],
        "units": "dimensionless",
        "valid_range": "0 < lo <= 1 <= hi",
        "scientific_role": "Multiplicative bounds clipping F_slope.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Stability clamp keeping exponential terrain factor bounded.",
    },
    "reference_fuel_load_kg_m2": {
        "default_value": 1.0,
        "units": "kg/m^2",
        "valid_range": "(0.0, 20.0]",
        "scientific_role": "Normalizing denominator where F_fuel = 1.0.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Unit normalization reference matching 1.0 kg/m^2 nominal fuel loading.",
    },
    "fuel_load_exponent": {
        "default_value": 0.50,
        "units": "dimensionless",
        "valid_range": "[0.0, 2.0]",
        "scientific_role": "Sublinear power-law exponent on normalized available fuel load.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Square-root scaling capturing diminishing ROS returns at heavy fuel loadings; "
            "replaces unobservable Rothermel packing/SAV physics."
        ),
    },
    "fuel_load_multiplier": {
        "default_value": 1.0,
        "units": "dimensionless",
        "valid_range": "(0.0, 10.0]",
        "scientific_role": "Scenario/sensitivity scaling multiplier on target-cell fuel load.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Neutral default (1.0) varied explicitly in Phase 4 sensitivity runs.",
    },
    "max_fuel_factor": {
        "default_value": 2.5,
        "units": "dimensionless",
        "valid_range": "[1.0, 10.0]",
        "scientific_role": "Upper bound on F_fuel.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Stability cap preventing unbounded ROS on extreme synthetic fuel densities.",
    },
    "moisture_extinction_pct": {
        "default_value": 40.0,
        "units": "% (percent dry-weight moisture)",
        "valid_range": "(0.0, 100.0]",
        "scientific_role": "Threshold above which F_moisture = 0 and spread ceases.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Representative live/dead-mixed wildland extinction threshold (~30-45% in Rothermel/Albini); "
            "synthetic dev forest moisture reaches ~32-38%. NOT field-measured Nilgiris moisture of extinction."
        ),
    },
    "moisture_exponent": {
        "default_value": 1.50,
        "units": "dimensionless",
        "valid_range": "(0.0, 5.0]",
        "scientific_role": "Curvature exponent on (1 - M / M_ext) moisture damping curve.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Convex polynomial damping curve analogous to Rothermel (1972) Eq. 29 moisture damping shape."
        ),
    },
    "landcover_class_multipliers": {
        "default_value": {},
        "units": "dimensionless",
        "valid_range": ">= 0.0 per ESA class code",
        "scientific_role": "Optional explicit per-WorldCover class ROS multiplier (empty => 1.0 everywhere).",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Empty neutral default; never invents unverified Nilgiris vegetation modifiers.",
    },
    "allow_substep_chaining": {
        "default_value": True,
        "units": "boolean",
        "valid_range": "{True, False}",
        "scientific_role": "Permits multi-cell arrivals within one 10-min interval when travel time < remaining interval.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Required so fast spread (>10 m/min) is not artificially capped at 1 cell / 10 min.",
    },
    "front_persistence_policy": {
        "default_value": FrontPersistencePolicy.PERSIST_PAST_BOUNDARY.value,
        "units": "enum",
        "valid_range": "{cancel_on_burnout, persist_past_boundary, persist_after_launch}",
        "scientific_role": "Governs whether an advancing link continues into neighbour B after cell A burns out.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": (
            "Decouples coarse 100 m cell burnout time from sub-grid fire-front continuity: links having "
            "crossed the cell boundary (p >= front_persistence_min_progress) persist into unburned fuel."
        ),
    },
    "front_persistence_min_progress": {
        "default_value": 0.50,
        "units": "dimensionless fraction of link distance",
        "valid_range": "(0.0, 1.0)",
        "scientific_role": "Minimum fractional link progress needed to survive source burnout under PERSIST_PAST_BOUNDARY.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Geometric cell-midpoint boundary (0.50 * L_d from cell A centre to A|B interface).",
    },
    "enable_spotting": {
        "default_value": False,
        "units": "boolean",
        "valid_range": "{False, True}",
        "scientific_role": "Toggles four-stage firebrand spotting separately from direct Moore-8 surface spread.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Disabled by default so Phase 2 surface-only baseline behavior stays strictly unchanged.",
    },
    "spotting_params": {
        "default_value": "SpottingParameters()",
        "units": "structured parameter bundle",
        "valid_range": "SpottingParameters",
        "scientific_role": (
            "Albini/NWCG PMS 437 & Schroeder-inspired reduced-order firebrand generation, "
            "wind-vector transport, water-crossing viability, and receiving-fuel ignition constants."
        ),
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": (
            "Explicit reduced-order approximation where stand height, species, DBH, and firebrand "
            "geometry are unavailable; parameterized for sensitivity analysis."
        ),
    },
    "parameter_provenance": {
        "default_value": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "units": "enum",
        "valid_range": "ParameterProvenanceKind",
        "scientific_role": "Aggregate origin classification of parameter set.",
        "provenance_category": ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE.value,
        "classification": "literature-inspired estimate",
        "source_or_justification": "Reflects uncalibrated reduced-order literature-inspired default set.",
    },
    "calibration_status": {
        "default_value": "UNCALIBRATED_REDUCED_ORDER_PHYSICS_INFORMED",
        "units": "text",
        "valid_range": "non-empty string",
        "scientific_role": "Explicit declaration that parameters are not calibrated to historical wildfire perimeters.",
        "provenance_category": ParameterProvenanceKind.MODEL_ASSUMPTION.value,
        "classification": "model assumption",
        "source_or_justification": "Scientific transparency tag required by Ooty Hacks evaluation rubric.",
    },
}


@dataclass(frozen=True)
class PhysicsSpreadParameters:
    """Configurable coefficients and bounds for the reduced-order directional ROS model.

    Directional spread rate (m/min) from burning cell A to burnable neighbour B:
        ROS(A -> B) = base_ros_m_per_min
                      * F_wind(u_adj, theta_wind, dir_AB)
                      * F_slope(slope_AB)
                      * F_fuel(fuel_load_B)
                      * F_moisture(fuel_moisture_B)
                      * F_class(landcover_B)

    Bounded within [min_effective_ros_m_per_min, max_ros_m_per_min] when > 0.

    Note on wind height:
        Unless an explicit `wind_adjustment_factor` is configured, wind coefficients
        are parameterized directly against 10 m regional wind forcing (e.g. ERA5-Land
        u10/v10), NOT sheltered midflame wind in a calibrated Rothermel (1972) fuel bed.
    """

    base_ros_m_per_min: float = 4.0
    max_ros_m_per_min: float = 60.0
    min_effective_ros_m_per_min: float = 1e-4

    # Wind response: exp(u_eff * (k_down * max(0, cos) - k_up * max(0, -cos)))
    wind_coeff_downwind_s_per_m: float = 0.18
    wind_coeff_upwind_s_per_m: float = 0.08
    max_effective_wind_m_s: float = 25.0
    wind_factor_bounds: tuple[float, float] = (0.15, 8.0)
    expected_wind_reference_height_m: float = 10.0
    wind_adjustment_factor: float | None = None
    wind_adjustment_provenance: str = (
        "none (reduced-order coefficients parameterized directly for 10 m regional wind; "
        "NOT midflame Rothermel)"
    )

    # Slope response: exp(c_up * max(0, s_AB) - c_down * max(0, -s_AB)) for s_AB = tan(theta)
    # Uncalibrated reduced-order tangent-gradient heuristic (NOT equivalent to Noble et al. 1980 exp(0.069*deg)).
    slope_coeff_uphill: float = 3.533
    slope_coeff_downhill: float = 1.20
    max_abs_directional_slope: float = 1.732  # tan(60 deg)
    slope_factor_bounds: tuple[float, float] = (0.25, 6.0)

    # Fuel-load response: min(max_fuel_factor, (w_eff / w_ref) ** p)
    reference_fuel_load_kg_m2: float = 1.0
    fuel_load_exponent: float = 0.50
    fuel_load_multiplier: float = 1.0
    max_fuel_factor: float = 2.5

    # Fuel-moisture damping: (1 - m / m_ext) ** q for m < m_ext, else 0
    moisture_extinction_pct: float = 40.0
    moisture_exponent: float = 1.50

    # Optional separate landcover class multiplier (default empty => 1.0 everywhere)
    landcover_class_multipliers: dict[int, float] = field(default_factory=dict)

    # Solver control & provenance
    allow_substep_chaining: bool = True
    front_persistence_policy: FrontPersistencePolicy = FrontPersistencePolicy.PERSIST_PAST_BOUNDARY
    front_persistence_min_progress: float = 0.50
    enable_spotting: bool = False
    spotting_params: SpottingParameters = field(default_factory=SpottingParameters)
    parameter_provenance: ParameterProvenanceKind = ParameterProvenanceKind.LITERATURE_INSPIRED_ESTIMATE
    calibration_status: str = "UNCALIBRATED_REDUCED_ORDER_PHYSICS_INFORMED"

    def __post_init__(self) -> None:
        checks = [
            ("base_ros_m_per_min", self.base_ros_m_per_min, 0.0, 50.0, False),
            ("max_ros_m_per_min", self.max_ros_m_per_min, self.base_ros_m_per_min, 200.0, True),
            ("min_effective_ros_m_per_min", self.min_effective_ros_m_per_min, 0.0, 1.0, False),
            ("wind_coeff_downwind_s_per_m", self.wind_coeff_downwind_s_per_m, 0.0, 1.0, True),
            ("wind_coeff_upwind_s_per_m", self.wind_coeff_upwind_s_per_m, 0.0, 1.0, True),
            ("max_effective_wind_m_s", self.max_effective_wind_m_s, 0.0, 60.0, False),
            ("expected_wind_reference_height_m", self.expected_wind_reference_height_m, 0.0, 100.0, False),
            ("slope_coeff_uphill", self.slope_coeff_uphill, 0.0, 10.0, True),
            ("slope_coeff_downhill", self.slope_coeff_downhill, 0.0, 10.0, True),
            ("max_abs_directional_slope", self.max_abs_directional_slope, 0.0, 5.0, False),
            ("reference_fuel_load_kg_m2", self.reference_fuel_load_kg_m2, 0.0, 20.0, False),
            ("fuel_load_exponent", self.fuel_load_exponent, 0.0, 2.0, True),
            ("fuel_load_multiplier", self.fuel_load_multiplier, 0.0, 10.0, False),
            ("max_fuel_factor", self.max_fuel_factor, 1.0, 10.0, True),
            ("moisture_extinction_pct", self.moisture_extinction_pct, 0.0, 100.0, False),
            ("moisture_exponent", self.moisture_exponent, 0.0, 5.0, False),
            ("front_persistence_min_progress", self.front_persistence_min_progress, 0.0, 1.0, False),
        ]
        for name, val, lo, hi, allow_lo_eq in checks:
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
            if allow_lo_eq:
                if not (lo <= val <= hi):
                    raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
            else:
                if not (lo < val <= hi):
                    raise ValueError(f"{name} must be in ({lo}, {hi}], got {val}")

        if self.front_persistence_min_progress >= 1.0:
            raise ValueError(
                f"front_persistence_min_progress must be strictly in (0, 1), got {self.front_persistence_min_progress}"
            )

        if self.wind_adjustment_factor is not None:
            waf = float(self.wind_adjustment_factor)
            if not math.isfinite(waf) or not (0.0 < waf <= 1.0):
                raise ValueError(
                    f"wind_adjustment_factor must be finite and in (0, 1], got {self.wind_adjustment_factor}"
                )
        if not self.wind_adjustment_provenance or not self.wind_adjustment_provenance.strip():
            raise ValueError("wind_adjustment_provenance must be a non-empty string")

        for bname, bpair in (
            ("wind_factor_bounds", self.wind_factor_bounds),
            ("slope_factor_bounds", self.slope_factor_bounds),
        ):
            if len(bpair) != 2:
                raise ValueError(f"{bname} must be a 2-tuple (min, max)")
            blo, bhi = bpair
            if not (math.isfinite(blo) and math.isfinite(bhi) and 0.0 < blo <= 1.0 <= bhi):
                raise ValueError(f"{bname} must satisfy 0 < lo <= 1 <= hi, got {bpair}")

        for code, mult in self.landcover_class_multipliers.items():
            if not math.isfinite(mult) or mult < 0.0:
                raise ValueError(
                    f"landcover_class_multipliers[{code}] must be finite and >= 0, got {mult}"
                )
        object.__setattr__(
            self, "landcover_class_multipliers", dict(self.landcover_class_multipliers)
        )
        if not isinstance(self.front_persistence_policy, FrontPersistencePolicy):
            raise TypeError("front_persistence_policy must be a FrontPersistencePolicy")
        if not isinstance(self.parameter_provenance, ParameterProvenanceKind):
            raise TypeError("parameter_provenance must be a ParameterProvenanceKind")
        if not isinstance(self.enable_spotting, bool):
            raise TypeError("enable_spotting must be a bool")
        if not isinstance(self.spotting_params, SpottingParameters):
            raise TypeError("spotting_params must be a SpottingParameters instance")

    def uncertainty_ranges(self) -> dict[str, tuple[float, float]]:
        """Documented nominal exploration ranges for key uncalibrated parameters."""
        return {
            "base_ros_m_per_min": (2.0, 8.0),
            "wind_coeff_downwind_s_per_m": (0.10, 0.30),
            "slope_coeff_uphill": (2.0, 5.0),
            "fuel_load_multiplier": (0.7, 1.3),
            "moisture_extinction_pct": (30.0, 50.0),
        }

    def parameter_audit_table(self) -> list[dict[str, Any]]:
        """Return full parameter provenance audit table including current runtime values."""
        cur = self.to_dict()
        rows: list[dict[str, Any]] = []
        for pname, meta in PARAMETER_PROVENANCE_CATALOG.items():
            rows.append(
                {
                    "parameter": pname,
                    "current_value": cur.get(pname),
                    "default_value": meta["default_value"],
                    "units": meta["units"],
                    "valid_range": meta["valid_range"],
                    "scientific_role": meta["scientific_role"],
                    "provenance_category": meta["provenance_category"],
                    "classification": meta["classification"],
                    "source_or_justification": meta["source_or_justification"],
                }
            )
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_ros_m_per_min": self.base_ros_m_per_min,
            "max_ros_m_per_min": self.max_ros_m_per_min,
            "min_effective_ros_m_per_min": self.min_effective_ros_m_per_min,
            "wind_coeff_downwind_s_per_m": self.wind_coeff_downwind_s_per_m,
            "wind_coeff_upwind_s_per_m": self.wind_coeff_upwind_s_per_m,
            "max_effective_wind_m_s": self.max_effective_wind_m_s,
            "wind_factor_bounds": list(self.wind_factor_bounds),
            "expected_wind_reference_height_m": self.expected_wind_reference_height_m,
            "wind_adjustment_factor": self.wind_adjustment_factor,
            "wind_adjustment_provenance": self.wind_adjustment_provenance,
            "slope_coeff_uphill": self.slope_coeff_uphill,
            "slope_coeff_downhill": self.slope_coeff_downhill,
            "max_abs_directional_slope": self.max_abs_directional_slope,
            "slope_factor_bounds": list(self.slope_factor_bounds),
            "reference_fuel_load_kg_m2": self.reference_fuel_load_kg_m2,
            "fuel_load_exponent": self.fuel_load_exponent,
            "fuel_load_multiplier": self.fuel_load_multiplier,
            "max_fuel_factor": self.max_fuel_factor,
            "moisture_extinction_pct": self.moisture_extinction_pct,
            "moisture_exponent": self.moisture_exponent,
            "landcover_class_multipliers": {
                str(k): v for k, v in sorted(self.landcover_class_multipliers.items())
            },
            "allow_substep_chaining": self.allow_substep_chaining,
            "front_persistence_policy": self.front_persistence_policy.value,
            "front_persistence_min_progress": self.front_persistence_min_progress,
            "enable_spotting": self.enable_spotting,
            "spotting_params": self.spotting_params.to_dict(),
            "parameter_provenance": self.parameter_provenance.value,
            "calibration_status": self.calibration_status,
        }


@dataclass(frozen=True)
class SimulationCapabilityReport:
    """Explicit pre-simulation audit separating measured, derived, and estimated inputs."""

    input_mode: PhysicsInputMode
    dataset_name: str
    dataset_status: str
    spatial_resolution_m: float
    temporal_resolution_min: int
    model_formulation: str
    calibration_status: str
    available_layers: tuple[str, ...]
    missing_layers: tuple[str, ...]
    measured_inputs: dict[str, str]
    derived_inputs: dict[str, str]
    estimated_or_synthetic_inputs: dict[str, str]
    applied_estimated_profile: dict[str, Any] | None = None
    applied_scenario_overrides: dict[str, Any] = field(default_factory=dict)
    wind_height_metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_mode": self.input_mode.value,
            "dataset_name": self.dataset_name,
            "dataset_status": self.dataset_status,
            "spatial_resolution_m": self.spatial_resolution_m,
            "temporal_resolution_min": self.temporal_resolution_min,
            "model_formulation": self.model_formulation,
            "calibration_status": self.calibration_status,
            "available_layers": list(self.available_layers),
            "missing_layers": list(self.missing_layers),
            "measured_inputs": dict(self.measured_inputs),
            "derived_inputs": dict(self.derived_inputs),
            "estimated_or_synthetic_inputs": dict(self.estimated_or_synthetic_inputs),
            "applied_estimated_profile": self.applied_estimated_profile,
            "applied_scenario_overrides": dict(self.applied_scenario_overrides),
            "wind_height_metadata": dict(self.wind_height_metadata),
            "diagnostics": list(self.diagnostics),
        }


def assess_physics_capabilities(
    dataset: FirelineDataset,
    params: PhysicsSpreadParameters,
    input_mode: PhysicsInputMode,
    estimated_profile: EstimatedFuelWeatherProfile | None = None,
    *,
    scenario_overrides: dict[str, Any] | None = None,
    fuel_moisture_multiplier: float = 1.0,
) -> SimulationCapabilityReport:
    """Audit dataset layers & weather against PhysicsInputMode without silent fallbacks."""
    measured: dict[str, str] = {}
    derived: dict[str, str] = {}
    est_or_syn: dict[str, str] = {}
    diagnostics: list[str] = []

    relevant_layers = (
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "landcover_code",
        "burnable_mask",
        "fuel_load_kg_m2",
        "fuel_moisture_pct",
    )
    available: list[str] = []
    missing: list[str] = []

    def _classify(key: str, kind: ProvenanceKind, desc: str) -> None:
        if kind == ProvenanceKind.MEASURED:
            measured[key] = desc
        elif kind == ProvenanceKind.DERIVED:
            derived[key] = desc
        else:
            est_or_syn[key] = f"{kind.value}: {desc}"

    for lname in relevant_layers:
        layer = dataset.get_layer(lname)
        if layer is None:
            missing.append(lname)
        else:
            available.append(lname)
            _classify(lname, layer.provenance.kind, layer.provenance.source_name)

    if dataset.weather is not None:
        w_prov = dataset.weather.provenance
        w_kind = w_prov.kind if w_prov is not None else ProvenanceKind.UNKNOWN
        w_desc = w_prov.source_name if w_prov is not None else "weather_series"
        _classify("weather", w_kind, w_desc)
    else:
        missing.append("weather")

    est_or_syn["spread_parameters"] = (
        f"{params.parameter_provenance.value}: {params.calibration_status}"
    )

    # Core structural layers always required on the grid.
    if dataset.elevation_m is None:
        raise DatasetValidationError(
            "Physics propagation requires 'elevation_m' layer.",
            findings=(
                ValidationFinding(
                    code="MISSING_PHYSICAL_INPUT",
                    severity=FindingSeverity.ERROR,
                    component="physics_capabilities",
                    message="Required layer 'elevation_m' is absent.",
                ),
            ),
        )
    if dataset.burnable_mask is None:
        raise DatasetValidationError(
            "Physics propagation requires 'burnable_mask' layer.",
            findings=(
                ValidationFinding(
                    code="MISSING_PHYSICAL_INPUT",
                    severity=FindingSeverity.ERROR,
                    component="physics_capabilities",
                    message="Required layer 'burnable_mask' is absent.",
                ),
            ),
        )

    # Check mode-specific provenance & missing-input rules.
    required_for_physics = ("elevation_m", "burnable_mask", "fuel_load_kg_m2", "fuel_moisture_pct")
    if input_mode == PhysicsInputMode.STRICT_PHYSICAL_INPUTS:
        missing_req = [n for n in required_for_physics if dataset.get_layer(n) is None]
        if dataset.weather is None:
            missing_req.append("weather")
        if missing_req:
            raise DatasetValidationError(
                f"STRICT_PHYSICAL_INPUTS rejected run due to missing physical input(s): {missing_req}.",
                findings=(
                    ValidationFinding(
                        code="MISSING_PHYSICAL_INPUT",
                        severity=FindingSeverity.ERROR,
                        component="physics_capabilities",
                        message=(
                            f"Missing required physical input(s): {missing_req}. "
                            "Strict mode refuses silent estimated or synthetic fallback."
                        ),
                        details={"missing_inputs": missing_req},
                    ),
                ),
            )
        syn_items = [
            n
            for n in required_for_physics
            if (lyr := dataset.get_layer(n)) is not None and lyr.provenance.is_synthetic
        ]
        if (
            dataset.weather is not None
            and dataset.weather.provenance is not None
            and dataset.weather.provenance.is_synthetic
        ):
            syn_items.append("weather")
        if syn_items:
            raise DatasetValidationError(
                f"STRICT_PHYSICAL_INPUTS rejected synthetic input(s): {syn_items}.",
                findings=(
                    ValidationFinding(
                        code="SYNTHETIC_INPUT_IN_STRICT_MODE",
                        severity=FindingSeverity.ERROR,
                        component="physics_capabilities",
                        message=(
                            f"Input(s) {syn_items} carry SYNTHETIC provenance, forbidden under "
                            "STRICT_PHYSICAL_INPUTS."
                        ),
                        details={"synthetic_inputs": syn_items},
                    ),
                ),
            )

    elif input_mode == PhysicsInputMode.EXPLICIT_ESTIMATED_SCENARIO:
        allow_syn = bool(estimated_profile and estimated_profile.allow_synthetic_in_estimated)
        if not allow_syn:
            syn_items = [
                n
                for n in ("elevation_m", "burnable_mask", "fuel_load_kg_m2", "fuel_moisture_pct")
                if (lyr := dataset.get_layer(n)) is not None and lyr.provenance.is_synthetic
            ]
            if (
                dataset.weather is not None
                and dataset.weather.provenance is not None
                and dataset.weather.provenance.is_synthetic
            ):
                syn_items.append("weather")
            if syn_items:
                raise DatasetValidationError(
                    f"EXPLICIT_ESTIMATED_SCENARIO refused synthetic input(s) {syn_items} "
                    "unless estimated_profile.allow_synthetic_in_estimated=True.",
                    findings=(
                        ValidationFinding(
                            code="SYNTHETIC_INPUT_NOT_ALLOWED",
                            severity=FindingSeverity.ERROR,
                            component="physics_capabilities",
                            message=f"Synthetic input(s) {syn_items} require explicit opt-in.",
                        ),
                    ),
                )

        # Every missing required layer/weather must be explicitly supplied by estimated_profile.
        missing_est: list[str] = []
        if dataset.fuel_load_kg_m2 is None:
            has_profile_fuel = estimated_profile is not None and (
                estimated_profile.fuel_load_kg_m2 is not None
                or bool(estimated_profile.landcover_fuel_load_kg_m2)
            )
            if not has_profile_fuel:
                missing_est.append("fuel_load_kg_m2")
            else:
                est_or_syn["fuel_load_kg_m2"] = (
                    f"ESTIMATED via profile '{estimated_profile.profile_name}'"
                )
        if dataset.fuel_moisture_pct is None:
            if estimated_profile is None or estimated_profile.fuel_moisture_pct is None:
                missing_est.append("fuel_moisture_pct")
            else:
                est_or_syn["fuel_moisture_pct"] = (
                    f"ESTIMATED via profile '{estimated_profile.profile_name}' "
                    f"({estimated_profile.fuel_moisture_pct}%)"
                )
        if dataset.weather is None:
            if (
                estimated_profile is None
                or estimated_profile.wind_speed_m_s is None
                or estimated_profile.wind_direction_from_deg is None
            ):
                missing_est.append("weather(wind_speed_m_s, wind_direction_from_deg)")
            else:
                est_or_syn["weather"] = (
                    f"ESTIMATED via profile '{estimated_profile.profile_name}' "
                    f"({estimated_profile.wind_speed_m_s} m/s FROM "
                    f"{estimated_profile.wind_direction_from_deg} deg)"
                )
        if missing_est:
            raise DatasetValidationError(
                f"EXPLICIT_ESTIMATED_SCENARIO missing explicit profile values for: {missing_est}.",
                findings=(
                    ValidationFinding(
                        code="MISSING_ESTIMATED_INPUT",
                        severity=FindingSeverity.ERROR,
                        component="physics_capabilities",
                        message=(
                            f"Missing dataset inputs {missing_est} are not provided in "
                            "estimated_profile. No silent defaults applied."
                        ),
                        details={"missing_estimated": missing_est},
                    ),
                ),
            )
        diagnostics.append(
            f"Running EXPLICIT_ESTIMATED_SCENARIO ({estimated_profile.profile_name if estimated_profile else 'dataset'}): outputs are uncalibrated scenario estimates."
        )

    elif input_mode == PhysicsInputMode.SYNTHETIC_DEVELOPMENT:
        missing_syn = [n for n in ("fuel_load_kg_m2", "fuel_moisture_pct") if dataset.get_layer(n) is None]
        if dataset.weather is None and (
            estimated_profile is None
            or estimated_profile.wind_speed_m_s is None
            or estimated_profile.wind_direction_from_deg is None
        ):
            missing_syn.append("weather")
        if missing_syn:
            raise DatasetValidationError(
                f"SYNTHETIC_DEVELOPMENT dataset missing required input(s): {missing_syn}.",
                findings=(
                    ValidationFinding(
                        code="MISSING_PHYSICAL_INPUT",
                        severity=FindingSeverity.ERROR,
                        component="physics_capabilities",
                        message=f"Missing required input(s): {missing_syn}.",
                    ),
                ),
            )
        diagnostics.append(
            "Running SYNTHETIC_DEVELOPMENT mode: outputs reflect synthetic/test data only, not real-world validation."
        )

    applied_overrides: dict[str, Any] = dict(scenario_overrides or {})
    if abs(float(fuel_moisture_multiplier) - 1.0) > 1e-12:
        applied_overrides.setdefault("effective_fuel_moisture_multiplier", float(fuel_moisture_multiplier))
        measured.pop("fuel_moisture_pct", None)
        derived.pop("fuel_moisture_pct", None)
        moist_layer = dataset.fuel_moisture_pct
        base_moist_src = (
            f"{moist_layer.provenance.kind.value}:{moist_layer.provenance.source_name}"
            if moist_layer is not None
            else (
                f"ESTIMATED_PROFILE:{estimated_profile.profile_name}"
                if estimated_profile is not None
                else "missing"
            )
        )
        est_or_syn["fuel_moisture_pct"] = (
            f"ESTIMATED scenario override (x{float(fuel_moisture_multiplier):.4g} on {base_moist_src})"
        )
        diagnostics.append(
            f"SCENARIO_OVERRIDE_APPLIED: fuel_moisture_multiplier={float(fuel_moisture_multiplier):.4g} applied in-memory without mutating source layer."
        )

    # Audit wind measurement / reference height semantics.
    if dataset.weather is not None:
        src_wind_h: float | None = dataset.weather.wind_reference_height_m
        src_wind_sem = dataset.weather.wind_height_semantics
    elif estimated_profile is not None and estimated_profile.wind_speed_m_s is not None:
        src_wind_h = estimated_profile.wind_reference_height_m
        src_wind_sem = (
            f"{src_wind_h:g}m_estimated_profile:{estimated_profile.profile_name}"
            if src_wind_h is not None
            else f"unspecified_estimated_profile:{estimated_profile.profile_name}"
        )
    else:
        src_wind_h = None
        src_wind_sem = "unavailable"

    wind_height_meta: dict[str, Any] = {
        "source_reference_height_m": src_wind_h,
        "source_height_semantics": src_wind_sem,
        "expected_model_reference_height_m": params.expected_wind_reference_height_m,
        "wind_adjustment_factor": params.wind_adjustment_factor,
        "wind_adjustment_provenance": params.wind_adjustment_provenance,
        "midflame_calibrated": False,
        "wind_parameterization": (
            "explicit_wind_adjustment_factor_applied"
            if params.wind_adjustment_factor is not None
            else "10m_regional_wind_direct_parameterization"
        ),
    }
    if src_wind_h is None and dataset.weather is not None:
        diagnostics.append(
            "WIND_HEIGHT_UNSPECIFIED: source WeatherSeries does not specify measurement height; "
            f"treating wind speed as {params.expected_wind_reference_height_m:g} m forcing under "
            "uncalibrated reduced-order assumption (NOT midflame Rothermel)."
        )
    elif (
        src_wind_h is not None
        and abs(src_wind_h - params.expected_wind_reference_height_m) > 1e-6
        and params.wind_adjustment_factor is None
    ):
        diagnostics.append(
            f"WIND_HEIGHT_MISMATCH: source wind height is {src_wind_h:g} m while model expects "
            f"{params.expected_wind_reference_height_m:g} m and no wind_adjustment_factor is set."
        )

    return SimulationCapabilityReport(
        input_mode=input_mode,
        dataset_name=dataset.dataset_name,
        dataset_status=dataset.dataset_status,
        spatial_resolution_m=dataset.grid.cell_size_m,
        temporal_resolution_min=dataset.grid.step_minutes,
        model_formulation=(
            "Reduced-order factorized directional ROS + "
            "8-neighbour time-dependent minimum-travel-time approximation"
        ),
        calibration_status=params.calibration_status,
        available_layers=tuple(available),
        missing_layers=tuple(missing),
        measured_inputs=measured,
        derived_inputs=derived,
        estimated_or_synthetic_inputs=est_or_syn,
        applied_estimated_profile=estimated_profile.to_dict() if estimated_profile else None,
        applied_scenario_overrides=applied_overrides,
        wind_height_metadata=wind_height_meta,
        diagnostics=tuple(diagnostics),
    )
