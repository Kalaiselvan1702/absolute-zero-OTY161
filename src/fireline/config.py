"""Canonical configuration constants and loader options for FIRELINE."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from fireline.contracts.scenarios import IgnitionPolicy

GRID_ROWS: int = 64
GRID_COLS: int = 64
CELL_SIZE_M: float = 100.0
STEP_MINUTES: int = 10
DEFAULT_HORIZON_STEPS: int = 72
DEFAULT_CRS: str = "EPSG:32643"

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data"


@dataclass(frozen=True)
class DatasetLoadConfig:
    """Configuration controlling deterministic dataset ingestion and policies.

    Attributes:
        ignition_policy: Default handling policy for non-burnable ignitions.
            Defaults to STRICT_REJECT so physics never silently ignites water/built-up.
        include_corrected_demo_scenarios: Whether adapters may attach separately
            documented demonstration variants alongside untouched raw scenarios.
        forbid_synthetic: When True, adapters refuse to load synthetic datasets
            (fail loud; never silently substitute synthetic data).
        strict_weather_horizon: When True, validator enforces weather horizon
            matching GridSpec.horizon_steps and GridSpec.horizon_minutes.
        extra_layer_paths: Optional mapping of extra layer names to file paths.
        extra_table_paths: Optional mapping of extra table names to file paths.
    """

    ignition_policy: IgnitionPolicy = IgnitionPolicy.STRICT_REJECT
    include_corrected_demo_scenarios: bool = True
    forbid_synthetic: bool = False
    strict_weather_horizon: bool = True
    extra_layer_paths: dict[str, Path] = field(default_factory=dict)
    extra_table_paths: dict[str, Path] = field(default_factory=dict)
