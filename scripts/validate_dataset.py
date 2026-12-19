#!/usr/bin/env python3
from pathlib import Path
import json, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
meta=json.loads((ROOT/'data'/'metadata.json').read_text())
D=np.load(ROOT/'data'/'fireline_dev_64x64.npz')
expected={"elevation_m","slope_deg","aspect_deg","landcover_code","fuel_load_kg_m2","fuel_moisture_pct","canopy_cover_fraction","burnable_mask","latitude","longitude"}
missing=expected-set(D.files)
assert not missing, f"Missing arrays: {missing}"
for name in expected:
    a=D[name]
    assert a.shape==(64,64),f"{name} has shape {a.shape}"
    if np.issubdtype(a.dtype,np.number): assert np.isfinite(a).all(),f"{name} contains non-finite values"
weather=pd.read_csv(ROOT/'data'/'weather_timeseries.csv')
units=pd.read_csv(ROOT/'data'/'firefighting_units.csv')
assert len(weather)==72 and weather.step.is_monotonic_increasing
assert len(units)>=1 and units.unit_id.is_unique
sc=json.loads((ROOT/'data'/'scenarios.json').read_text())
assert len(sc['scenarios'])>=3
print(json.dumps({"status":"PASS","dataset_status":meta['status'],"arrays":sorted(expected),"weather_rows":len(weather),"units":len(units),"scenarios":len(sc['scenarios']),"note":"PASS validates package structure only, not scientific accuracy."},indent=2))
