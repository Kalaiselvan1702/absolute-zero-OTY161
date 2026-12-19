#!/usr/bin/env python3
"""Download a small area/date-window of NASA FIRMS standard active-fire CSV.

Set FIRMS_MAP_KEY in the environment. Register for a free key at:
https://firms.modaps.eosdis.nasa.gov/api/map_key/
This retrieves satellite hotspot observations, NOT fire perimeters or labels
for every 100 m cell.
"""
from __future__ import annotations
import argparse, os, datetime as dt
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

def daterange_blocks(start: dt.date, end: dt.date, max_days: int = 5):
    cur = start
    while cur <= end:
        span = min(max_days, (end-cur).days+1)
        yield cur, span
        cur += dt.timedelta(days=span)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--bbox", default="76.66,11.38,76.73,11.44", help="west,south,east,north")
    p.add_argument("--source", default="VIIRS_NOAA21_SP", choices=["VIIRS_NOAA21_SP","VIIRS_NOAA20_SP","VIIRS_SNPP_SP","MODIS_SP"])
    p.add_argument("--out", default=str(ROOT/"data"/"source_data"/"firms_hotspots.csv"))
    args=p.parse_args()
    key=os.getenv("FIRMS_MAP_KEY")
    if not key: raise SystemExit("Set FIRMS_MAP_KEY first. Get a free key from the NASA FIRMS map-key page.")
    start=dt.date.fromisoformat(args.start); end=dt.date.fromisoformat(args.end)
    if end<start: raise SystemExit("--end must be on/after --start")
    records=[]
    for block_start, days in daterange_blocks(start,end):
        url=f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{args.source}/{args.bbox}/{days}/{block_start.isoformat()}"
        response=requests.get(url,timeout=90); response.raise_for_status()
        from io import StringIO
        frame=pd.read_csv(StringIO(response.text))
        if not frame.empty: records.append(frame)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    merged=pd.concat(records,ignore_index=True) if records else pd.DataFrame()
    merged.to_csv(out,index=False)
    print(f"Saved {len(merged)} satellite detections to {out}")
    print("Caution: detections are pixel-centre hotspot observations; they are not continuous perimeters or 100 m ground truth.")

if __name__=="__main__": main()
