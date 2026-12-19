from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
d=np.load(ROOT/'data'/'fireline_dev_64x64.npz')
fig,axs=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
items=[('Synthetic elevation (m)',d['elevation_m']),('Synthetic land-cover codes',d['landcover_code']),('Synthetic fuel moisture (%)',d['fuel_moisture_pct']),('Synthetic fuel-load proxy (kg/m²)',d['fuel_load_kg_m2'])]
for ax,(title,a) in zip(axs.flat,items):
 im=ax.imshow(a,origin='upper'); ax.set_title(title); ax.set_xlabel('Column'); ax.set_ylabel('Row'); fig.colorbar(im,ax=ax,shrink=.78)
fig.suptitle('FIRELINE development grid — SYNTHETIC DATA ONLY',fontsize=14)
fig.savefig(ROOT/'data'/'synthetic_preview.png',dpi=150)
