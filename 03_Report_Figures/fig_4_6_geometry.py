import os
# Folders produced by run_comparison.py and review_all_profile_fits.py
RESULTS_DIR = os.environ.get("RESULTS_DIR", "../02_Prediction_Model/sonuclar") + "/"
PROFILE_DIR = os.environ.get("PROFILE_DIR", "../01_Profile_Preparation/profile_fit_review_second_half") + "/"
import pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d=pd.read_csv(RESULTS_DIR+'fitted_geometry_summary.csv')
d['wfr']=d.scenario.str.extract(r'WFR(\d+)').astype(int); d['ts']=d.scenario.str.extract(r'TS(\d+)').astype(int)
col={2:'#7f7f7f',4:'#1f77b4',6:'#2ca02c',8:'#d62728'}; mk={450:'o',750:'s',1050:'^',1350:'D'}
fig,axs=plt.subplots(2,2,figsize=(14,10),dpi=150)
panels=[('width_mm','Width [mm]'),('peak_height_mm','Height [mm]'),('centroid_mm','Centroid position [mm]'),('peak_x_mm','Peak position [mm]')]
for ax,(v,lab) in zip(axs.flat,panels):
    for (w,t),g in d.groupby(['wfr','ts']):
        g=g.sort_values('angle_deg'); ax.plot(g.angle_deg,g[v],color=col[w],marker=mk[t],ms=6,lw=1.4)
    ax.set_xticks([0,45,90]); ax.set_xlabel('Inclination [°]',fontsize=13); ax.set_ylabel(lab,fontsize=13)
    ax.grid(alpha=0.3); ax.tick_params(labelsize=12)
    if v in('centroid_mm','peak_x_mm'): ax.axhline(0,color='k',lw=0.8)
h=[Line2D([],[],color=col[w],lw=2,label=f'WFR {w} m/min') for w in (2,4,6,8)]+[Line2D([],[],color='k',marker=mk[t],ls='',label=f'TS {t} mm/min') for t in (450,750,1050,1350)]
fig.legend(handles=h,loc='upper center',ncol=4,fontsize=12,frameon=False)
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig('fig46.png'); print(fig.get_size_inches()*150)
