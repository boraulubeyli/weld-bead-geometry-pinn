import os
# Folders produced by run_comparison.py and review_all_profile_fits.py
RESULTS_DIR = os.environ.get("RESULTS_DIR", "../02_Prediction_Model/sonuclar") + "/"
PROFILE_DIR = os.environ.get("PROFILE_DIR", "../01_Profile_Preparation/profile_fit_review_second_half") + "/"
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=RESULTS_DIR
P=pd.read_csv(PROFILE_DIR+'profile_and_fit_coordinates.csv', encoding='utf-8-sig')
FAM={'cubic':'Cubic','circular_arc':'Circular arc','cosine':'Cosine','parabola':'Parabola'}
order=['WFR2_TS450','WFR4_TS450','WFR4_TS750','WFR4_TS1050','WFR4_TS1350','WFR6_TS450','WFR6_TS750','WFR6_TS1050','WFR6_TS1350','WFR8_TS450','WFR8_TS750','WFR8_TS1050','WFR8_TS1350']
lab=lambda k: k.replace('WFR','WFR ').replace('_TS',' / TS ')
def fitfig(keys, out):
    n=len(keys); fig,axs=plt.subplots(n,3,figsize=(14,15.6/3*n if n>1 else 6),dpi=150,squeeze=False)
    for i,k in enumerate(keys):
        for j,a in enumerate([0,45,90]):
            g=P[(P.scenario==k)&(P.angle_deg==a)].sort_values('xi'); ax=axs[i,j]
            ax.plot(g.x_mm,g.measured_median_height_mm,color='#6e6e6e',lw=2.2,label='Median profile')
            ax.plot(g.x_mm,g.selected_fit_height_mm,color='#1f5aa6',lw=2,ls='--',label='Fitted profile')
            ax.set_title(f'{lab(k)} / {a}°\n{FAM[g.selected_family.iloc[0]]}',fontsize=13)
            ax.set_xlabel('Lateral position [mm]',fontsize=12)
            if j==0: ax.set_ylabel('Height [mm]',fontsize=12)
            ax.grid(alpha=.25); ax.tick_params(labelsize=11)
    h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=2,fontsize=13,frameon=False)
    fig.tight_layout(rect=(0,0,1,1-0.5/fig.get_size_inches()[1])); fig.savefig(out); plt.close(fig)
for i,ks in enumerate([order[0:3],order[3:6],order[6:9],order[9:12],order[12:13]]):
    fitfig(ks,f'r4{i+1}.png')
pred=pd.read_csv(S+'predictions_seed42.csv'); fit=pd.read_csv(S+'fitted_profile_coordinates.csv')
def predfig(split, keys, out):
    fig,axs=plt.subplots(len(keys),1,figsize=(10.667,4.2667*len(keys)),dpi=150,squeeze=False)
    for ax,k in zip(axs.flat,keys):
        t=fit[(fit.scenario==k)&(fit.angle_deg==45)].sort_values('xi')
        ax.plot(t.x_mm,t.z_mm,color='black',lw=2.1,label='Fitted 45° profile',zorder=2)
        for v,c,ls,lb,z in [('gravity_centroid','#D05B20','-','Centroid-constrained MLP',3),('data_only','#2368A2',(0,(6,3)),'Data-only MLP',4)]:
            g=pred[(pred.split==split)&(pred.scenario==k)&(pred.variant==v)].sort_values('xi'); assert len(g)==301
            ax.plot(g.x_mm,g.z_mm,color=c,ls=ls,lw=2.2,label=lb,zorder=z)
        ax.set_title(lab(k),fontsize=13); ax.set_xlabel('Lateral position x [mm]',fontsize=12); ax.set_ylabel('Height z [mm]',fontsize=12); ax.grid(alpha=.2)
    h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,fontsize=12,frameon=False)
    fig.tight_layout(rect=(0,0,1,1-0.45/fig.get_size_inches()[1])); fig.savefig(out); plt.close(fig)
predfig('validation',['WFR4_TS750','WFR6_TS1350'],'r47.png')
predfig('test',['WFR4_TS1050','WFR6_TS750','WFR8_TS1050'],'r48.png')
fig,axs=plt.subplots(1,2,figsize=(12,4.5334),dpi=150)
cols={42:'#1f77b4',123:'#ff7f0e',2026:'#2ca02c'}
for ax,(v,ttl) in zip(axs,[('data_only','Data-only MLP'),('gravity_centroid','Centroid-constrained MLP')]):
    for s in (42,123,2026):
        h=pd.read_csv(S+f'{v}_seed{s}/training_history.csv'); h=h[h.validation_profile_rmse_mm.notna()]
        sel=json.load(open(S+f'{v}_seed{s}/selection.json')) if s==42 else None
        ax.plot(h.epoch,h.validation_profile_rmse_mm,color=cols[s],lw=1.5,label=f'Seed {s}')
        hh=h[h.epoch>0]; i=hh.validation_profile_rmse_mm.idxmin()
        ax.plot(hh.epoch[i],hh.validation_profile_rmse_mm[i],'o',color=cols[s],ms=6)
    ax.set_title(ttl,fontsize=12); ax.set_xlabel('Epoch'); ax.set_ylabel('Validation profile RMSE [mm]'); ax.grid(alpha=.25); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig('r49.png'); plt.close(fig)
# check selected epochs
for v in ('data_only','gravity_centroid'):
    for s in (42,123,2026):
        h=pd.read_csv(S+f'{v}_seed{s}/training_history.csv'); h=h[(h.validation_profile_rmse_mm.notna())&(h.epoch>0)]
        print(v,s,int(h.epoch[h.validation_profile_rmse_mm.idxmin()]))
