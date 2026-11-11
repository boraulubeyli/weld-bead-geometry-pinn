"""Errors of the linear interpolation of the 0 and 90 degree profiles (Tables 4.3 to 4.5)."""
import os
# Folders produced by run_comparison.py and review_all_profile_fits.py
RESULTS_DIR = os.environ.get("RESULTS_DIR", "../02_Prediction_Model/sonuclar") + "/"
PROFILE_DIR = os.environ.get("PROFILE_DIR", "../01_Profile_Preparation/profile_fit_review_second_half") + "/"
import pandas as pd,numpy as np,json
S=RESULTS_DIR
F=pd.read_csv(S+'fitted_profile_coordinates.csv'); G=pd.read_csv(S+'fitted_geometry_summary.csv').set_index(['scenario','angle_deg'])
def prof(s,a):
    g=F[(F.scenario==s)&(F.angle_deg==a)].sort_values('xi'); return g.xi.values,g.z_mm.values
def geo(x,z):
    c=np.trapezoid(x*z,x)/np.trapezoid(z,x); return c, x[np.argmax(z)]
rows=[]
for s in G.index.get_level_values(0).unique():
    xi,z0=prof(s,0); _,z90=prof(s,90); xi45,z45=prof(s,45)
    w0,w90,w45=[G.loc[(s,a),'width_mm'] for a in (0,90,45)]
    w=(w0+w90)/2; x=xi*w/2; z=(z0+z90)/2; xt=xi45*w45/2
    ext=max(w,w45)/2; c=np.linspace(-ext,ext,301)
    r=np.sqrt(np.mean((np.interp(c,x,z,left=0,right=0)-np.interp(c,xt,z45,left=0,right=0))**2))
    cp,pp=geo(x,z); ct,pt=G.loc[(s,45),'centroid_mm'],G.loc[(s,45),'peak_x_mm']
    rows.append(dict(scenario=s,role=G.loc[(s,45),'role'],profile_rmse_mm=r,centroid_error_mm=cp-ct,peak_error_mm=pp-pt,width_error_mm=w-w45,pred_width=w,pred_centroid=cp))
D=pd.DataFrame(rows)
for c in ['centroid','peak','width']: D[c+'_abs']=D[c+'_error_mm'].abs()
print(D.round(4).to_string())
A=D.groupby('role')[['profile_rmse_mm','centroid_abs','peak_abs','width_abs']].mean(); print(A.round(5))
h=pd.read_csv(S+'data_only_seed42/training_history.csv').iloc[0]; print('epoch0 val hist',h[['validation_profile_rmse_mm','validation_centroid_abs_error_mm','validation_peak_abs_error_mm','validation_width_abs_error_mm']].values)
D.to_csv('interp_baseline.csv',index=False)
