import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,matplotlib.pyplot as plt,seaborn as sns
from src.utils import ROOT
raw=ROOT.parent/'M1GP/dataset';out=ROOT/'outputs'/'pull_cast_analysis';out.mkdir(parents=True,exist_ok=True);rows=[]
for p in sorted(raw.glob('collection_*_session_*.csv')):
 if '_game_order_' in p.name:continue
 d=pd.read_csv(p);lab=d.label.astype(str).str.lower().replace({'rest':'still'});run=(lab!=lab.shift()).cumsum()
 for sid,g in d.groupby(run,sort=False):
  l=lab.loc[g.index[0]]
  if l not in ['pull','cast','still','reel']:continue
  a=g[['accX','accY','accZ']].to_numpy(float);h=g[['gyroX','gyroY','gyroZ']].to_numpy(float)
  rows.append({'participant':d.participantName.iloc[0],'label':l,'segment_id':int(sid),'start_s':float((g.sensorTimestampNanos.iloc[0]-d.sensorTimestampNanos.iloc[0])/1e9),'duration_s':float((g.sensorTimestampNanos.iloc[-1]-g.sensorTimestampNanos.iloc[0])/1e9),'acc_mag_mean':float(np.linalg.norm(a,axis=1).mean()),'acc_mag_max':float(np.linalg.norm(a,axis=1).max()),'gyro_mag_mean':float(np.linalg.norm(h,axis=1).mean()),'gyro_mag_max':float(np.linalg.norm(h,axis=1).max())})
s=pd.DataFrame(rows);s.to_csv(out/'segment_statistics.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(12,5));sns.boxplot(data=s[s.label.isin(['cast','pull','still'])],x='label',y='acc_mag_mean',ax=ax[0]);sns.boxplot(data=s[s.label.isin(['cast','pull','still'])],x='label',y='gyro_mag_mean',ax=ax[1]);fig.tight_layout();fig.savefig(out/'pull_cast_magnitude_distribution.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,6));sns.scatterplot(data=s[s.label.isin(['cast','pull','still'])],x='acc_mag_mean',y='gyro_mag_mean',hue='label',style='label',alpha=.7,ax=ax);fig.tight_layout();fig.savefig(out/'pull_cast_feature_overlap.png',dpi=180);plt.close(fig)
print(out)
