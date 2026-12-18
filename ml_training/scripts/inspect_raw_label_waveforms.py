"""Plot raw labelled IMU time series while omitting ignore intervals.

The companion CSV ranks contiguous labelled segments by robust deviation of
acceleration/gyroscope magnitude from other segments of the same label.  It is
a review queue, not an automatic relabelling decision.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.utils import load_config, ROOT
from src.preprocessing import read_all

parser=argparse.ArgumentParser();parser.add_argument('--config');args=parser.parse_args();cfg=load_config(args.config)
out=ROOT/'outputs'/'raw_waveforms';out.mkdir(parents=True,exist_ok=True)
colors={'still':'#d62728','cast':'#1f77b4','reel':'#2ca02c','pull':'#ff7f0e','too_wild':'#9467bd'}
segments=[]
for d,path in read_all(cfg):
    d=d.sort_values('timestamp').reset_index(drop=True); d['time_s']=d.timestamp-d.timestamp.iloc[0]
    # Ignore is intentionally not plotted; rest is already canonicalized to still.
    keep=d.label!='ignore'; shown=d.loc[keep].copy()
    fig,axes=plt.subplots(2,1,figsize=(18,8),sharex=True)
    for c in ['acc_x','acc_y','acc_z']: axes[0].plot(shown.time_s,shown[c],lw=.35,label=c)
    for c in ['gyro_x','gyro_y','gyro_z']: axes[1].plot(shown.time_s,shown[c],lw=.35,label=c)
    # Colour only the retained, non-ignore label intervals.
    runs=(shown.label!=shown.label.shift()).cumsum()
    for _,g in shown.groupby(runs):
        label=g.label.iloc[0]; color=colors.get(label,'#777777')
        for ax in axes: ax.axvspan(g.time_s.iloc[0],g.time_s.iloc[-1],color=color,alpha=.12)
        values=g[['acc_x','acc_y','acc_z']].to_numpy(); gyro=g[['gyro_x','gyro_y','gyro_z']].to_numpy()
        segments.append({'participant':g.participant.iloc[0],'session':g.session.iloc[0],'source_file':path.name,'label':label,'start_seconds':g.time_s.iloc[0],'end_seconds':g.time_s.iloc[-1],'duration_seconds':g.time_s.iloc[-1]-g.time_s.iloc[0],'samples':len(g),'acc_magnitude_mean':np.linalg.norm(values,axis=1).mean(),'gyro_magnitude_mean':np.linalg.norm(gyro,axis=1).mean()})
    axes[0].set_ylabel('acceleration');axes[1].set_ylabel('gyroscope');axes[1].set_xlabel('seconds from recording start')
    axes[0].set_title(f'{g.participant.iloc[0]} — ignore omitted; shaded labels: still/cast/reel/pull/too_wild')
    for ax in axes: ax.grid(alpha=.2);ax.legend(ncol=3,loc='upper right')
    handles=[plt.Line2D([0],[0],color=v,lw=6,alpha=.4,label=k) for k,v in colors.items()]
    fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.995,.5));fig.tight_layout(rect=(0,0,.94,1));fig.savefig(out/f'{path.stem}_non_ignore.png',dpi=170);plt.close(fig)
seg=pd.DataFrame(segments)
for metric in ['acc_magnitude_mean','gyro_magnitude_mean']:
    med=seg.groupby('label')[metric].transform('median'); mad=seg.groupby('label')[metric].transform(lambda x: np.median(np.abs(x-np.median(x))))
    seg[f'{metric}_robust_z']=(seg[metric]-med)/(1.4826*mad.replace(0,np.nan))
seg['outlier_score']=seg[[c for c in seg if c.endswith('_robust_z')]].abs().max(axis=1)
seg.sort_values('outlier_score',ascending=False).to_csv(out/'label_segment_outlier_candidates.csv',index=False)
print(out)
