"""Create a derived hida stream ordered as still→cast→still→reel→still→pull."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np

root=Path(__file__).resolve().parents[2]
source=root/'M1GP/dataset/collection_hida_session_20260709_200552.csv'
dest=root/'M1GP/dataset/collection_hida_game_order_session_20260709_200552.csv'
d=pd.read_csv(source); canonical=d.label.astype(str).str.strip().str.lower().replace({'rest':'still'});run=(canonical!=canonical.shift()).cumsum()
segments=[]
for _,g in d.groupby(run,sort=False):
    label=canonical.loc[g.index[0]]
    if label in {'still','cast','reel','pull'}:
        segments.append((label,g.copy()))
actions={label:[g for l,g in segments if l==label] for label in ['cast','reel','pull']}
# Do not use the initial 38-second still calibration block; use 2-second stills.
stills=[g for l,g in segments if l=='still' and len(g)<200]
n=min(len(actions['cast']),len(actions['reel']),len(actions['pull']),(len(stills)-1)//3)
if n<1: raise RuntimeError('insufficient labelled segments')
ordered=[];s=0
for i in range(n):
    ordered += [stills[s], actions['cast'][i], stills[s+1], actions['reel'][i], stills[s+2], actions['pull'][i]];s+=3
ordered.append(stills[s])
out=pd.concat(ordered,ignore_index=True)
out['label']=out['label'].astype(str).str.strip().str.lower().replace({'rest':'still'})
# Preserve intra-segment timing, but use the nominal 20 ms event interval at
# every artificial concatenation boundary rather than retaining source waits.
nominal=int(np.median(np.diff(d.sensorTimestampNanos.to_numpy())))
parts=[]
for g in ordered:
    delta=np.diff(g.sensorTimestampNanos.to_numpy())
    parts.extend([nominal,*np.clip(delta,1,None)])
sensor_delta=np.asarray(parts,dtype=np.int64)
sensor=np.cumsum(sensor_delta)+int(d.sensorTimestampNanos.iloc[0])
elapsed=((sensor-sensor[0])/1e6).round().astype(np.int64)
out['sensorTimestampNanos']=sensor;out['elapsedMillisFromSessionStart']=elapsed;out['elapsedMillisFromTrialStart']=elapsed
out['phoneTimestampMillis']=int(d.phoneTimestampMillis.iloc[0])+elapsed
out['sessionId']='session_20260709_200552_game_order';out['trialId']='game_order'
out.to_csv(dest,index=False)
manifest={'source_file':source.name,'output_file':dest.name,'cycles':n,'sequence':'(still, cast, still, reel, still, pull) repeated; final still appended','included_labels':['still','cast','reel','pull'],'excluded_labels':['ignore','too_wild'],'rows':len(out),'duration_seconds':float(elapsed[-1]/1000),'label_counts':out.label.value_counts().to_dict()}
(dest.with_suffix('.json')).write_text(__import__('json').dumps(manifest,indent=2))
print(dest);print(__import__('json').dumps(manifest,indent=2))
