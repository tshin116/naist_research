"""Create game-order streams for one or all original participant CSVs."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,pandas as pd,numpy as np

root=Path(__file__).resolve().parents[2]; data=root/'M1GP/dataset'
parser=argparse.ArgumentParser();parser.add_argument('--participant');args=parser.parse_args()
files=[p for p in sorted(data.glob('collection_*_session_*.csv')) if '_game_order_' not in p.name]
for source in files:
    participant=source.name.split('_')[1]
    if args.participant and participant!=args.participant: continue
    d=pd.read_csv(source); canonical=d.label.astype(str).str.strip().str.lower().replace({'rest':'still'});run=(canonical!=canonical.shift()).cumsum();segments=[]
    for _,g in d.groupby(run,sort=False):
        label=canonical.loc[g.index[0]]
        if label in {'still','cast','reel','pull'}:segments.append((label,g.copy()))
    actions={label:[g for l,g in segments if l==label] for label in ['cast','reel','pull']};stills=[g for l,g in segments if l=='still' and len(g)<200]
    n=min(*(len(actions[x]) for x in actions),(len(stills)-1)//3)
    if n<1: raise RuntimeError(f'{source.name}: insufficient labelled segments')
    ordered=[];s=0
    for i in range(n): ordered += [stills[s],actions['cast'][i],stills[s+1],actions['reel'][i],stills[s+2],actions['pull'][i]];s+=3
    ordered.append(stills[s]);out=pd.concat(ordered,ignore_index=True);out['label']=out.label.astype(str).str.strip().str.lower().replace({'rest':'still'})
    nominal=int(np.median(np.diff(d.sensorTimestampNanos.to_numpy())));delta=[]
    for g in ordered:delta.extend([nominal,*np.clip(np.diff(g.sensorTimestampNanos.to_numpy()),1,None)])
    sensor=np.cumsum(np.asarray(delta,dtype=np.int64))+int(d.sensorTimestampNanos.iloc[0]);elapsed=((sensor-sensor[0])/1e6).round().astype(np.int64)
    out['sensorTimestampNanos']=sensor;out['elapsedMillisFromSessionStart']=elapsed;out['elapsedMillisFromTrialStart']=elapsed;out['phoneTimestampMillis']=int(d.phoneTimestampMillis.iloc[0])+elapsed;out['sessionId']=str(d.sessionId.iloc[0])+'_game_order';out['trialId']='game_order'
    dest=data/f'collection_{participant}_game_order_{source.name.split("_session_",1)[1]}';out.to_csv(dest,index=False)
    manifest={'participant':participant,'source_file':source.name,'output_file':dest.name,'cycles':n,'sequence':'(still, cast, still, reel, still, pull) repeated; final still appended','rows':len(out),'duration_seconds':float(elapsed[-1]/1000),'label_counts':out.label.value_counts().to_dict()};dest.with_suffix('.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest))
