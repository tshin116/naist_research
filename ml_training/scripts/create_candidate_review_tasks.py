import json
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[2];data=root/'M1GP/dataset';out=root/'ml_training/labelstudio_import';out.mkdir(parents=True,exist_ok=True)
candidates=[('tanigaki',385.855694,386.235808,'still','high_motion_still'),('tanigaki',371.494249,373.534448,'still','high_motion_still'),('takaki',393.881829,395.882062,'still','high_motion_still'),('jian',355.954869,357.975145,'still','high_motion_still'),('hida',357.266882,359.247124,'still','high_motion_still'),('jian',289.765721,291.745986,'pull','low_amplitude_pull'),('takaki',341.956081,343.996289,'pull','low_amplitude_pull'),('jian',296.826670,298.846943,'pull','low_amplitude_pull'),('jian',282.644748,284.685031,'pull','low_amplitude_pull'),('jian',261.221757,263.242030,'pull','low_amplitude_pull')]
tasks=[]
for n,(participant,start,end,original,reason) in enumerate(candidates,1):
    files=list(data.glob(f'collection_{participant}_session_*.csv'))
    if not files:continue
    p=files[0];d=pd.read_csv(p);t=(d.sensorTimestampNanos-d.sensorTimestampNanos.iloc[0])/1e9;mask=t.between(start-2,end+2);q=d.loc[mask].copy();qt=t.loc[mask];label=q.label.astype(str).str.lower().replace({'rest':'still'});run=(label!=label.shift()).cumsum();results=[]
    for _,g in q.groupby(run,sort=False):
        l=label.loc[g.index[0]]
        if l not in {'still','cast','reel','pull','ignore','too_wild'}:continue
        results.append({'id':f'candidate_{n}_{int(g.index[0])}','from_name':'label','to_name':'ts','type':'timeserieslabels','readonly':False,'value':{'start':float(qt.loc[g.index[0]]),'end':float(qt.loc[g.index[-1]]),'instant':False,'timeserieslabels':[l]}})
    ts={'time':qt.astype(float).tolist(),'accX':q.accX.astype(float).tolist(),'accY':q.accY.astype(float).tolist(),'accZ':q.accZ.astype(float).tolist(),'gyroX':q.gyroX.astype(float).tolist(),'gyroY':q.gyroY.astype(float).tolist(),'gyroZ':q.gyroZ.astype(float).tolist()}
    tasks.append({'data':{'ts':ts,'participant':participant,'source_file':p.name,'candidate_reason':reason,'original_candidate_label':original,'candidate_start_seconds':start,'candidate_end_seconds':end},'predictions':[{'model_version':'original_csv_label','result':results}]})
(out/'candidate_review_tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,separators=(',',':')))
(out/'candidate_review_config.xml').write_text('<View><Header value="Review candidate label: choose keep, relabel, or exclude"/><Choices name="decision" toName="ts" choice="single"><Choice value="keep"/><Choice value="relabel"/><Choice value="exclude"/></Choices><TimeSeriesLabels name="label" toName="ts"><Label value="still"/><Label value="cast"/><Label value="reel"/><Label value="pull"/><Label value="ignore"/><Label value="too_wild"/></TimeSeriesLabels><TimeSeries name="ts" valueType="json" value="$ts" timeColumn="time"><Channel column="accX"/><Channel column="accY"/><Channel column="accZ"/><Channel column="gyroX"/><Channel column="gyroY"/><Channel column="gyroZ"/></TimeSeries></View>')
(out/'CANDIDATE_REVIEW_GUIDE.md').write_text('Import candidate_review_tasks.json with candidate_review_config.xml. For each task inspect the original shaded label and waveform, choose keep/relabel/exclude, edit the label span if relabel, then submit. Do not edit the original CSV directly.')
print(out)
