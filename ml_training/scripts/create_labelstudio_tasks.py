import json
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[2];data=root/'M1GP/dataset';out=root/'ml_training/labelstudio_import';out.mkdir(parents=True,exist_ok=True)
tasks=[]
for p in sorted(data.glob('collection_*_session_*.csv')):
    if '_game_order_' in p.name: continue
    d=pd.read_csv(p); t=(d.sensorTimestampNanos-d.sensorTimestampNanos.iloc[0])/1e9
    label=d.label.astype(str).str.strip().str.lower().replace({'rest':'still'})
    ts={'time':t.astype(float).tolist(),'accX':d.accX.astype(float).tolist(),'accY':d.accY.astype(float).tolist(),'accZ':d.accZ.astype(float).tolist(),'gyroX':d.gyroX.astype(float).tolist(),'gyroY':d.gyroY.astype(float).tolist(),'gyroZ':d.gyroZ.astype(float).tolist()}
    run=(label!=label.shift()).cumsum();results=[]
    for _,g in d.groupby(run,sort=False):
        l=label.loc[g.index[0]]
        if l not in {'still','cast','reel','pull','ignore','too_wild'}:continue
        results.append({'id':f'{p.stem}_{int(g.index[0])}','from_name':'label','to_name':'ts','type':'timeserieslabels','readonly':True,'value':{'start':float(t.loc[g.index[0]]),'end':float(t.loc[g.index[-1]]),'instant':False,'timeserieslabels':[l]}})
    tasks.append({'data':{'ts':ts,'participant':str(d.participantName.iloc[0]),'session':str(d.sessionId.iloc[0]),'source_file':p.name},'predictions':[{'model_version':'original_csv_label','result':results}]})
(out/'tasks_with_existing_labels.json').write_text(json.dumps(tasks,ensure_ascii=False,separators=(',',':')))
(out/'labeling_config.xml').write_text('''<View><Header value="Review original IMU labels"/><TimeSeriesLabels name="label" toName="ts"><Label value="still" background="#888888"/><Label value="cast" background="#3498db"/><Label value="reel" background="#2ecc71"/><Label value="pull" background="#e67e22"/><Label value="ignore" background="#aaaaaa"/><Label value="too_wild" background="#9b59b6"/></TimeSeriesLabels><TimeSeries name="ts" valueType="json" value="$ts" timeColumn="time"><Channel column="accX"/><Channel column="accY"/><Channel column="accZ"/><Channel column="gyroX"/><Channel column="gyroY"/><Channel column="gyroZ"/></TimeSeries></View>''')
print(out);print('tasks',len(tasks))
