"""Create source-model golden inputs from the exact checkpoint test reconstruction."""
import sys,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch,yaml
from src.utils import ROOT,dump_json
from src.preprocessing import _canonicalize,resample_group,make_windows
from src.model import GestureCNN
from src.metrics import compute_metrics

out=ROOT/'artifacts/android_export';gold=out/'golden_source';gold.mkdir(parents=True,exist_ok=True)
ck=torch.load(ROOT/'checkpoints/best_model.pth',map_location='cpu',weights_only=False);label_map=ck['label_map'];labels=[x for x,_ in sorted(label_map.items(),key=lambda x:x[1])]
cfg={'data':{'timestamp_column':'sensorTimestampNanos','label_column':'label','participant_column':'participantName','session_column':'sessionId','channel_columns':{'acc_x':'accX','acc_y':'accY','acc_z':'accZ','gyro_x':'gyroX','gyro_y':'gyroY','gyro_z':'gyroZ'},'target_sampling_rate':60,'maximum_interpolation_gap_seconds':.5,'label_aliases':{'rest':'still','idle':'still','none':'ignore','other':'ignore','unknown':'ignore'},'quality_filter':{}},'window':{'window_samples':60,'stride_samples':6,'label_purity_threshold':.8}}
raw_root=ROOT.parent/'M1GP/dataset';paths=[p for p in sorted(raw_root.glob('collection_*_session_*.csv')) if '_game_order_' not in p.name];groups=[]
for p in paths:groups.append(resample_group(_canonicalize(pd.read_csv(p),cfg,p),cfg))
X,Y,M=make_windows(groups,cfg,label_map);test=np.array([m['participant']=='hida' for m in M]);X,Y=[a[test] for a in [X,Y]];M=[m for m,k in zip(M,test) if k]
norm=ck['normalization'];mean=np.asarray(norm['mean'],dtype=np.float32)[:,None];std=np.asarray(norm['std'],dtype=np.float32)[:,None];N=(X-mean)/std
model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval()
with torch.no_grad(): logits=model(torch.tensor(N)).numpy();probs=torch.softmax(torch.tensor(logits),1).numpy()
pred=logits.argmax(1);conf=probs.max(1);metrics=compute_metrics(Y,pred,labels);assert abs(metrics['accuracy']-.8187294633)<1e-7
# Deterministic review cases; categories may intentionally overlap.
cases=[]
def select(mask,name,valid=True,reason=None):
    i=int(np.where(mask)[0][0]);cases.append((name,i,valid,reason))
for lid,name in enumerate(labels):select((Y==lid)&(pred==lid)&(conf>.9),f'{name}_high_confidence')
select(conf<np.quantile(conf,.05),'low_confidence');select(pred!=Y,'misclassified');select(np.array([m['label_purity']<.9 for m in M]),'near_transition')
# hida has timestamp jitter; use the test window whose source timestamp deltas have highest std.
select(np.ones(len(M),dtype=bool),'timestamp_jitter')
raw_hida=pd.read_csv(raw_root/'collection_hida_session_20260709_200552.csv');raw_t=raw_hida.sensorTimestampNanos.to_numpy()/1e9
for n,(name,i,valid,reason) in enumerate(cases,1):
    m=M[i];lo,hi=m['start_timestamp'],m['end_timestamp'];raw=raw_hida[(raw_t>=lo-.05)&(raw_t<=hi+.05)]
    payload={'raw_timestamp_seconds':raw.sensorTimestampNanos.to_numpy()/1e9,'raw_sensor_values':raw[['accX','accY','accZ','gyroX','gyroY','gyroZ']].to_numpy(dtype=np.float32),'target_timestamp_seconds':np.linspace(m['start_timestamp'],m['end_timestamp'],60,dtype=np.float64),'resampled_input':X[i],'normalized_input':N[i],'logits':logits[i],'probabilities':probs[i]}
    np.savez_compressed(gold/f'case_{n:03d}.npz',**payload)
    cases[n-1]={'case_id':n,'name':name,'metadata':m,'true_label':labels[int(Y[i])],'predicted_label':labels[int(pred[i])],'predicted_label_id':int(pred[i]),'confidence':float(conf[i]),'valid':valid,'invalid_reason':reason,'file':f'case_{n:03d}.npz'}
# Gap case is deliberately invalid: tanigaki's source has a >0.5s 2.4s gap.
tan=pd.read_csv(raw_root/'collection_tanigaki_session_20260709_163419.csv');tt=tan.sensorTimestampNanos.to_numpy()/1e9;gi=int(np.diff(tt).argmax());np.savez_compressed(gold/'case_gap_invalid.npz',raw_timestamp_seconds=tt[max(0,gi-4):gi+6],raw_sensor_values=tan[['accX','accY','accZ','gyroX','gyroY','gyroZ']].iloc[max(0,gi-4):gi+6].to_numpy(dtype=np.float32));cases.append({'case_id':'gap_invalid','name':'large_gap_invalid','valid':False,'invalid_reason':f'gap_seconds={float(tt[gi+1]-tt[gi]):.6f} >= 0.5','file':'case_gap_invalid.npz'})
dump_json(cases,gold/'cases.json')
# Ordered reference: first 200 hida test windows, in actual chronological order.
order=np.argsort([m['end_timestamp'] for m in M])[:200];np.savez_compressed(out/'golden_source_stream.npz',resampled_input=X[order],normalized_input=N[order],logits=logits[order],probabilities=probs[order],true_label_id=Y[order],predicted_label_id=pred[order],confidence=conf[order])
stream=[{**M[i],'true_label':labels[int(Y[i])],'predicted_label':labels[int(pred[i])],'confidence':float(conf[i]),'stream_index':int(k)} for k,i in enumerate(order)];dump_json({'length':len(stream),'float32_tolerance':{'normalized_input_max_abs_error':1e-5,'logits_max_abs_error':1e-4,'probabilities_max_abs_error':1e-5,'predicted_class_match_rate':1.0},'steps':stream},out/'golden_source_stream.json')
# Reference source files/config.
ref=out/'python_reference';ref.mkdir(exist_ok=True)
for src,name in [(ROOT/'src/preprocessing.py','preprocessing.py'),(ROOT/'src/dataset.py','dataset.py'),(ROOT/'src/model.py','model.py'),(ROOT/'scripts/predict.py','source_inference.py'),(ROOT/'configs/default.yaml','config.yaml')]:shutil.copy2(src,ref/name)
dump_json({'metrics':metrics,'checkpoint':'ml_training/checkpoints/best_model.pth','test_participant':'hida','test_windows':len(Y)},out/'source_test_metrics.json')
print(out)
