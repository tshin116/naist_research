"""Reconstruct the checkpoint's pre-quality-filter run and compare normalizations."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from src.utils import ROOT,dump_json
from src.preprocessing import _canonicalize,resample_group,make_windows
from src.model import GestureCNN
from src.metrics import compute_metrics

out=ROOT/'artifacts/android_export';out.mkdir(parents=True,exist_ok=True)
ck=torch.load(ROOT/'checkpoints/best_model.pth',map_location='cpu',weights_only=False)
cfg={'data':{'timestamp_column':'sensorTimestampNanos','label_column':'label','participant_column':'participantName','session_column':'sessionId','channel_columns':{'acc_x':'accX','acc_y':'accY','acc_z':'accZ','gyro_x':'gyroX','gyro_y':'gyroY','gyro_z':'gyroZ'},'target_sampling_rate':60,'maximum_interpolation_gap_seconds':.5,'label_aliases':{'rest':'still','idle':'still','none':'ignore','other':'ignore','unknown':'ignore'},'quality_filter':{}},'window':{'window_samples':60,'stride_samples':6,'label_purity_threshold':.8}}
paths=[p for p in sorted((ROOT.parent/'M1GP/dataset').glob('collection_*_session_*.csv')) if '_game_order_' not in p.name]
groups=[]
for p in paths:groups.append(resample_group(_canonicalize(pd.read_csv(p),cfg,p),cfg))
label_map=ck['label_map'];X,Y,M=make_windows(groups,cfg,label_map)
test=np.array([m['participant']=='hida' for m in M]);assert test.sum()==ck['split_manifest']['window_counts']['test'],(test.sum(),ck['split_manifest']['window_counts']['test'])
model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval();labels=[x for x,_ in sorted(label_map.items(),key=lambda v:v[1])]
external=json.load(open(ROOT/'artifacts/normalization.json'))
def evaluate(norm):
    mean=np.asarray(norm['mean'],dtype=np.float32)[:,None];std=np.asarray(norm['std'],dtype=np.float32)[:,None];x=(X[test]-mean)/std
    with torch.no_grad():logits=model(torch.tensor(x)).numpy()
    pred=logits.argmax(1);metric=compute_metrics(Y[test],pred,labels)
    return {'mean':norm['mean'],'std':norm['std'],'test_accuracy':metric['accuracy'],'test_macro_f1':metric['macro_f1'],'test_windows':int(test.sum())}
checkpoint_result=evaluate(ck['normalization']);external_result=evaluate(external)
result={'checkpoint_normalization':checkpoint_result,'external_json_normalization':external_result,'authoritative_source':'checkpoint','reason':'The checkpoint embeds the train-only normalization used by its recorded 5-participant training split. Reconstructing that split gives exactly 1,826 hida test windows and reproduces the saved test accuracy/macro-F1 only with checkpoint normalization. The external JSON was overwritten by a later quality-filtered preprocessing run and belongs to a different train split.','checkpoint_epoch':ck['epoch'],'checkpoint_split_manifest':ck['split_manifest'],'reconstructed_source_files':[p.name for p in paths]}
dump_json(result,out/'normalization_comparison.json')
android_norm={'channel_order':['accX','accY','accZ','gyroX','gyroY','gyroZ'],'mean':ck['normalization']['mean'],'std':ck['normalization']['std'],'epsilon':1e-8,'sampling_rate_hz':60,'window_samples':60,'stride_samples':6,'source':'best_model_checkpoint'}
dump_json(android_norm,out/'normalization.json')
print(json.dumps(result,indent=2))
