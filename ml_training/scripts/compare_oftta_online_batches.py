"""Compare actual batch-64 OFTTA with causal online batch variants on hida game stream."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'WESAD_TTA'))
from copy import deepcopy
from types import SimpleNamespace
import numpy as np,pandas as pd,torch
from src.utils import ROOT,load_config,dump_json
from src.preprocessing import _canonicalize,resample_group,make_windows
from src.model import GestureCNN
from src.metrics import compute_metrics
from TTA.adapt_algorithm.oftta import OFTTA
cfg=load_config();cfg['data']['quality_filter']={};target=next(ROOT.parent.glob('M1GP/dataset/collection_hida_game_order_*.csv'));ck=torch.load(ROOT/'outputs/strict_loso/source_model_hida.pth',map_location='cuda' if torch.cuda.is_available() else 'cpu',weights_only=False);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');labels=[x for x,_ in sorted(ck['label_map'].items(),key=lambda x:x[1])]
d=_canonicalize(pd.read_csv(target),cfg,target);X,Y,M=make_windows([resample_group(d,cfg)],cfg,ck['label_map']);o=np.argsort([m['end_timestamp'] for m in M]);X,Y=X[o],Y[o];mean=torch.tensor(ck['normalization']['mean'],device=device)[:,None];std=torch.tensor(ck['normalization']['std'],device=device)[:,None];Z=(torch.tensor(X,device=device)-mean)/std
def run(kind,b):
 m=GestureCNN(**ck['model_config']).to(device);m.load_state_dict(ck['model_state_dict']);m.eval();a=SimpleNamespace(num_classes=4,label_mode='multiclass',filter_K=16,oftta_prior_min=.1,oftta_prior_max=.99);tta=OFTTA(a,deepcopy(m),None,1,False).to(device);pred=[];truth=[]
 with torch.no_grad():
  if kind=='rolling':
   for i in range(b-1,len(Z)):
    pred.append(int(tta(Z[i-b+1:i+1])[-1].argmax()));truth.append(int(Y[i]))
  else:
   for s in range(0,len(Z),b):
    q=tta(Z[s:s+b]).argmax(1).cpu().tolist();pred+=q;truth+=Y[s:s+b].tolist()
 met=compute_metrics(truth,pred,labels);return met,len(truth)
rows=[]
for b in [1,4,8,16,32,64]:
   met,n=run('rolling',b);rows.append({'condition':f'rolling_{b}','batch_size':b,'windows_evaluated':n,'accuracy':met['accuracy'],'macro_f1':met['macro_f1'],'pull_recall':met['per_class']['pull']['recall'],'pull_f1':met['per_class']['pull']['f1'],'warmup_ms':(b-1)*100,'theoretical_output_delay_ms':0,'future_windows_used':False})
for b in [32,64]:
   met,n=run('nonoverlap',b);rows.append({'condition':f'non_overlapping_{b}','batch_size':b,'windows_evaluated':n,'accuracy':met['accuracy'],'macro_f1':met['macro_f1'],'pull_recall':met['per_class']['pull']['recall'],'pull_f1':met['per_class']['pull']['f1'],'warmup_ms':b*100,'theoretical_output_delay_ms':(b-1)*100,'future_windows_used':True})
out=ROOT/'artifacts/android_export';pd.DataFrame(rows).to_csv(out/'oftta_batch_comparison.csv',index=False);dump_json({'target':'hida_game_order','source_checkpoint':'strict_loso/source_model_hida.pth','batch_size_64_existing':'non_overlapping_64','rows':rows,'warning':'rolling implementation is causal but repeatedly updates supports for overlapping buffers; its behavior is measured here, not assumed equivalent to batch-64.'},out/'oftta_batch_comparison.json');print(pd.DataFrame(rows).to_string(index=False))
