"""Strict-LOSO source/OFTTA evaluation on the reordered hida game stream."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'WESAD_TTA'))
import argparse,json
from copy import deepcopy
from types import SimpleNamespace
import numpy as np,pandas as pd,torch
from src.utils import ROOT,load_config,dump_json
from src.preprocessing import _canonicalize,resample_group,make_windows
from src.model import GestureCNN
from src.metrics import compute_metrics
from TTA.adapt_algorithm.oftta import OFTTA

parser=argparse.ArgumentParser();parser.add_argument('--participant',default='hida');parser.add_argument('--target-csv');cli=parser.parse_args()
cfg=load_config(); cfg['data']['quality_filter']={}  # preserve the full synthetic game stream
target=Path(cli.target_csv) if cli.target_csv else next(ROOT.parent.glob(f'M1GP/dataset/collection_{cli.participant}_game_order_*.csv'))
ck=torch.load(ROOT/f'outputs/strict_loso/source_model_{cli.participant}.pth',map_location='cuda' if torch.cuda.is_available() else 'cpu',weights_only=False)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); labels=[x for x,_ in sorted(ck['label_map'].items(),key=lambda v:v[1])]
d=_canonicalize(pd.read_csv(target),cfg,target);g=resample_group(d,cfg);X,Y,M=make_windows([g],cfg,ck['label_map'])
order=np.argsort([m['end_timestamp'] for m in M]);mean=torch.tensor(ck['normalization']['mean'],device=device)[:,None];std=torch.tensor(ck['normalization']['std'],device=device)[:,None]
source_model=GestureCNN(**ck['model_config']).to(device);source_model.load_state_dict(ck['model_state_dict']);source_model.eval()
args=SimpleNamespace(num_classes=len(labels),label_mode='multiclass',filter_K=16,oftta_prior_min=.1,oftta_prior_max=.99);tta=OFTTA(args,deepcopy(source_model),optimizer=None,steps=1,episodic=False).to(device)
ys=[];source=[];adapted=[];rows=[]
for start in range(0,len(order),64):
    j=order[start:start+64];x=(torch.tensor(X[j],device=device)-mean)/std
    with torch.no_grad(): s=source_model(x).argmax(1).cpu().tolist();a=tta(x).argmax(1).cpu().tolist()
    for k,si,ai in zip(j,s,a):
        # y is recorded only now, after both predictions; it was not passed to the models.
        ys.append(int(Y[k]));source.append(si);adapted.append(ai);rows.append({**M[k],'true_label':labels[int(Y[k])],'source_prediction':labels[si],'oftta_prediction':labels[ai]})
out=ROOT/f'outputs/{cli.participant}_game_order_oftta';out.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
sm=compute_metrics(ys,source,labels);om=compute_metrics(ys,adapted,labels);summary={'participant':cli.participant,'target_csv':target.name,'source_model':f'strict_loso/source_model_{cli.participant}.pth','source_participants':ck['source_participants'],'target_labels_used_for_adaptation':False,'target_windows':len(ys),'source':sm,'oftta':om,'delta_accuracy':om['accuracy']-sm['accuracy'],'delta_macro_f1':om['macro_f1']-sm['macro_f1'],'batch_size':64,'window_samples':60,'window_seconds':1.0};dump_json(summary,out/'summary.json');print(json.dumps(summary,indent=2))
