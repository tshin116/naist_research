import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,torch,pandas as pd
from src.utils import ROOT,load_config
from src.preprocessing import _canonicalize,resample_group,make_windows
from src.model import GestureCNN
p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--checkpoint',default=ROOT/'checkpoints/best_model.pth');p.add_argument('--config');a=p.parse_args();cfg=load_config(a.config);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); d=_canonicalize(pd.read_csv(a.csv),cfg,a.csv); g=resample_group(d,cfg); X,Y,M=make_windows([g],cfg,ck['label_map']); model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval();mean=torch.tensor(ck['normalization']['mean'])[:,None];std=torch.tensor(ck['normalization']['std'])[:,None];labels=[x for x,_ in sorted(ck['label_map'].items(),key=lambda x:x[1])]; rows=[]
for x,m in zip(X,M):
 with torch.no_grad(): p=torch.softmax(model(((torch.tensor(x)-mean)/std).unsqueeze(0).float()),1)[0]; k=int(p.argmax())
 rows.append({'timestamp':m['end_timestamp'],'predicted_label':labels[k],'confidence':float(p[k]),'true_label':m['label']})
pd.DataFrame(rows).to_csv(ROOT/'outputs/inference_predictions.csv',index=False)
