import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from src.utils import ROOT,load_config
from src.preprocessing import _canonicalize,resample_group,make_windows
from src.model import GestureCNN
from sklearn.metrics import precision_score,recall_score,f1_score
cfg=load_config();cfg['data']['quality_filter']={};target=next(ROOT.parent.glob('M1GP/dataset/collection_hida_game_order_*.csv'));ck=torch.load(ROOT/'outputs/strict_loso/source_model_hida.pth',map_location='cpu',weights_only=False);d=_canonicalize(pd.read_csv(target),cfg,target);g=resample_group(d,cfg);X,Y,M=make_windows([g],cfg,ck['label_map']);mean=np.asarray(ck['normalization']['mean'])[:,None];std=np.asarray(ck['normalization']['std'])[:,None];model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval()
with torch.no_grad():prob=torch.softmax(model(torch.tensor((X-mean)/std).float()),1).numpy()
labels=['still','cast','reel','pull'];base=prob.argmax(1);rows=[]
for t in np.arange(.25,.91,.05):
 pred=base.copy();pull=(prob[:,3]>=t);pred[(base==3)&~pull]=0
 rows.append({'pull_threshold':round(float(t),2),'overall_accuracy':float((pred==Y).mean()),'pull_precision':precision_score(Y==3,pred==3,zero_division=0),'pull_recall':recall_score(Y==3,pred==3,zero_division=0),'pull_f1':f1_score(Y==3,pred==3,zero_division=0),'pull_predictions':int((pred==3).sum())})
out=ROOT/'outputs'/'pull_cast_analysis';pd.DataFrame(rows).to_csv(out/'pull_threshold_sweep.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
