import sys,json,numpy as np,pandas as pd,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT,load_config,device_info
from src.dataset import WindowDataset
from src.model import GestureCNN
cfg=load_config();dev,_=device_info();z=np.load(ROOT/'data/processed/windows.npz');X,Y=z['X'],z['Y'];meta=pd.read_csv(ROOT/'data/processed/window_metadata.csv').to_dict('records'); rows=[]
for tp in sorted({m['participant'] for m in meta}):
 mask=np.array([m['participant']==tp for m in meta]); ck=torch.load(ROOT/'outputs/strict_loso'/f'source_model_{tp}.pth',map_location=dev,weights_only=False); ds=WindowDataset(X[mask],Y[mask],[m for m,k in zip(meta,mask) if k],np.array(ck['normalization']['mean']),np.array(ck['normalization']['std']),True); model=GestureCNN(**ck['model_config']).to(dev);model.load_state_dict(ck['model_state_dict']);model.eval(); seq=[]
 with torch.no_grad():
  for i in sorted(range(len(ds)),key=lambda i:ds.metadata[i]['end_timestamp']):
   x,y,_=ds[i]; pred=int(model(x[None].to(dev)).argmax(1));seq.append((int(y),pred,ds.metadata[i]['end_timestamp']))
 true=np.array([a for a,b,t in seq]);pred=np.array([b for a,b,t in seq]);i=0
 while i<len(true):
  if true[i]==3:
   s=i
   while i<len(true) and true[i]==3:i+=1
   e=i; before=pred[max(0,s-30):s];after=pred[e:min(len(pred),e+30)]; rows.append({'participant':tp,'true_pull_windows':e-s,'pred_pull_in_30_before':int((before==3).sum()),'pred_pull_in_true':int((pred[s:e]==3).sum()),'pred_pull_in_30_after':int((after==3).sum())})
  else:i+=1
df=pd.DataFrame(rows);df.to_csv(ROOT/'outputs/strict_loso/pull_boundary_summary.csv',index=False);print(df.groupby('participant').sum(numeric_only=True).to_string());print('\nmean per segment\n',df.mean(numeric_only=True))
