import sys,json, numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT,load_config,device_info
from src.dataset import WindowDataset
from src.model import GestureCNN
from src.metrics import compute_metrics
cfg=load_config(); device,_=device_info(); z=np.load(ROOT/'data/processed/windows.npz'); X,Y=z['X'],z['Y']; meta=pd.read_csv(ROOT/'data/processed/window_metadata.csv').to_dict('records'); labels=['still','cast','reel','pull']; out=[]
for tp in sorted({m['participant'] for m in meta}):
 msk=np.array([m['participant']==tp for m in meta]); ck=torch.load(ROOT/'outputs/strict_loso'/f'source_model_{tp}.pth',map_location=device,weights_only=False); ds=WindowDataset(X[msk],Y[msk],[m for m,k in zip(meta,msk) if k],np.array(ck['normalization']['mean']),np.array(ck['normalization']['std']),True); model=GestureCNN(**ck['model_config']).to(device); model.load_state_dict(ck['model_state_dict']); model.eval(); probs=[]; ys=[]
 with torch.no_grad():
  for i in sorted(range(len(ds)),key=lambda i:ds.metadata[i]['end_timestamp']):
   x,y,_=ds[i]; probs.append(torch.softmax(model(x[None].to(device)),1).cpu().numpy()[0]); ys.append(int(y))
 for th in [0.8,0.9]:
  p=[]
  for q in probs:
   k=int(np.argmax(q)); p.append(k if k!=3 or q[k]>=th else int(np.argsort(q[:3])[-1]))
  met=compute_metrics(ys,p,labels); pull=met['per_class']['pull']; out.append({'participant':tp,'threshold':th,'accuracy':met['accuracy'],'macro_f1':met['macro_f1'],'pull_precision':pull['precision'],'pull_recall':pull['recall'],'pull_f1':pull['f1']})
df=pd.DataFrame(out); df.to_csv(ROOT/'outputs/strict_loso/pull_threshold_comparison.csv',index=False); print(df.to_string(index=False)); print(df.groupby('threshold').mean(numeric_only=True))
