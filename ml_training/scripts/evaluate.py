import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,numpy as np,pandas as pd,torch,matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import ConfusionMatrixDisplay
from src.utils import ROOT, dump_json
from src.dataset import WindowDataset
from src.model import GestureCNN
from src.metrics import compute_metrics, report, matrix
p=argparse.ArgumentParser();p.add_argument('--checkpoint',default=ROOT/'checkpoints/best_model.pth');a=p.parse_args(); ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); labels=[x for x,_ in sorted(ck['label_map'].items(),key=lambda x:x[1])]
z=np.load(ROOT/'data/processed/windows.npz'); M=pd.read_csv(ROOT/'data/processed/window_metadata.csv').to_dict('records'); ix=np.array([m['split']=='test' for m in M]); ds=WindowDataset(z['X'][ix],z['Y'][ix],[m for m in M if m['split']=='test'],ck['normalization']['mean'],ck['normalization']['std'],True); model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval(); rows=[]
for i in range(len(ds)):
 x,y,m=ds[i]
 with torch.no_grad(): prob=torch.softmax(model(x.unsqueeze(0)),1)[0]; pred=int(prob.argmax())
 rows.append({**m,'true_label':labels[int(y)],'true_label_id':int(y),'predicted_label':labels[pred],'predicted_label_id':pred,'confidence':float(prob[pred])})
df=pd.DataFrame(rows); df.to_csv(ROOT/'outputs/predictions.csv',index=False); y=df.true_label_id.to_numpy(); q=df.predicted_label_id.to_numpy(); metrics=compute_metrics(y,q,labels); dump_json(metrics,ROOT/'outputs/test_metrics.json'); (ROOT/'outputs/classification_report.txt').write_text(report(y,q,labels)); cm=matrix(y,q,labels); fig,ax=plt.subplots(figsize=(6,6)); ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,xticks_rotation=45,colorbar=False);fig.tight_layout();fig.savefig(ROOT/'outputs/confusion_matrix.png');
examples=ROOT/'outputs/misclassified_examples'; examples.mkdir(exist_ok=True)
for true,pred in [('cast','pull'),('pull','cast'),('reel','still'),('still','reel'),('ignore','cast'),('ignore','pull'),('cast','ignore'),('pull','ignore')]:
 for row_i in df.index[(df.true_label==true)&(df.predicted_label==pred)][:3]:
  x=ds[int(row_i)][0].numpy(); fig,ax=plt.subplots(2,1,figsize=(8,4),sharex=True); ax[0].plot(x[:3].T);ax[0].set_ylabel('normalized acc');ax[1].plot(x[3:].T);ax[1].set_ylabel('normalized gyro');ax[1].set_xlabel('sample');fig.suptitle(f'{true} → {pred} #{row_i}');fig.tight_layout();fig.savefig(examples/f'{true}_to_{pred}_{row_i}.png');plt.close(fig)
for col,path in [('participant',ROOT/'outputs/per_participant_metrics.csv'),('session',ROOT/'outputs/per_session_metrics.csv')]:
 r=[]
 for k,g in df.groupby(col): r.append({col:k,'windows':len(g),**compute_metrics(g.true_label_id,g.predicted_label_id,labels)})
 pd.DataFrame([{k:v for k,v in x.items() if k!='per_class'} for x in r]).to_csv(path,index=False)
pairs=[('cast','pull'),('pull','cast'),('reel','still'),('still','reel')]; metrics['focused_misclassifications']={f'{a}->{b}':{'count':int(((df.true_label==a)&(df.predicted_label==b)).sum()),'rate_of_true':float(((df.true_label==a)&(df.predicted_label==b)).sum()/max(1,(df.true_label==a).sum()))} for a,b in pairs}; dump_json(metrics,ROOT/'outputs/test_metrics.json'); print(json.dumps(metrics,indent=2))
