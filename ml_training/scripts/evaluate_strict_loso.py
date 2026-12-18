"""Strict LOSO: train on all N-1 source participants, never use target labels in training/TTA."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from src.utils import ROOT, load_config, seed_everything, device_info, dump_json
from src.dataset import WindowDataset
from src.model import GestureCNN
from src.metrics import compute_metrics, report

parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--test-participant');args=parser.parse_args()
cfg=load_config();device,info=device_info();print(info)
z=np.load(ROOT/'data/processed/windows.npz');X,Y=z['X'],z['Y'];meta=pd.read_csv(ROOT/'data/processed/window_metadata.csv').to_dict('records')
labels=[x for x,_ in sorted(json.load(open(ROOT/'artifacts/label_map.json')).items(),key=lambda v:v[1])]; parts=sorted({m['participant'] for m in meta})
selected=[args.test_participant] if args.test_participant else parts
if any(p not in parts for p in selected):raise ValueError('unknown participant')
out=ROOT/'outputs'/'strict_loso';out.mkdir(parents=True,exist_ok=True); folds=[];all_y=[];all_p=[]
for fold,test_p in enumerate(selected):
    source_p=[p for p in parts if p!=test_p]; part=np.array([m['participant'] for m in meta]);tr=np.isin(part,source_p);te=part==test_p
    mean=X[tr].mean(axis=(0,2));std=np.maximum(X[tr].std(axis=(0,2)),1e-6)
    train=WindowDataset(X[tr],Y[tr],[],mean,std); test=WindowDataset(X[te],Y[te],[m for m,k in zip(meta,te) if k],mean,std,True)
    seed_everything(cfg['training']['random_seed']+parts.index(test_p),cfg['training'].get('deterministic',False));model=GestureCNN(**cfg['model']).to(device)
    count=np.bincount(Y[tr],minlength=len(labels));weight=count.sum()/np.maximum(count,1)/len(labels);loss=nn.CrossEntropyLoss(weight=torch.tensor(weight,dtype=torch.float32,device=device));opt=torch.optim.AdamW(model.parameters(),lr=cfg['training']['learning_rate'],weight_decay=cfg['training']['weight_decay'])
    loader=DataLoader(train,batch_size=cfg['training']['batch_size'],shuffle=True,num_workers=0)
    model.train()
    for _ in range(args.epochs):
        for x,y in loader:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True);l=loss(model(x),y);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['training']['gradient_clipping']);opt.step()
    model.eval();ys=[];ps=[]
    # Target labels are only accumulated after each prediction; no target y is fed to the model.
    ordered=sorted(range(len(test)),key=lambda i:test.metadata[i]['end_timestamp'])
    with torch.no_grad():
        for i in ordered:
            x,y,_=test[i];ps.append(int(model(x.unsqueeze(0).to(device)).argmax(1).cpu()));ys.append(int(y))
    metric=compute_metrics(ys,ps,labels);fold_data={'test_participant':test_p,'source_participants':source_p,'fixed_epochs':args.epochs,'windows':len(ys),'metrics':metric,'normalization':{'mean':mean.tolist(),'std':std.tolist()}}
    dump_json(fold_data,out/f'fold_{test_p}.json');torch.save({'model_state_dict':model.state_dict(),'model_config':cfg['model'],'label_map':dict(zip(labels,range(len(labels))),),'normalization':fold_data['normalization'],'test_participant':test_p,'source_participants':source_p,'fixed_epochs':args.epochs},out/f'source_model_{test_p}.pth')
    folds.append({'test_participant':test_p,'source_participants':','.join(source_p),'fixed_epochs':args.epochs,'windows':len(ys),**{k:metric[k] for k in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']}});all_y+=ys;all_p+=ps;print(test_p,metric['macro_f1'])
if args.test_participant:raise SystemExit(0)
df=pd.DataFrame(folds);df.to_csv(out/'fold_metrics.csv',index=False);summary=compute_metrics(all_y,all_p,labels);summary['mean_fold_macro_f1']=float(df.macro_f1.mean());summary['std_fold_macro_f1']=float(df.macro_f1.std(ddof=1));summary['protocol']='strict LOSO: 6 source participants supervised training; held-out target labels only used after prediction for metrics';summary['fixed_epochs']=args.epochs;dump_json(summary,out/'summary.json');(out/'classification_report.txt').write_text(report(all_y,all_p,labels));print(json.dumps(summary,indent=2))
