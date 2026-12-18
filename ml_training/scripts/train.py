import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, csv, json, time, logging, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from torch import nn
from src.utils import load_config, ROOT, seed_everything, device_info, dump_json
from src.dataset import WindowDataset
from src.model import GestureCNN, parameter_count
from src.metrics import compute_metrics
def run(model,loader,loss,device,labels,opt=None,amp=False,clip=1.):
    train=opt is not None; model.train(train); total=0.; yy=[]; pp=[]; scaler=torch.amp.GradScaler('cuda',enabled=amp)
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        if train: opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',enabled=amp): z=model(x); l=loss(z,y)
        if train:
            scaler.scale(l).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),clip); scaler.step(opt); scaler.update()
        total+=l.item()*len(y); yy+=y.cpu().tolist(); pp+=z.argmax(1).detach().cpu().tolist()
    return total/len(yy),compute_metrics(yy,pp,labels)
p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--sanity-check',action='store_true');a=p.parse_args();cfg=load_config(a.config); seed_everything(cfg['training']['random_seed'],cfg['training'].get('deterministic',False)); device,di=device_info(); print(di)
z=np.load(ROOT/'data/processed/windows.npz'); X,Y=z['X'],z['Y']; M=pd.read_csv(ROOT/'data/processed/window_metadata.csv').to_dict('records'); norm=json.load(open(ROOT/'artifacts/normalization.json')); labels=[x for x,_ in sorted(json.load(open(ROOT/'artifacts/label_map.json')).items(),key=lambda x:x[1])]; splits=np.array([m['split'] for m in M]); tc=cfg['training'];
sets={k:WindowDataset(X[splits==k],Y[splits==k],[m for m in M if m['split']==k],norm['mean'],norm['std']) for k in ['train','validation','test']}; kw={'batch_size':tc['batch_size'],'num_workers':tc['num_workers'],'pin_memory':device.type=='cuda','persistent_workers':tc['num_workers']>0}; loaders={'train':DataLoader(sets['train'],shuffle=True,**kw),'validation':DataLoader(sets['validation'],shuffle=False,**kw)}
count=np.bincount(Y[splits=='train'],minlength=len(labels)); weights=count.sum()/np.maximum(count,1)/len(labels) if tc['use_class_weights'] else np.ones(len(labels)); loss=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device)); model=GestureCNN(**cfg['model']).to(device); print('parameters=',parameter_count(model),'class_weights=',weights.tolist())
opt=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay']); amp=tc['mixed_precision'] and device.type=='cuda'
if a.sanity_check:
    small=DataLoader(torch.utils.data.Subset(sets['train'],range(min(len(sets['train']),tc['batch_size']*2))),batch_size=tc['batch_size'],shuffle=True); best=0
    for i in range(200):
        _,m=run(model,small,loss,device,labels,opt,amp,tc['gradient_clipping']); best=max(best,m['accuracy'])
        if best>.95: break
    print(json.dumps({'sanity_steps':i+1,'accuracy':best}));
    if best<.90: raise RuntimeError('Sanity check failed: inspect input, labels, normalization, logits and DataLoader.')
    raise SystemExit(0)
history=[]; best=-1; patience=0; log=ROOT/'outputs/train.log'; logging.basicConfig(filename=log,filemode='w',level=logging.INFO)
for epoch in range(1,tc['max_epochs']+1):
    t=time.time(); tl,tm=run(model,loaders['train'],loss,device,labels,opt,amp,tc['gradient_clipping']); vl,vm=run(model,loaders['validation'],loss,device,labels,None,amp,tc['gradient_clipping']); mem=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else 0
    r={'epoch':epoch,'train_loss':tl,'train_accuracy':tm['accuracy'],'train_macro_f1':tm['macro_f1'],'validation_loss':vl,'validation_accuracy':vm['accuracy'],'validation_macro_f1':vm['macro_f1'],'learning_rate':opt.param_groups[0]['lr'],'epoch_duration_seconds':time.time()-t,'gpu_memory_mb':mem}; history.append(r); print(r); logging.info(json.dumps(r))
    ck={'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':None,'epoch':epoch,'best_validation_macro_f1':max(best,vm['macro_f1']),'model_config':cfg['model'],'training_config':tc,'label_map':json.load(open(ROOT/'artifacts/label_map.json')),'normalization':norm,'split_manifest':json.load(open(ROOT/'artifacts/split_manifest.json')),'class_weights':weights.tolist(),'random_seed':tc['random_seed'],'pytorch_version':torch.__version__}
    torch.save(ck,ROOT/'checkpoints/last_model.pth')
    if vm['macro_f1']>best: best=vm['macro_f1']; patience=0; torch.save(ck,ROOT/'checkpoints/best_model.pth')
    else: patience+=1
    if patience>=tc['early_stopping_patience']: break
pd.DataFrame(history).to_csv(ROOT/'outputs/training_history.csv',index=False)
import matplotlib.pyplot as plt; h=pd.DataFrame(history); fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].plot(h.epoch,h.train_loss,label='train');ax[0].plot(h.epoch,h.validation_loss,label='validation');ax[0].set_title('loss');ax[1].plot(h.epoch,h.train_macro_f1,label='train');ax[1].plot(h.epoch,h.validation_macro_f1,label='validation');ax[1].set_title('macro-F1');[x.legend() for x in ax];fig.tight_layout();fig.savefig(ROOT/'outputs/training_curves.png')
