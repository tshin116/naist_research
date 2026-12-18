import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json, numpy as np
from src.utils import load_config, ROOT, dump_json, CHANNELS
from src.preprocessing import preprocess
p=argparse.ArgumentParser();p.add_argument('--config');a=p.parse_args();cfg=load_config(a.config)
X,Y,M,L=preprocess(cfg,ROOT/'data/processed',ROOT/'artifacts')
# participant-exclusive deterministic split
participants=sorted({m['participant'] for m in M}); rng=np.random.default_rng(cfg['training']['random_seed']); rng.shuffle(participants)
n=len(participants); nt=max(1,round(n*cfg['split']['train_ratio'])); nv=max(1,round(n*cfg['split']['validation_ratio']));
if nt+nv>=n: nt=n-2; nv=1
sets={'train':participants[:nt],'validation':participants[nt:nt+nv],'test':participants[nt+nv:]}; split=[]
for m in M:
    s=next(k for k,v in sets.items() if m['participant'] in v);m['split']=s;split.append(s)
for m in M: m['split']=next(k for k,v in sets.items() if m['participant'] in v)
import pandas as pd; pd.DataFrame(M).to_csv(ROOT/'data/processed/window_metadata.csv',index=False)
counts={k:int(sum(x==k for x in split)) for k in sets}; cd={k:{lab:int(sum(Y[i]==lid and split[i]==k for i in range(len(Y)))) for lab,lid in L.items()} for k in sets}
manifest={'split_strategy':'participant','train_participants':sets['train'],'validation_participants':sets['validation'],'test_participants':sets['test'],'train_sessions':sorted({m['session'] for m in M if m['split']=='train'}),'validation_sessions':sorted({m['session'] for m in M if m['split']=='validation'}),'test_sessions':sorted({m['session'] for m in M if m['split']=='test'}),'window_counts':counts,'class_distribution':cd}
dump_json(manifest,ROOT/'artifacts/split_manifest.json')
train=X[np.array(split)=='train']; mean=train.mean(axis=(0,2)); std=np.maximum(train.std(axis=(0,2)),1e-6)
norm={'channel_order':CHANNELS,'mean':mean.tolist(),'std':std.tolist(),'sampling_rate':cfg['data']['target_sampling_rate'],'window_samples':cfg['window']['window_samples'],'window_seconds':cfg['window']['window_seconds'],'stride_samples':cfg['window']['stride_samples']}; dump_json(norm,ROOT/'artifacts/normalization.json')
print(json.dumps({'windows':len(Y),'manifest':manifest,'normalization':norm},indent=2))
