"""Run CASE strict-online selector experiments for arousal or valence."""
from __future__ import annotations
import argparse, copy, csv, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, yaml

ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT.parent/'WESAD_TTA'))
from models.cnn1d import StressCNN1D
from case_selector.data import load_all, subjects
from case_selector.experiments import train_source,train_projector,train_gradient_g,train_ema_g,evaluate_affine,evaluate_ema

def write(path,x): path.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def save_result(out,prefix,res):
    write(out/f'{prefix}_{res.method}.json',{'accuracy':res.accuracy,'macro_f1':res.macro_f1,'precision':res.precision,'recall':res.recall,'f1':res.f1,'confusion':res.confusion})
    with open(out/f'{prefix}_{res.method}_diag.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=res.diagnostics[0]);w.writeheader();w.writerows(res.diagnostics)
    np.savez_compressed(out/f'{prefix}_{res.method}_trace.npz',**res.trace)

def choose_b(all_subjects,c): return all_subjects[(all_subjects.index(c)+1)%len(all_subjects)]
def set_seed(seed): np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None

def run_fold(cfg,data,c,out,resume):
    b=choose_b(list(data),c); a=[s for s in data if s not in {b,c}]; out.mkdir(parents=True,exist_ok=True)
    if resume and (out/'summary.csv').exists(): return list(csv.DictReader(open(out/'summary.csv')))
    dev=torch.device('cuda' if cfg.device=='auto' and torch.cuda.is_available() else cfg.device); set_seed(cfg.seed)
    source=train_source(StressCNN1D,data,a,cfg,dev); ref=copy.deepcopy(source).eval(); p=train_projector(ref,data,a,cfg,dev); g,gn=train_gradient_g(ref,p,source,data[b],cfg,dev); ema_g,ema_gn=train_ema_g(ref,p,source,data[b],cfg,dev)
    torch.save({'state':source.state_dict(),'A':a,'B':b,'C':c},out/'source.pt');torch.save({'state':p.state_dict()},out/'projector.pt');torch.save({'state':g.state_dict()},out/'gradient_g.pt');torch.save({'state':ema_g.state_dict()},out/'ema_g.pt')
    rows=[]
    for method in ('source','norm','full','random','g'):
        if method=='random':
            trials=[]
            for seed in cfg.random_seeds:
                trial=copy.copy(cfg);trial.seed=seed;trials.append(evaluate_affine('random',source,ref,p,g,data[c],trial,dev))
            result=trials[0];result.method='random';result.macro_f1=float(np.mean([r.macro_f1 for r in trials]));result.accuracy=float(np.mean([r.accuracy for r in trials]))
        else: result=evaluate_affine(method,source,ref,p,g,data[c],cfg,dev)
        save_result(out,'affine',result);rows.append({'task':cfg.task,'C':c,'B':b,'series':'affine','method':result.method,'accuracy':result.accuracy,'macro_f1':result.macro_f1,'g_meta_grad':gn})
    for method in ('ema_all','ema_random','ema_g'):
        result=evaluate_ema(method,source,ref,p,ema_g,data[c],cfg,dev);save_result(out,'ema',result);rows.append({'task':cfg.task,'C':c,'B':b,'series':'ema','method':method,'accuracy':result.accuracy,'macro_f1':result.macro_f1,'g_meta_grad':ema_gn})
    # Frequency experiment: eight-window prediction; prior 64-window updates, intervals 64/32/8.
    for interval in (64,32,8):
      for method in ('norm','full','random','g'):
        r=evaluate_affine(method,source,ref,p,g,data[c],cfg,dev,infer_batch=8,update_interval=interval);save_result(out,f'freq{interval}',r);rows.append({'task':cfg.task,'C':c,'B':b,'series':f'freq{interval}','method':method,'accuracy':r.accuracy,'macro_f1':r.macro_f1,'g_meta_grad':gn})
    with open(out/'summary.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    write(out/'split.json',{'A':a,'B':b,'C':c,'config':vars(cfg),'strict_preprocessing':'initial raw calibration clipping + initial 64-window MinMax'})
    return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'cfg/case_selector.yaml'));p.add_argument('--task',choices=['arousal','valence'],required=True);p.add_argument('--all-folds',action='store_true');p.add_argument('--subject');p.add_argument('--run-dir',required=True);a=p.parse_args();cfg=SimpleNamespace(**yaml.safe_load(open(a.config)));cfg.task=a.task;data=load_all(cfg);targets=list(data) if a.all_folds else [a.subject or list(data)[0]];root=Path(a.run_dir);root.mkdir(parents=True,exist_ok=True);write(root/'config.json',{'config':vars(cfg),'targets':targets})
 rows=[]
 for c in targets: rows+=run_fold(cfg,data,c,root/f'fold_C{c}_B{choose_b(list(data),c)}',True);print('completed',cfg.task,c)
 with open(root/'all_summary.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
