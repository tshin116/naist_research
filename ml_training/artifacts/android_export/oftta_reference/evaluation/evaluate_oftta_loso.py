import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'WESAD_TTA'))
import argparse, json, numpy as np, pandas as pd, torch
from copy import deepcopy
from types import SimpleNamespace
from src.utils import ROOT, dump_json
from src.model import GestureCNN
from TTA.adapt_algorithm.oftta import OFTTA
from src.metrics import compute_metrics

parser=argparse.ArgumentParser();parser.add_argument('--strict-loso',action='store_true');args=parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
z = np.load(ROOT/'data/processed/windows.npz'); X, Y = z['X'], z['Y']
meta = pd.read_csv(ROOT/'data/processed/window_metadata.csv')
labels = [x for x,_ in sorted(json.load(open(ROOT/'artifacts/label_map.json')).items(), key=lambda v:v[1])]
checkpoint_dir=ROOT/'outputs'/('strict_loso' if args.strict_loso else 'loso')
out = ROOT/'outputs'/('oftta_strict_loso' if args.strict_loso else 'oftta_loso'); out.mkdir(parents=True, exist_ok=True)
rows=[]; all_source=[]; all_oftta=[]; all_true=[]
for p in sorted(meta.participant.unique()):
    filename=f'source_model_{p}.pth' if args.strict_loso else f'best_model_{p}.pth'
    ck=torch.load(checkpoint_dir/filename,map_location=device,weights_only=False)
    model=GestureCNN(**ck['model_config']).to(device); model.load_state_dict(ck['model_state_dict']); model.eval()
    idx=np.where(meta.participant.to_numpy()==p)[0]; idx=idx[np.argsort(meta.iloc[idx].end_timestamp.to_numpy())]
    mean=torch.tensor(ck['normalization']['mean'],device=device)[:,None]; std=torch.tensor(ck['normalization']['std'],device=device)[:,None]
    # Source is evaluated before adaptation; OFTTA sees the same unlabeled stream.
    source=[]; adapted=[]; true=[]
    # Use the repository's WESAD 1D-CNN OFTTA implementation directly.
    tta_args=SimpleNamespace(num_classes=len(labels),label_mode='multiclass',filter_K=16,oftta_prior_min=0.1,oftta_prior_max=0.99)
    tta=OFTTA(tta_args, deepcopy(model), optimizer=None, steps=1, episodic=False).to(device)
    for start in range(0,len(idx),64):
        j=idx[start:start+64]; x=(torch.tensor(X[j],device=device)-mean)/std; y=Y[j]
        with torch.no_grad(): source.extend(model(x).argmax(1).cpu().tolist()); adapted.extend(tta(x).argmax(1).cpu().tolist())
        true.extend(y.tolist())
    sm=compute_metrics(true,source,labels); om=compute_metrics(true,adapted,labels)
    dump_json({'participant':p,'source':sm,'oftta':om,'delta_macro_f1':om['macro_f1']-sm['macro_f1'],'delta_accuracy':om['accuracy']-sm['accuracy']},out/f'{p}.json')
    rows.append({'participant':p,'windows':len(true),'source_accuracy':sm['accuracy'],'oftta_accuracy':om['accuracy'],'delta_accuracy':om['accuracy']-sm['accuracy'],'source_macro_f1':sm['macro_f1'],'oftta_macro_f1':om['macro_f1'],'delta_macro_f1':om['macro_f1']-sm['macro_f1']})
    all_true+=true; all_source+=source; all_oftta+=adapted
df=pd.DataFrame(rows);df.to_csv(out/'per_participant_comparison.csv',index=False)
summary={'source_pooled':compute_metrics(all_true,all_source,labels),'oftta_pooled':compute_metrics(all_true,all_oftta,labels),'mean_per_participant_delta_macro_f1':float(df.delta_macro_f1.mean()),'mean_per_participant_delta_accuracy':float(df.delta_accuracy.mean()),'filter_k':16,'batch_size':64,'adaptation':'continual chronological WESAD_TTA OFTTA; no target labels'}
dump_json(summary,out/'summary.json');print(df.to_string(index=False));print(json.dumps(summary,indent=2))
