import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,pandas as pd
from src.utils import ROOT,dump_json
out=ROOT/'outputs'/'strict_loso';folds=[json.load(open(p)) for p in sorted(out.glob('fold_*.json'))]
if len(folds)!=7:raise RuntimeError(f'expected 7 folds, found {len(folds)}')
rows=[]
for x in folds:rows.append({'test_participant':x['test_participant'],'source_participants':','.join(x['source_participants']),'fixed_epochs':x['fixed_epochs'],'windows':x['windows'],**{k:x['metrics'][k] for k in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']}})
df=pd.DataFrame(rows).sort_values('test_participant');df.to_csv(out/'fold_metrics.csv',index=False)
summary={'mean_fold_metrics':{k:float(df[k].mean()) for k in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']},'std_fold_metrics':{k:float(df[k].std(ddof=1)) for k in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']},'protocol':'strict LOSO: train all six non-target participants; target labels used only after predictions for evaluation','fixed_epochs':int(df.fixed_epochs.iloc[0])};dump_json(summary,out/'summary.json');print(json.dumps(summary,indent=2));print(df.to_string(index=False))
