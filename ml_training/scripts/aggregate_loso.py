import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, pandas as pd
from src.utils import ROOT, dump_json
from src.metrics import compute_metrics, report

out = ROOT / 'outputs' / 'loso'
rows = [json.load(open(p)) for p in sorted(out.glob('fold_*.json'))]
if len(rows) != 7:
    raise RuntimeError(f'Expected 7 completed folds, found {len(rows)}')
df = pd.DataFrame(rows).sort_values('fold')
df.to_csv(out / 'fold_metrics.csv', index=False)
pred = pd.concat([pd.read_csv(out / f'predictions_{p}.csv') for p in df.test_participant], ignore_index=True)
labels = ['still', 'cast', 'reel', 'pull']
summary = compute_metrics(pred.true_label_id, pred.predicted_label_id, labels)
keys = ['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']
summary['mean_fold_metrics'] = {k: float(df[k].mean()) for k in keys}
summary['std_fold_metrics'] = {k: float(df[k].std(ddof=1)) for k in keys}
dump_json(summary, out / 'loso_summary.json')
(out / 'aggregate_classification_report.txt').write_text(report(pred.true_label_id, pred.predicted_label_id, labels))
print(json.dumps(summary, indent=2))
