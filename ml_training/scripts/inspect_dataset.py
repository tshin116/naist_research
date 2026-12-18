import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json, pandas as pd, matplotlib.pyplot as plt
from src.utils import load_config, ROOT, dump_json
from src.preprocessing import quality_summary
p=argparse.ArgumentParser(); p.add_argument('--config'); a=p.parse_args(); cfg=load_config(a.config); s=quality_summary(cfg); out=ROOT/'outputs'; out.mkdir(exist_ok=True); dump_json(s,out/'dataset_summary.json')
pd.DataFrame(s['files']).drop(columns=['labels']).to_csv(out/'dataset_summary.csv',index=False)
plt.figure(figsize=(8,4)); plt.bar(s['label_sample_counts'].keys(),s['label_sample_counts'].values()); plt.ylabel('samples'); plt.tight_layout(); plt.savefig(out/'label_distribution.png'); plt.close()
plt.figure(figsize=(8,4)); plt.bar([x['source_file'][:16] for x in s['files']],[x['estimated_hz'] for x in s['files']]); plt.xticks(rotation=45,ha='right'); plt.ylabel('estimated Hz'); plt.tight_layout(); plt.savefig(out/'sampling_rate_distribution.png'); plt.close()
print(json.dumps(s,indent=2))
