import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.utils import ROOT

participants=['hida','jian','marko','shinsaku','takaki','tanigaki','yamashita'];rows=[]
for p in participants:
    s=json.load(open(ROOT/f'outputs/{p}_game_order_oftta/summary.json'))
    rows.append({'participant':p,'windows':s['target_windows'],'source_accuracy':s['source']['accuracy'],'oftta_accuracy':s['oftta']['accuracy'],'delta_accuracy':s['delta_accuracy'],'source_macro_f1':s['source']['macro_f1'],'oftta_macro_f1':s['oftta']['macro_f1'],'delta_macro_f1':s['delta_macro_f1']})
df=pd.DataFrame(rows);df.to_csv(ROOT/'outputs/game_order_oftta_comparison.csv',index=False)
lines=['# Game-order stream: strict LOSO Source vs OFTTA','', '## Protocol','', '- Each target stream is a derived, chronological sequence of 8 cycles: `still → cast → still → reel → still → pull → still`.','- For target participant *p*, `source_model_p.pth` was trained with labels from all other six participants only.','- Target labels were not passed to Source, OFTTA, batch-statistic mixing, or support updates; they were read only after prediction for metrics.','- OFTTA: WESAD_TTA `BatchNorm1d` OFTTA, chronological continual adaptation, batch size 64, 60 samples / 1.0-second causal window, 0.1-second stride.','', '## Per-participant results','', '| Target | Windows | Source Acc. | OFTTA Acc. | Δ Acc. | Source Macro-F1 | OFTTA Macro-F1 | Δ Macro-F1 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['participant']} | {r['windows']} | {r['source_accuracy']:.4f} | {r['oftta_accuracy']:.4f} | {r['delta_accuracy']:+.4f} | {r['source_macro_f1']:.4f} | {r['oftta_macro_f1']:.4f} | {r['delta_macro_f1']:+.4f} |")
lines += ['', '## Mean across seven participants','', f"- Source accuracy: {df.source_accuracy.mean():.4f}", f"- OFTTA accuracy: {df.oftta_accuracy.mean():.4f}",f"- Mean accuracy change: {df.delta_accuracy.mean():+.4f}",f"- Source macro-F1: {df.source_macro_f1.mean():.4f}",f"- OFTTA macro-F1: {df.oftta_macro_f1.mean():.4f}",f"- Mean macro-F1 change: {df.delta_macro_f1.mean():+.4f}",'', '## Interpretation','', f"OFTTA improved macro-F1 for {', '.join(df.loc[df.delta_macro_f1>0,'participant'])}; it decreased for {', '.join(df.loc[df.delta_macro_f1<=0,'participant'])}.", 'These game-order streams are derived from each participant’s recorded labelled segments, so they are an online-ordering stress test rather than independently collected gameplay sessions.']
path=ROOT/'outputs/game_order_oftta_report.md';path.write_text('\n'.join(lines)+'\n');print(path)
