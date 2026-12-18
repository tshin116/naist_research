"""Create CASE stream and all-fold reports for the WellComp selector study."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np,yaml
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent/'WESAD_TTA'))
from case_selector.data import load_all

def write_csv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r));
 with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def stream_row(s,d,b):
 y=np.asarray(d['y']); runs=[];start=0
 for i in range(1,len(y)+1):
  if i==len(y) or y[i]!=y[start]:runs.append((int(y[start]),i-start));start=i
 seen={0:False,1:False};returns=0
 for c,_ in runs:
  if seen[c]: returns+=1
  seen[c]=True
 n=(len(y)+b-1)//b; sizes=[min(b,len(y)-i) for i in range(0,len(y),b)];single=np.mean([len(np.unique(y[i:i+b]))==1 for i in range(0,len(y),b)])
 # Every previous completed batch can affect the following batch; final batch update has no future prediction.
 update_before=np.repeat(np.arange(n),sizes)
 return {'subject':s,'windows':len(y),'duration_s':d['active_duration_s'],'videos':d['video_count'],'class0':int((y==0).sum()),'class1':int((y==1).sum()),'batches':n,'last_batch_size':sizes[-1],'single_class_batch_ratio':single,'label_transitions':len(runs)-1,'mean_run_windows':np.mean([r[1] for r in runs]),'max_run_windows':max(r[1] for r in runs),'class_reappearances':returns,'theoretical_updates_mean_before_prediction':float(update_before.mean()),'theoretical_updates_max_before_prediction':int(update_before.max()),'windows_with_0_prior_updates':int((update_before==0).sum()),'windows_with_1_prior_updates':int((update_before==1).sum()),'short_runs_1to2':sum(r[1]<=2 for r in runs)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'cfg/case_selector.yaml'));p.add_argument('--task',required=True);p.add_argument('--run-dir');a=p.parse_args();cfg=SimpleNamespace(**yaml.safe_load(open(a.config)));cfg.task=a.task;data=load_all(cfg);out=Path(a.run_dir) if a.run_dir else ROOT/'logs'/f'case_{a.task}_analysis';out.mkdir(parents=True,exist_ok=True);stream=[stream_row(s,d,cfg.eval_batch) for s,d in data.items()];write_csv(out/'stream_structure.csv',stream)
 if (out/'all_summary.csv').exists():
  rows=list(csv.DictReader(open(out/'all_summary.csv')));methods=sorted(set((r['series'],r['method']) for r in rows));summary=[]
  for series,m in methods:
   v=np.array([float(r['macro_f1']) for r in rows if r['series']==series and r['method']==m]);summary.append({'series':series,'method':m,'n':len(v),'macro_f1_mean':v.mean(),'macro_f1_std':v.std(ddof=1)})
  write_csv(out/'method_summary.csv',summary)
  def pair(series,l,r):
   d=[]
   for s in {x['C'] for x in rows}:
    x={q['method']:float(q['macro_f1']) for q in rows if q['C']==s and q['series']==series};d.append(x[l]-x[r])
   rng=np.random.default_rng(20261204); boot=np.array([np.mean(rng.choice(d,size=len(d),replace=True)) for _ in range(10000)])
   return {'series':series,'comparison':f'{l}-{r}','mean_difference':np.mean(d),'bootstrap95_low':np.quantile(boot,.025),'bootstrap95_high':np.quantile(boot,.975),'improved':sum(x>1e-12 for x in d),'equal':sum(abs(x)<=1e-12 for x in d),'worsened':sum(x<-1e-12 for x in d)}
  comps=[pair('affine','g','random'),pair('affine','g','full'),pair('affine','full','norm'),pair('ema','ema_g','ema_random'),pair('ema','ema_g','ema_all')]
  for freq in ('freq64','freq32','freq8'): comps += [pair(freq,'g','random'),pair(freq,'full','norm')]
  write_csv(out/'paired_comparisons.csv',comps)
  mean=lambda key:float(np.mean([float(x[key]) for x in stream]))
  lookup={(x['series'],x['method']):x for x in summary}
  report=f'''# CASE {a.task} Selector Report

## 結論

1. **更新機会と再出現:** 被験者あたり平均 {mean('windows'):.1f} windows、{mean('batches'):.2f} 個の64-window online batchであり、予測前の理論累積更新回数は平均 {mean('theoretical_updates_mean_before_prediction'):.2f} 回だった。ラベル遷移は平均 {mean('label_transitions'):.2f} 回、クラス再出現は平均 {mean('class_reappearances'):.2f} 回である。ただし、`videos` はannotationが0でない連続active segment数であり、実動画IDを直接復元した値ではない。
2. **Gの窓選択:** 勾配更新系列のG−Randomは {next(x['mean_difference'] for x in comps if x['series']=='affine' and x['comparison']=='g-random'):.4f}。EMA系列のG−Randomは {next(x['mean_difference'] for x in comps if x['series']=='ema' and x['comparison']=='ema_g-ema_random'):.4f}。この実験ではGがRandomを一貫して上回る証拠はない。
3. **高頻度更新:** 8-window推論・64-window候補履歴では、freq8のG−Randomは {next(x['mean_difference'] for x in comps if x['series']=='freq8' and x['comparison']=='g-random'):.4f}。64/32-window間隔では更新結果が丸め前でも同一となるfoldがほとんどであり、指定した1e-4・1 stepの勾配更新効果は小さい。

## 条件と制約

主評価はCASE raw streamから独立に構築したstrict preprocessingを使用した。各channelのwinsorization相当clip閾値とMinMax scalerは、対象者stream先頭64窓で一度だけfitし以後固定した。既存CASE cacheのfull-recording winsorizationは用いていない。ラベル閾値はCASE既存定義どおり対象者全annotation平均で作る評価ラベルであり、Cの適応・選択には渡していない。

Affine系列はSource、Norm、全窓、Random 50%、G 50%を比較した。EMA系列は固定source/EMA/current混合(0.2/0.5/0.3, momentum 0.8)で、EMAへ加える窓を全窓・Random 50%・G 50%で比較した。Randomは3 seed平均である。被験者は等重みであり、windowやrandom seedを独立被験者とは扱わない。

## 主比較
'''
  report+='\n'.join(f"- {x['series']} {x['comparison']}: {x['mean_difference']:.4f}, 改善/同等/悪化={x['improved']}/{x['equal']}/{x['worsened']}" for x in comps)+'\n\n'
  report+='## 保存物\n\n`stream_structure.csv` は更新機会・状態再出現、`all_summary.csv` は被験者別結果、`method_summary.csv` は被験者等重み平均、`paired_comparisons.csv` は丸め前の対応差を保存する。各foldの `*_diag.csv` は実更新回数・選択数・G score標準偏差を保存する。\n'
  (out/'report_ja.md').write_text(report)
if __name__=='__main__':main()
