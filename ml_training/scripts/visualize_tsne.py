"""Visualize comparable, normalized 6x60 causal-window features by participant."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from src.utils import ROOT

parser=argparse.ArgumentParser();parser.add_argument('--per-participant',type=int,default=400);parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
z=np.load(ROOT/'data/processed/windows.npz'); X,Y=z['X'],z['Y']; meta=pd.read_csv(ROOT/'data/processed/window_metadata.csv')
norm=json.load(open(ROOT/'artifacts/normalization.json')); mean=np.asarray(norm['mean'])[:,None];std=np.asarray(norm['std'])[:,None]
rng=np.random.default_rng(args.seed); indices=[]
for p in sorted(meta.participant.unique()):
    ix=np.where(meta.participant.to_numpy()==p)[0]
    # retain class proportions within each participant while limiting runtime
    indices.extend(rng.choice(ix,size=min(len(ix),args.per_participant),replace=False))
indices=np.asarray(indices); features=((X[indices]-mean)/std).reshape(len(indices),-1)
# PCA makes t-SNE less noise-sensitive and records a reproducible common basis.
n_components=min(50,features.shape[1],len(features)-1); reduced=PCA(n_components=n_components,random_state=args.seed).fit_transform(features)
embed=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',max_iter=300,random_state=args.seed).fit_transform(reduced)
out=ROOT/'outputs'/'tsne';out.mkdir(parents=True,exist_ok=True); labels=[x for x,_ in sorted(json.load(open(ROOT/'artifacts/label_map.json')).items(),key=lambda v:v[1])]
result=meta.iloc[indices][['participant','session','source_file','label','end_timestamp']].copy();result['label_id']=Y[indices];result['tsne_1']=embed[:,0];result['tsne_2']=embed[:,1];result.to_csv(out/'tsne_points.csv',index=False)
def plot(column,title,path):
    fig,ax=plt.subplots(figsize=(10,8))
    for value,g in result.groupby(column,sort=True): ax.scatter(g.tsne_1,g.tsne_2,s=70,alpha=.72,label=value,edgecolors='white',linewidths=.35)
    ax.set(title=title,xlabel='t-SNE 1',ylabel='t-SNE 2');ax.legend(markerscale=1.25,bbox_to_anchor=(1.02,1),loc='upper left');fig.tight_layout();fig.savefig(path,dpi=220);plt.close(fig)
plot('participant','t-SNE of normalized IMU windows by participant',out/'tsne_by_participant.png')
plot('label','t-SNE of normalized IMU windows by gesture label',out/'tsne_by_label.png')
json.dump({'sample_count':len(result),'per_participant_limit':args.per_participant,'feature':'train-normalized flattened [6,60] IMU windows','pca_components':n_components,'tsne':{'perplexity':30,'random_seed':args.seed}},open(out/'tsne_config.json','w'),indent=2)
print(out)
