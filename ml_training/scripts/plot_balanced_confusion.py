from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
root=Path(__file__).resolve().parents[1]; df=pd.read_csv(root/'outputs/predictions.csv')
labels=['still','cast','reel','pull']; rng=np.random.default_rng(42); n=df.true_label.value_counts().reindex(labels).min()
parts=[df[df.true_label==c].sample(n=n,random_state=42) for c in labels]; b=pd.concat(parts).sample(frac=1,random_state=42)
cm=confusion_matrix(b.true_label,b.predicted_label,labels=labels); out=root/'outputs';
fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,cmap='Blues',values_format='d',colorbar=True); ax.set_title(f'Balanced confusion matrix (n={n} per class)'); fig.tight_layout(); fig.savefig(out/'confusion_matrix_balanced.png',dpi=220); plt.close(fig)
cmn=cm/cm.sum(1,keepdims=True); fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay(cmn,display_labels=labels).plot(ax=ax,cmap='Blues',values_format='.2f',colorbar=True); ax.set_title('Balanced row-normalized confusion matrix'); fig.tight_layout(); fig.savefig(out/'confusion_matrix_balanced_normalized.png',dpi=220); plt.close(fig)
print('n_per_class',n, 'counts',cm.tolist())
