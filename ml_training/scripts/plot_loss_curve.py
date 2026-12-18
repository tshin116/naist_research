from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'outputs/training_history.csv')
fig,ax=plt.subplots(figsize=(9,6))
ax.plot(df.epoch,df.train_loss,'o-',label='Train loss',linewidth=2,markersize=4)
ax.set_xlabel('Epoch'); ax.set_ylabel('Cross-entropy loss'); ax.set_title('Training loss')
ax.grid(True,alpha=.3); ax.legend(); fig.tight_layout()
fig.savefig(root/'outputs/loss_curve.png',dpi=220); plt.close(fig)
print(root/'outputs/loss_curve.png')
