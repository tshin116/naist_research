import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,shutil,zipfile
from src.utils import ROOT,CHANNELS,dump_json
dest=ROOT/'artifacts/final_package'; dest.mkdir(parents=True,exist_ok=True)
files=[(ROOT/'checkpoints/best_model.pth','best_model.pth'),(ROOT/'src/model.py','model.py'),(ROOT/'artifacts/label_map.json','label_map.json'),(ROOT/'artifacts/normalization.json','normalization.json'),(ROOT/'artifacts/split_manifest.json','split_manifest.json'),(ROOT/'configs/default.yaml','default.yaml'),(ROOT/'outputs/test_metrics.json','test_metrics.json'),(ROOT/'outputs/classification_report.txt','classification_report.txt'),(ROOT/'outputs/confusion_matrix.png','confusion_matrix.png')]
label=json.load(open(ROOT/'artifacts/label_map.json')); dump_json({'sampling_rate':60,'window_samples':60,'stride_samples':6,'input_shape':[1,6,60],'channel_order':CHANNELS,'label_map':label,'normalization_file':'normalization.json'},dest/'inference_config.json')
(dest/'README_INFERENCE.md').write_text('# Inference bundle\nLoad `best_model.pth` with `GestureCNN(**checkpoint["model_config"])`. Input is float32 `[1, 6, 60]`, channel order and normalization are in `inference_config.json` and `normalization.json`. Apply 60 Hz resampling and a causal 60-sample window before inference.\n')
for s,n in files:
 if not s.exists(): raise FileNotFoundError(s)
 shutil.copy2(s,dest/n)
with zipfile.ZipFile(ROOT/'artifacts/fishing_gesture_model_package.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in dest.iterdir(): z.write(p,p.name)
print(dest);print(ROOT/'artifacts/fishing_gesture_model_package.zip')
