import sys,json
if not hasattr(sys,'get_int_max_str_digits'):
 def get_int_max_str_digits()->int:return 4300
 sys.get_int_max_str_digits=get_int_max_str_digits
if not hasattr(sys,'set_int_max_str_digits'):
 def set_int_max_str_digits(maxdigits:int)->None:return None
 sys.set_int_max_str_digits=set_int_max_str_digits
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.model import GestureCNN
from executorch.extension.pybindings import portable_lib
ck=torch.load(ROOT/'checkpoints/best_model.pth',map_location='cpu',weights_only=False);model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval()
portable=portable_lib._load_for_executorch(str(ROOT/'artifacts/android_export/fishing_gesture_source.pte'))
cases=[]
for p in sorted((ROOT/'artifacts/android_export/golden_source').glob('case_*.npz')):
 if 'gap' in p.name:continue
 d=np.load(p);x=torch.tensor(d['normalized_input'][None]);expected=d['logits'];
 with torch.no_grad():pt=model(x).numpy()
 et=portable.forward((x,))[0].numpy();cases.append({'file':p.name,'pytorch_vs_golden_max_abs':float(np.max(abs(pt-expected))),'portable_vs_pytorch_max_abs':float(np.max(abs(et-pt))),'portable_vs_golden_max_abs':float(np.max(abs(et-expected))),'class_match':bool(et.argmax(1)[0]==expected.argmax())})
stream=np.load(ROOT/'artifacts/android_export/golden_source_stream.npz')
x=torch.tensor(stream['normalized_input'])
with torch.no_grad():
 pt=model(x).numpy()
et=np.concatenate([portable.forward((x[i:i+1],))[0].numpy() for i in range(len(x))]);prob_pt=torch.softmax(torch.tensor(pt),1).numpy();prob_et=torch.softmax(torch.tensor(et),1).numpy()
result={'case_count':len(cases),'logits_max_absolute_error':float(np.max(abs(et-pt))),'logits_mean_absolute_error':float(np.mean(abs(et-pt))),'probabilities_max_absolute_error':float(np.max(abs(prob_et-prob_pt))),'predicted_class_match_rate':float(np.mean(et.argmax(1)==pt.argmax(1))),'ordered_stream_length':len(x),'ordered_stream_match_rate':float(np.mean(et.argmax(1)==stream['predicted_label_id'])),'cases':cases,'runtime':'ExecuTorch 1.3.1 portable runtime; XNNPACK-lowered pte','pytorch_export_environment':'torch 2.12.0+cu130'}
(ROOT/'artifacts/android_export/executorch_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
