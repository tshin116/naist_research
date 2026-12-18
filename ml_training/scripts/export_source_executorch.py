"""Export the authoritative source checkpoint to ExecuTorch XNNPACK."""
import sys
# ExecuTorch 1.3 expects these APIs; this server uses an early Python 3.11 build.
if not hasattr(sys, 'get_int_max_str_digits'):
    def get_int_max_str_digits() -> int:
        return 4300
    sys.get_int_max_str_digits=get_int_max_str_digits
if not hasattr(sys, 'set_int_max_str_digits'):
    def set_int_max_str_digits(maxdigits: int) -> None:
        return None
    sys.set_int_max_str_digits=set_int_max_str_digits
from pathlib import Path
import json,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.model import GestureCNN

out=ROOT/'artifacts/android_export';ck=torch.load(ROOT/'checkpoints/best_model.pth',map_location='cpu',weights_only=False)
model=GestureCNN(**ck['model_config']);model.load_state_dict(ck['model_state_dict']);model.eval();example=(torch.zeros((1,6,60),dtype=torch.float32),)
exported=torch.export.export(model,example)
from executorch.exir import to_edge
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
program=to_edge(exported).to_backend(XnnpackPartitioner()).to_executorch()
(out/'fishing_gesture_source.pte').write_bytes(program.buffer)
print(out/'fishing_gesture_source.pte')
