import json, random
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']

def load_config(path=None):
    path = Path(path or ROOT/'configs/default.yaml')
    with path.open() as f: cfg = yaml.safe_load(f)
    cfg['_path'] = str(path.resolve()); return cfg
def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,'w') as f: json.dump(obj,f,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x))
def seed_everything(seed, deterministic=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic: torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.benchmark=False
def device_info():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return device, {'device':str(device),'cuda_available':torch.cuda.is_available(),'gpu_count':torch.cuda.device_count(), 'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
