import sys,json,shutil,platform,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT,dump_json
out=ROOT/'artifacts/android_export';ref=out/'oftta_reference';(ref/'adapt_algorithm').mkdir(parents=True,exist_ok=True);(ref/'evaluation').mkdir(exist_ok=True);(ref/'configs').mkdir(exist_ok=True);(ref/'model').mkdir(exist_ok=True)
wesad=ROOT.parent/'WESAD_TTA';
for src,dst in [(wesad/'TTA/adapt_algorithm/oftta.py',ref/'adapt_algorithm/oftta.py'),(wesad/'TTA/adapt_algorithm/t3a.py',ref/'adapt_algorithm/t3a.py'),(wesad/'TTA/adapt_algorithm/common.py',ref/'adapt_algorithm/common.py'),(wesad/'cfg/algorithm/oftta.yaml',ref/'configs/oftta.yaml'),(ROOT/'scripts/evaluate_oftta_loso.py',ref/'evaluation/evaluate_oftta_loso.py'),(ROOT/'scripts/evaluate_hida_game_order_oftta.py',ref/'evaluation/evaluate_game_order_oftta.py'),(ROOT/'src/model.py',ref/'model/model.py')]:shutil.copy2(src,dst)
(ref/'run_command.txt').write_text('MPLCONFIGDIR=/tmp/mpl /home/shinsaku-t/work/naist_reserch/.venv/bin/python -u ml_training/scripts/evaluate_oftta_loso.py --strict-loso\n')
(ref/'environment.txt').write_text(f'Python: {platform.python_version()}\nPyTorch: {torch.__version__}\nCUDA build: {torch.version.cuda}\n')
manifest={'model_name':'fishing_gesture_source','model_version':'checkpoint_epoch_8_participant_split','framework':'pytorch','runtime':'executorch','backend':'xnnpack','input_dtype':'float32','input_shape':[1,6,60],'output_shape':[1,4],'output_type':'logits','sampling_rate_hz':60,'window_samples':60,'stride_samples':6,'inference_interval_ms':100,'channel_order':['accX','accY','accZ','gyroX','gyroY','gyroZ'],'labels':{'0':'still','1':'cast','2':'reel','3':'pull'},'normalization_file':'normalization.json','source_checkpoint':'best_model.pth','pytorch_version':'2.11.0+cu128 (training); 2.12.0+cu130 (export)','executorch_version':'1.3.1','android_aar_version':'UNRESOLVED: must match ExecuTorch 1.3.1 Android artifact'}
dump_json(manifest,out/'model_manifest.json')
(out/'environment.txt').write_text('Training Python: 3.11.0rc1\nTraining PyTorch: 2.11.0+cu128\nTraining CUDA: 12.8\nExport Python: 3.11.0rc1\nExport PyTorch: 2.12.0+cu130\nExecuTorch: 1.3.1\nBackend: XNNPACK\nflatc: 1.12.0\n')
print(out)
