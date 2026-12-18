"""Participant-level LOSO evaluation with a separate validation participant per fold."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.utils import ROOT, load_config, seed_everything, device_info, dump_json
from src.dataset import WindowDataset
from src.model import GestureCNN, parameter_count
from src.metrics import compute_metrics, report


def evaluate(model, loader, criterion, device, labels, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0; true = []; pred = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        logits = model(x); loss = criterion(logits, y)
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_sum += loss.item() * len(y)
        true.extend(y.detach().cpu().tolist()); pred.extend(logits.argmax(1).detach().cpu().tolist())
    return loss_sum / len(true), compute_metrics(true, pred, labels), true, pred


parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--max-epochs', type=int, default=None)
parser.add_argument('--test-participant', help='Run one LOSO fold (for constrained job schedulers).')
args = parser.parse_args()
cfg = load_config(args.config)
seed = cfg['training']['random_seed']
device, info = device_info(); print(info)
z = np.load(ROOT / 'data/processed/windows.npz'); X, Y = z['X'], z['Y']
metadata = pd.read_csv(ROOT / 'data/processed/window_metadata.csv').to_dict('records')
participants = sorted({m['participant'] for m in metadata})
label_map = json.load(open(ROOT / 'artifacts/label_map.json'))
labels = [x for x, _ in sorted(label_map.items(), key=lambda item: item[1])]
out = ROOT / 'outputs' / 'loso'; out.mkdir(parents=True, exist_ok=True)
if args.test_participant and args.test_participant not in participants:
    raise ValueError(f'Unknown participant: {args.test_participant}')
selected = [args.test_participant] if args.test_participant else participants
fold_rows = []; all_true = []; all_pred = []; all_meta = []
for test_p in selected:
    fold = participants.index(test_p)
    # A deterministic, held-out validation participant avoids test-set model selection.
    remaining = [p for p in participants if p != test_p]
    validation_p = remaining[fold % len(remaining)]
    train_p = [p for p in remaining if p != validation_p]
    part = np.array([m['participant'] for m in metadata])
    masks = {'train': np.isin(part, train_p), 'validation': part == validation_p, 'test': part == test_p}
    train_x = X[masks['train']]
    mean = train_x.mean(axis=(0, 2)); std = np.maximum(train_x.std(axis=(0, 2)), 1e-6)
    datasets = {k: WindowDataset(X[v], Y[v], [m for m, keep in zip(metadata, v) if keep], mean, std) for k, v in masks.items()}
    loaders = {k: DataLoader(v, batch_size=cfg['training']['batch_size'], shuffle=(k == 'train'), num_workers=0) for k, v in datasets.items()}
    counts = np.bincount(Y[masks['train']], minlength=len(labels)); weights = counts.sum() / np.maximum(counts, 1) / len(labels)
    seed_everything(seed + fold, cfg['training'].get('deterministic', False))
    model = GestureCNN(**cfg['model']).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'], weight_decay=cfg['training']['weight_decay'])
    best_f1 = -1.; best_state = None; patience = 0; max_epochs = args.max_epochs or cfg['training']['max_epochs']
    for epoch in range(1, max_epochs + 1):
        evaluate(model, loaders['train'], criterion, device, labels, optimizer)
        _, val, _, _ = evaluate(model, loaders['validation'], criterion, device, labels)
        if val['macro_f1'] > best_f1:
            best_f1 = val['macro_f1']; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; best_epoch = epoch; patience = 0
        else: patience += 1
        if patience >= cfg['training']['early_stopping_patience']: break
    model.load_state_dict(best_state)
    test_loss, test_metrics, true, pred = evaluate(model, loaders['test'], criterion, device, labels)
    torch.save({'model_state_dict': model.state_dict(), 'model_config': cfg['model'], 'label_map': label_map, 'normalization': {'mean': mean.tolist(), 'std': std.tolist()}, 'test_participant': test_p, 'validation_participant': validation_p, 'best_epoch': best_epoch, 'best_validation_macro_f1': best_f1}, out / f'best_model_{test_p}.pth')
    dump_json(test_metrics, out / f'metrics_{test_p}.json')
    fold_rows.append({'fold': fold + 1, 'test_participant': test_p, 'validation_participant': validation_p, 'train_participants': ','.join(train_p), 'best_epoch': best_epoch, 'validation_macro_f1': best_f1, 'test_loss': test_loss, **{k: test_metrics[k] for k in ['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']}})
    dump_json(fold_rows[-1], out / f'fold_{test_p}.json')
    all_true.extend(true); all_pred.extend(pred); all_meta.extend([m for m, keep in zip(metadata, masks['test']) if keep])
    pd.DataFrame([{'true_label_id': t, 'predicted_label_id': q} for t, q in zip(true, pred)]).to_csv(out / f'predictions_{test_p}.csv', index=False)
    print(f'fold={fold+1} test={test_p} val={validation_p} best_epoch={best_epoch} test_macro_f1={test_metrics["macro_f1"]:.4f}')
if args.test_participant:
    raise SystemExit(0)
pd.DataFrame(fold_rows).to_csv(out / 'fold_metrics.csv', index=False)
aggregate = compute_metrics(all_true, all_pred, labels)
aggregate['mean_fold_metrics'] = {k: float(pd.DataFrame(fold_rows)[k].mean()) for k in ['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']}
aggregate['std_fold_metrics'] = {k: float(pd.DataFrame(fold_rows)[k].std(ddof=1)) for k in ['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']}
aggregate['model_parameter_count'] = parameter_count(GestureCNN(**cfg['model']))
dump_json(aggregate, out / 'loso_summary.json')
pd.DataFrame([{**m, 'true_label': labels[t], 'predicted_label': labels[p]} for m, t, p in zip(all_meta, all_true, all_pred)]).to_csv(out / 'loso_predictions.csv', index=False)
(out / 'aggregate_classification_report.txt').write_text(report(all_true, all_pred, labels))
print(json.dumps({'mean_fold_macro_f1': aggregate['mean_fold_metrics']['macro_f1'], 'pooled_macro_f1': aggregate['macro_f1']}, indent=2))
