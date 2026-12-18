"""CASE binary Selector experiments: strict online affine and BN-history TTA."""
from __future__ import annotations

import copy
import json
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.func import functional_call

EPS = 1e-8


def bce(logits, targets): return F.binary_cross_entropy_with_logits(logits.reshape(-1), targets.float().reshape(-1))
def entropy(logits):
    p = torch.sigmoid(logits).clamp(EPS, 1 - EPS)
    return -(p * p.log() + (1 - p) * (1 - p).log())
def pred(logits): return (torch.sigmoid(logits) >= .5).long()


class History:
    def __init__(self, n, floor): self.rows, self.n, self.floor = deque(maxlen=n), n, floor
    def distance(self, z):
        if not self.rows: return torch.zeros(len(z), device=z.device)
        history = torch.stack(list(self.rows)).to("cpu"); median = history.median(0).values; mad = (history - median).abs().median(0).values.clamp_min(self.floor)
        return ((z - median.to(z.device)).abs() / mad.to(z.device)).mean(1)
    def append(self, z):
        for item in z.detach().cpu(): self.rows.append(item)


class Projector(nn.Module):
    def __init__(self, input_dim, z_dim, hidden, n_subjects):
        super().__init__(); self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, z_dim)); self.head = nn.Linear(z_dim, n_subjects)
    def forward(self, x): return self.net(x)


class Selector(nn.Module):
    def __init__(self, z_dim, hidden):
        super().__init__(); self.net = nn.Sequential(nn.Linear(z_dim + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, z, h, d): return torch.sigmoid(self.net(torch.cat((z, h[:, None], d[:, None]), 1))).squeeze(1)


def disable_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout): m.eval()


def current_bn(model):
    model.train(); disable_dropout(model)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d): m.momentum = 0.0
    return model


def affine_names(model):
    return [f"{name}.{part}" for name, m in model.named_modules() if isinstance(m, nn.BatchNorm1d) for part in ("weight", "bias")]


def feature(model, x):
    model.eval()
    with torch.no_grad(): return model.forward_features(x).detach()


def train_source(Model, data, a, cfg, device):
    x = torch.cat([torch.tensor(data[s]["X"]).permute(0, 2, 1) for s in a]).float().to(device); y = torch.cat([torch.tensor(data[s]["y"]) for s in a]).to(device)
    m = Model(cfg.num_channels, 2, "binary").to(device); opt = torch.optim.Adam(m.parameters(), lr=cfg.source_lr); gen = torch.Generator(device=device).manual_seed(cfg.seed)
    for _ in range(cfg.source_epochs):
        for ids in torch.randperm(len(x), generator=gen, device=device).split(cfg.train_batch_size):
            opt.zero_grad(); loss = bce(m(x[ids]), y[ids]); loss.backward(); opt.step()
    return m.eval()


def train_projector(reference, data, a, cfg, device):
    rows, ids = [], []
    for i, s in enumerate(a):
        x = torch.tensor(data[s]["X"]).permute(0, 2, 1).float().to(device); rows.append(feature(reference, x).cpu()); ids.append(torch.full((len(x),), i))
    h, who = torch.cat(rows), torch.cat(ids); p = Projector(h.shape[1], cfg.z_dim, cfg.projector_hidden, len(a)).to(device); opt = torch.optim.Adam(p.parameters(), lr=cfg.projector_lr)
    for _ in range(cfg.projector_epochs):
        for index in torch.randperm(len(h)).split(cfg.train_batch_size):
            opt.zero_grad(); loss = F.cross_entropy(p.head(p(h[index].to(device))), who[index].to(device)); loss.backward(); opt.step()
    return p.eval()


def episodes(n, support, query): return list(range(0, n - support - query + 1, support + query))


def train_gradient_g(reference, projector, source, b, cfg, device):
    x = torch.tensor(b["X"]).permute(0,2,1).float().to(device); y = torch.tensor(b["y"]).to(device); g = Selector(cfg.z_dim, cfg.selector_hidden).to(device); opt=torch.optim.Adam(g.parameters(),lr=cfg.selector_lr); grad=[]
    for _ in range(cfg.selector_epochs):
      for start in episodes(len(x),cfg.meta_support,cfg.meta_query):
        support=x[start:start+cfg.meta_support]; query=x[start+cfg.meta_support:start+cfg.meta_support+cfg.meta_query]; qy=y[start+cfg.meta_support:start+cfg.meta_support+cfg.meta_query]
        m=current_bn(copy.deepcopy(source).to(device)); names=affine_names(m); params=dict(m.named_parameters()); buffers={k:v.detach().clone() for k,v in m.named_buffers()}
        hist=History(cfg.history_size,cfg.scale_floor)
        if start: hist.append(projector(feature(reference,x[:start])).detach())
        logits=functional_call(m,(params,buffers),(support,)); e=entropy(logits); z=projector(feature(reference,support)); w=g(z.detach(),e.detach(),hist.distance(z).detach())
        loss=(w*e).sum()/w.sum().clamp_min(EPS); ds=torch.autograd.grad(loss,[params[n] for n in names],create_graph=True); updated=dict(params)
        for n,d in zip(names,ds): updated[n]=params[n]-cfg.lr*d
        meta=bce(functional_call(m,(updated,buffers),(query,)),qy)+cfg.balance*(w.mean()-.5).pow(2); opt.zero_grad(); meta.backward(); value=sum(float(p.grad.norm()) for p in g.parameters() if p.grad is not None); assert value>0 and np.isfinite(value); grad.append(value); opt.step()
    return g.eval(),float(np.mean(grad))


@dataclass
class Result: method:str; accuracy:float; macro_f1:float; precision:list; recall:list; f1:list; confusion:list; diagnostics:list; trace:dict


def result(method,y,p,diag,trace):
    labels=[0,1]; return Result(method,float(accuracy_score(y,p)),float(f1_score(y,p,labels=labels,average='macro',zero_division=0)),precision_score(y,p,labels=labels,average=None,zero_division=0).tolist(),recall_score(y,p,labels=labels,average=None,zero_division=0).tolist(),f1_score(y,p,labels=labels,average=None,zero_division=0).tolist(),confusion_matrix(y,p,labels=labels).tolist(),diag,trace)


def evaluate_affine(method, source, reference, projector, selector, c, cfg, device, infer_batch=None, update_interval=None):
    """Predict all arrivals once; gradient update uses an optional prior-window history."""
    b=infer_batch or cfg.eval_batch; m=copy.deepcopy(source).to(device)
    if method == 'source': m.eval(); names=[]
    else: m=current_bn(m); names=affine_names(m)
    x=torch.tensor(c['X']).permute(0,2,1).float(); y=np.asarray(c['y']); hist=History(cfg.history_size,cfg.scale_floor); rng=torch.Generator(device=device).manual_seed(cfg.seed); out=[]; logits_out=[]; diag=[]; scores_out=[]; selected_all=[]; update_buffer=[]; updates=0; seen=0; last_update_seen=None
    for bi,start in enumerate(range(0,len(x),b)):
        current=x[start:start+b].to(device); logits=m(current); e=entropy(logits); pr=pred(logits).cpu().numpy(); z=projector(feature(reference,current)).detach(); d=hist.distance(z); k=max(1,int(np.floor(.5*len(current))))
        if method=='random': scores=torch.rand(len(current),generator=rng,device=device); selected=torch.argsort(scores,descending=True,stable=True)[:k]
        elif method=='g': scores=selector(z,e.detach(),d.detach()); selected=torch.argsort(scores,descending=True,stable=True)[:k]
        else: scores=torch.zeros(len(current),device=device); selected=torch.arange(len(current),device=device)
        # Prediction is final before any update, including frequency buffers.
        # Frequency experiment buffers every arrived window. Selection happens only
        # when an update is due, so all methods share the same 64-window candidates.
        update_buffer.extend([current[i].detach() for i in range(len(current))]); seen += len(current)
        interval = update_interval or b
        due = method not in {'norm','source'} and len(update_buffer)>=cfg.update_history and (last_update_seen is None or seen-last_update_seen>=interval)
        update_count=0
        if due and len(update_buffer)>=cfg.update_history:
            ux=torch.stack(update_buffer[-cfg.update_history:]); ul=m(ux); ue=entropy(ul)
            if method=='random': take=torch.randperm(len(ux),generator=rng,device=device)[:max(1,len(ux)//2)]
            elif method=='g':
                uz=projector(feature(reference,ux)).detach(); ud=hist.distance(uz); us=selector(uz,ue.detach(),ud.detach()); take=torch.argsort(us,descending=True,stable=True)[:max(1,len(ux)//2)]
            else: take=torch.arange(len(ux),device=device)
            params=[dict(m.named_parameters())[n] for n in names]; before=[p.detach().clone() for p in params]; grads=torch.autograd.grad(ue[take].mean(),params)
            with torch.no_grad():
                for p,gr in zip(params,grads): p.add_(gr,alpha=-cfg.lr)
            update_count=1; updates+=1; last_update_seen=seen
        hist.append(z); out.append(pr); logits_out.append(logits.detach().cpu().numpy()); scores_out.append(scores.detach().cpu().numpy()); selected_all.append((selected.cpu()+start).numpy())
        diag.append({'batch_index':bi,'start':start,'batch_size':len(current),'selected_count':len(selected),'update_applied':update_count,'updates_before_prediction':updates-update_count,'prediction_entropy':float(e.detach().mean()),'score_std':float(scores.detach().std(unbiased=False))})
    p=np.concatenate(out); return result(method,y,p,diag,{'logits':np.concatenate(logits_out),'prediction':p,'scores':np.concatenate(scores_out),'selected':np.concatenate(selected_all)})


class MixBN(nn.Module):
    def __init__(self, bn, cfg):
        super().__init__(); self.bn=bn.eval(); self.sw,self.ew,self.bw=cfg.mix_source,cfg.mix_ema,cfg.mix_batch; self.m=cfg.ema_momentum; self.eps=bn.eps
        self.register_buffer('source_mean',bn.running_mean.detach().clone()); self.register_buffer('source_var',bn.running_var.detach().clone()); self.register_buffer('ema_mean',bn.running_mean.detach().clone()); self.register_buffer('ema_var',bn.running_var.detach().clone()); self.x=None
    def forward(self,x):
        self.x=x; dm=(0,2); mean=x.mean(dm); var=x.var(dm,unbiased=False); mixed_m=self.sw*self.source_mean+self.ew*self.ema_mean+self.bw*mean; mixed_v=self.sw*self.source_var+self.ew*self.ema_var+self.bw*var
        return (x-mixed_m[None,:,None])/torch.sqrt(mixed_v[None,:,None]+self.eps)*self.bn.weight[None,:,None]+self.bn.bias[None,:,None]
    @torch.no_grad()
    def update(self, ids):
        xx=self.x[ids]; mean=xx.mean((0,2)); var=xx.var((0,2),unbiased=False); self.ema_mean.mul_(self.m).add_(mean,alpha=1-self.m); self.ema_var.mul_(self.m).add_(var,alpha=1-self.m)
    def weighted_virtual_update(self, weights):
        x=self.x; w=weights[:,None,None]; den=weights.sum().clamp_min(EPS)*x.shape[2]; mean=(x*w).sum((0,2))/den; var=((x-mean[None,:,None]).pow(2)*w).sum((0,2))/den
        self.ema_mean=self.m*self.ema_mean+(1-self.m)*mean; self.ema_var=self.m*self.ema_var+(1-self.m)*var


def replace_bn(model,cfg):
    targets=[(parent,name,child) for parent in model.modules() for name,child in list(parent.named_children()) if isinstance(child,nn.BatchNorm1d)]
    for parent,name,child in targets: setattr(parent,name,MixBN(child,cfg))
    disable_dropout(model); return model


def evaluate_ema(method,source,reference,projector,selector,c,cfg,device):
    m=replace_bn(copy.deepcopy(source).to(device),cfg).eval(); x=torch.tensor(c['X']).permute(0,2,1).float(); y=np.asarray(c['y']); hist=History(cfg.history_size,cfg.scale_floor); rng=torch.Generator(device=device).manual_seed(cfg.seed); ps=[]; ls=[]; ss=[]; ds=[]
    for bi,start in enumerate(range(0,len(x),cfg.eval_batch)):
        xx=x[start:start+cfg.eval_batch].to(device); logits=m(xx); e=entropy(logits); z=projector(feature(reference,xx)).detach(); d=hist.distance(z); k=max(1,int(.5*len(xx)))
        if method=='ema_random': score=torch.rand(len(xx),generator=rng,device=device); ids=torch.argsort(score,descending=True,stable=True)[:k]
        elif method=='ema_g': score=selector(z,e.detach(),d.detach()); ids=torch.argsort(score,descending=True,stable=True)[:k]
        else: score=torch.zeros(len(xx),device=device); ids=torch.arange(len(xx),device=device)
        for layer in [q for q in m.modules() if isinstance(q,MixBN)]: layer.update(ids)
        hist.append(z); ps.append(pred(logits).cpu().numpy()); ls.append(logits.detach().cpu().numpy()); ss.append(score.detach().cpu().numpy()); ds.append({'batch_index':bi,'batch_size':len(xx),'selected_count':len(ids),'update_applied':1,'score_std':float(score.std(unbiased=False))})
    pp=np.concatenate(ps); return result(method,y,pp,ds,{'logits':np.concatenate(ls),'prediction':pp,'scores':np.concatenate(ss)})


def train_ema_g(reference, projector, source, b, cfg, device):
    """Train a distinct G through weighted virtual BN-EMA updates and later Query CE."""
    x=torch.tensor(b['X']).permute(0,2,1).float().to(device); y=torch.tensor(b['y']).to(device); g=Selector(cfg.z_dim,cfg.selector_hidden).to(device); opt=torch.optim.Adam(g.parameters(),lr=cfg.selector_lr); norms=[]
    for _ in range(cfg.selector_epochs):
      for start in episodes(len(x),cfg.meta_support,cfg.meta_query):
        m=replace_bn(copy.deepcopy(source).to(device),cfg);m.requires_grad_(False)
        # Unlabeled pre-support target history initializes virtual EMA.
        if start:
          with torch.no_grad():
            for q in range(0,start,cfg.eval_batch):
              m(x[q:min(q+cfg.eval_batch,start)]); ids=torch.arange(min(cfg.eval_batch,start-q),device=device)
              for layer in [z for z in m.modules() if isinstance(z,MixBN)]: layer.update(ids)
        support=x[start:start+cfg.meta_support]; qx=x[start+cfg.meta_support:start+cfg.meta_support+cfg.meta_query]; qy=y[start+cfg.meta_support:start+cfg.meta_support+cfg.meta_query]
        hist=History(cfg.history_size,cfg.scale_floor)
        if start: hist.append(projector(feature(reference,x[:start])))
        sl=m(support); e=entropy(sl); z=projector(feature(reference,support)); w=g(z.detach(),e.detach(),hist.distance(z).detach())
        for layer in [z for z in m.modules() if isinstance(z,MixBN)]: layer.weighted_virtual_update(w)
        loss=bce(m(qx),qy)+cfg.balance*(w.mean()-.5).pow(2);opt.zero_grad();loss.backward();n=sum(float(q.grad.norm()) for q in g.parameters() if q.grad is not None);assert n>0 and np.isfinite(n);norms.append(n);opt.step()
    return g.eval(),float(np.mean(norms))
