from pathlib import Path
import numpy as np, pandas as pd
from .utils import CHANNELS, dump_json

def csv_paths(cfg):
    raw=Path(cfg['data']['raw_dir']).expanduser()
    if not raw.is_absolute(): raw=Path(cfg['_path']).parent/raw
    return sorted(p for p in raw.resolve().glob('collection_*_session_*.csv') if '_game_order_' not in p.name)
def _canonicalize(df,cfg,path):
    d=cfg['data']; required=[d['timestamp_column'],d['label_column'],d['participant_column'],d['session_column'],*d['channel_columns'].values()]
    absent=[x for x in required if x not in df];
    if absent: raise ValueError(f'{path}: missing columns {absent}')
    out=pd.DataFrame({k:pd.to_numeric(df[v],errors='coerce') for k,v in d['channel_columns'].items()})
    out['timestamp']=pd.to_numeric(df[d['timestamp_column']],errors='coerce')/1e9
    out['label']=df[d['label_column']].astype(str).str.strip().str.lower().replace(d.get('label_aliases',{}))
    out['participant']=df[d['participant_column']].astype(str); out['session']=df[d['session_column']].astype(str); out['source_file']=Path(path).name
    out['excluded'] = False
    out['exclusion_reason'] = ''
    _apply_quality_filter(out, cfg)
    return out

def _apply_quality_filter(out, cfg):
    """Mark review-approved exclusions; do not mutate source CSV values."""
    rule = cfg['data'].get('quality_filter', {})
    if not rule: return
    elapsed = out['timestamp'] - out['timestamp'].iloc[0]
    participant = out['participant'].iloc[0]
    for item in rule.get('manual_exclusions', []):
        if item['participant'] == participant:
            mask = elapsed.between(float(item['start_seconds']), float(item['end_seconds']))
            out.loc[mask, 'excluded'] = True
            out.loc[mask, 'exclusion_reason'] = item.get('reason', 'manual_exclusion')
    if rule.get('exclude_first_label_segment_per_session', False):
        labels = set(rule.get('first_segment_labels', [])); seen=set()
        # identify contiguous original rows, before any resampling
        run = (out['label'] != out['label'].shift()).cumsum()
        for _, group in out.groupby(run, sort=False):
            label = group['label'].iloc[0]
            if label in labels and label not in seen:
                out.loc[group.index, 'excluded'] = True
                reason = out.loc[group.index, 'exclusion_reason'].replace('', 'first_label_segment')
                out.loc[group.index, 'exclusion_reason'] = reason
                seen.add(label)
def read_all(cfg): return [(_canonicalize(pd.read_csv(p),cfg,p),p) for p in csv_paths(cfg)]
def quality_summary(cfg):
    rows=[]; labels={}; label_seconds={}; participants={}; sessions={}; warnings=[]; total_missing=total_bad=0
    for d,p in read_all(cfg):
        raw=pd.read_csv(p); t=d.timestamp; delta=t.diff(); pos=delta[delta>0]
        missing=int(raw.isna().sum().sum()); invalid=int(t.isna().sum()+(delta<0).sum())
        total_missing+=missing; total_bad+=invalid
        counts=d.label.value_counts().to_dict()
        for k,v in counts.items(): labels[k]=labels.get(k,0)+int(v)
        # Attribute each positive interval to the sample at its start; this is
        # timestamp-based and therefore independent of nominal sampling rate.
        for lab, seconds in d.assign(_dt=delta.clip(lower=0).fillna(0)).groupby('label')['_dt'].sum().items():
            label_seconds[lab]=label_seconds.get(lab,0.)+float(seconds)
        for k,v in d.participant.value_counts().items(): participants[k]=participants.get(k,0)+int(v)
        for k,v in d.session.value_counts().items(): sessions[k]=sessions.get(k,0)+int(v)
        maxgap=float(pos.max()) if len(pos) else 0.; hz=float(1/pos.median()) if len(pos) else 0.
        if maxgap>=cfg['data']['maximum_interpolation_gap_seconds']: warnings.append(f'{p.name}: maximum gap {maxgap:.3f}s exceeds interpolation limit')
        rows.append({'source_file':p.name,'rows':len(d),'duration_seconds':float(t.max()-t.min()),'estimated_hz':hz,'missing_values':missing,'duplicate_rows':int(raw.duplicated().sum()),'duplicate_timestamps':int(t.duplicated().sum()),'nonmonotonic_timestamps':int((delta<0).sum()),'maximum_gap_seconds':maxgap,'labels':counts})
    return {'csv_file_count':len(rows),'total_rows':sum(x['rows'] for x in rows),'participants':sorted(participants),'sessions':sorted(sessions),'labels':labels,'label_sample_counts':labels,'label_record_seconds':label_seconds,'participant_rows':participants,'session_rows':sessions,'total_missing_values':total_missing,'invalid_timestamps':total_bad,'maximum_gap_seconds':max(x['maximum_gap_seconds'] for x in rows),'files':rows,'warnings':warnings}
def resample_group(d,cfg):
    rate=cfg['data']['target_sampling_rate']; step=1/rate; gap=cfg['data']['maximum_interpolation_gap_seconds']; d=d.dropna().sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    t=d.timestamp.to_numpy(); grid=np.arange(t[0],t[-1]+step/2,step); out=pd.DataFrame({'timestamp':grid})
    # interpolate only within source intervals; mark grid samples next to long gaps invalid
    for c in CHANNELS: out[c]=np.interp(grid,t,d[c].to_numpy())
    idx=np.searchsorted(t,grid,side='right')-1; idx=np.clip(idx,0,len(t)-1); out['label']=d.label.iloc[idx].to_numpy()
    out['excluded']=d.excluded.iloc[idx].to_numpy(dtype=bool)
    invalid=np.zeros(len(grid),dtype=bool); long=np.where(np.diff(t)>=gap)[0]
    for i in long: invalid|=(grid>t[i])&(grid<t[i+1])
    out['invalid_gap']=invalid; out['participant']=d.participant.iloc[0]; out['session']=d.session.iloc[0]; out['source_file']=d.source_file.iloc[0]
    return out
def make_windows(groups,cfg,label_map):
    w=cfg['window']['window_samples']; stride=cfg['window']['stride_samples']; purity=cfg['window']['label_purity_threshold']; X=[]; Y=[]; meta=[]
    for d in groups:
        for end in range(w,len(d)+1,stride):
            q=d.iloc[end-w:end]; labs=q.label.to_numpy()
            if q.invalid_gap.any() or q.excluded.any() or not np.isfinite(q[CHANNELS].to_numpy()).all(): continue
            vals,counts=np.unique(labs,return_counts=True); k=counts.argmax(); lab=vals[k]; p=counts[k]/w
            if p<purity or lab not in label_map: continue
            X.append(q[CHANNELS].to_numpy(dtype=np.float32).T); Y.append(label_map[lab]); meta.append({'participant':q.participant.iloc[0],'session':q.session.iloc[0],'source_file':q.source_file.iloc[0],'start_timestamp':float(q.timestamp.iloc[0]),'end_timestamp':float(q.timestamp.iloc[-1]),'label':lab,'label_id':label_map[lab],'label_purity':float(p)})
    return np.asarray(X,dtype=np.float32),np.asarray(Y,dtype=np.int64),meta
def preprocess(cfg, processed_dir, artifact_dir):
    labels=['still','cast','reel','pull']; label_map={x:i for i,x in enumerate(labels)}; groups=[]
    raw_groups = read_all(cfg)
    for d,_ in raw_groups: groups.append(resample_group(d,cfg))
    X,Y,meta=make_windows(groups,cfg,label_map)
    Path(processed_dir).mkdir(parents=True,exist_ok=True); np.savez_compressed(Path(processed_dir)/'windows.npz',X=X,Y=Y)
    pd.DataFrame(meta).to_csv(Path(processed_dir)/'window_metadata.csv',index=False); dump_json(label_map,Path(artifact_dir)/'label_map.json')
    excluded=pd.concat([d[d.excluded][['participant','session','source_file','timestamp','label','exclusion_reason']] for d,_ in raw_groups],ignore_index=True)
    excluded.to_csv(Path(artifact_dir)/'quality_excluded_rows.csv',index=False)
    dump_json({'excluded_raw_rows':int(len(excluded)),'by_reason':excluded.exclusion_reason.value_counts().to_dict(),'by_label':excluded.label.value_counts().to_dict(),'rule':cfg['data'].get('quality_filter',{})},Path(artifact_dir)/'quality_filter_manifest.json')
    return X,Y,meta,label_map
