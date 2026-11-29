"""Export actual W&B metrics and optional offline checkpoint inference; no robot I/O.
Run in the LeRobot 0.6.0 environment. No training or uploads.
"""
import argparse, csv, json, math, time, traceback
from pathlib import Path

HOME=Path.home()
PROJECT='limur01-college-of-engineering/lerobot'
RUN_ID='wbk01acz'
REPO='rimur01/so101-assignment1-50-new'
MODEL=HOME/'lerobot/outputs/train/smolvla_assignment5_10k/checkpoints/008000/pretrained_model'
DATA=Path('C:/lerobot_data/so101-assignment1-50-new')
PROMPTS={'red':'Pick up the red cube and put it in the box.', 'blue':'Pick up the blue cube and put it in the box.', 'red_para':'Put the red block into the box.', 'blue_para':'Move the blue block into the box.'}

def write_csv(path,rows):
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def export_wandb(out):
    import wandb
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    api=wandb.Api(timeout=60)
    run=api.run(f'{PROJECT}/{RUN_ID}')
    rows=[]
    for r in run.scan_history(page_size=1000):
        keys=[k for k in r if k.lower() in ('loss','train/loss','train_loss')]
        if not keys: continue
        k=keys[0]; v=r.get(k)
        if not isinstance(v,(int,float)) or not math.isfinite(v): continue
        step=next((r.get(s) for s in ('train/step','train/steps','step','steps','train/global_step','global_step') if isinstance(r.get(s),(int,float))),None)
        rows.append({'log_index':r.get('_step',len(rows)), 'optimizer_step':step,'loss':v,'metric':k})
    if not rows: raise RuntimeError('No finite training loss found; inspect W&B chart or metric keys.')
    write_csv(out/'wandb_10k_loss.csv',rows)
    (out/'wandb_10k_metadata.json').write_text(json.dumps({'run_id':run.id,'url':run.url,'state':run.state,'loss_points':len(rows)},ensure_ascii=False,indent=2),encoding='utf-8')
    explicit=all(r['optimizer_step'] is not None for r in rows)
    x=[r['optimizer_step'] if explicit else r['log_index'] for r in rows]; y=[r['loss'] for r in rows]
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.plot(x,y,linewidth=1.1); ax.set(xlabel='Additional optimizer step' if explicit else 'W&B logging index (not optimizer steps)',ylabel='Training loss',title='SmolVLA comparison — additional 8K run (wbk01acz)'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/'loss_curve_comparison.png',dpi=170); plt.close(fig)
    print('W&B:',len(rows),'actual loss points, state:',run.state,flush=True)

def offline(out,n):
    import numpy as np
    import torch
    from importlib.metadata import version
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if version('lerobot')!='0.6.0': raise RuntimeError('Use the original LeRobot 0.6.0 environment.')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable.')
    if not (MODEL/'model.safetensors').is_file(): raise FileNotFoundError(MODEL)
    if not (DATA/'meta/info.json').is_file(): raise FileNotFoundError(DATA)
    ds=LeRobotDataset(REPO,root=DATA,video_backend='pyav')
    policy=SmolVLAPolicy.from_pretrained(str(MODEL)).to('cuda').eval()
    policy.config.device='cuda'
    rename={'observation.images.cam0':'observation.images.camera1','observation.images.cam1':'observation.images.camera2'}
    pre,post=make_pre_post_processors(policy.config,pretrained_path=str(MODEL),preprocessor_overrides={'device_processor':{'device':'cuda'},'rename_observations_processor':{'rename_map':rename}})
    indices=np.linspace(0,len(ds)-1,min(n,len(ds)),dtype=int).tolist()
    rows=[]
    def predict(frame,task,seed):
        policy.reset()
        for p in (pre,post):
            if hasattr(p,'reset'): p.reset()
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        obs={k:v.clone() if torch.is_tensor(v) else v for k,v in frame.items() if k.startswith('observation.')}
        obs['task']=task
        torch.cuda.synchronize(); t=time.perf_counter()
        with torch.inference_mode():
            a=post(policy.select_action(pre(obs)))
        torch.cuda.synchronize(); ms=(time.perf_counter()-t)*1000
        a=torch.as_tensor(a).detach().float().cpu().reshape(-1).numpy()
        if a.size!=6 or not np.isfinite(a).all(): raise ValueError(f'Invalid action shape/value: {a.shape}')
        return a,ms
    for j,idx in enumerate(indices):
        f=ds[idx]; task=f.get('task')
        if not isinstance(task,str) or not task.strip(): raise ValueError(f'No task text at frame {idx}: {task!r}')
        target=torch.as_tensor(f['action']).float().reshape(-1).numpy()
        if target.size!=6 or not np.isfinite(target).all(): raise ValueError('Invalid recorded action')
        seed=1000+j
        pred,ms=predict(f,task,seed)
        vals={k:predict(f,p,seed)[0] for k,p in PROMPTS.items()}
        row={'frame':idx,'recorded_task':task,'recorded_action_mae':float(np.mean(np.abs(pred-target))),'first_action_ms':ms,'red_blue_mae':float(np.mean(np.abs(vals['red']-vals['blue']))),'red_paraphrase_mae':float(np.mean(np.abs(vals['red']-vals['red_para']))),'blue_paraphrase_mae':float(np.mean(np.abs(vals['blue']-vals['blue_para'])))}
        rows.append(row); print(f'Offline {j+1}/{len(indices)}: frame={idx}, MAE={row["recorded_action_mae"]:.4f}',flush=True)
    write_csv(out/'offline_metrics.csv',rows)
    keys=['recorded_action_mae','red_blue_mae','red_paraphrase_mae','blue_paraphrase_mae']
    summary={k:float(np.mean([r[k] for r in rows])) for k in keys}
    summary['mean_first_action_ms_excluding_first']=float(np.mean([r['first_action_ms'] for r in rows[1:]])) if len(rows)>1 else None
    summary.update({'frames':len(rows),'model':str(MODEL),'dataset':REPO,'scope':'Training dataset frames; independent first-action replay, not closed-loop, not language task success or held-out generalization. Same seed per frame across prompts.'})
    (out/'offline_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(['Recorded vs original','Red vs blue','Red vs paraphrase','Blue vs paraphrase'],[summary[k] for k in keys]); ax.set_ylabel('Mean absolute action difference (dataset units)'); ax.set_title('Offline first-action replay — NOT physical success'); ax.tick_params(axis='x',labelrotation=15); fig.tight_layout(); fig.savefig(out/'offline_action_metrics.png',dpi=170); plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['wandb','offline','all'],default='all'); p.add_argument('--frames',type=int,default=20); p.add_argument('--out',type=Path,default=HOME/'Downloads/hw5_evidence'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    if a.frames<1: p.error('--frames must be positive')
    for name,func in [('wandb',lambda:export_wandb(a.out)),('offline',lambda:offline(a.out,a.frames))]:
        if a.mode not in (name,'all'): continue
        try: func()
        except Exception:
            err=traceback.format_exc(); (a.out/f'{name}_error.txt').write_text(err,encoding='utf-8'); print(err,flush=True)
    print('Output:',a.out)
if __name__=='__main__': main()
