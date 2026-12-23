"""DDP train loop with optional expensive cross-layer allocation probes."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from depthresearch.model import TinyLM,nll,layer_groups
from depthresearch.data import TokenStream
from depthresearch.allocator import LayerScale
from depthresearch.controller import probe_quadratic,allocate

p=argparse.ArgumentParser()
p.add_argument('--train',required=True);p.add_argument('--val',required=True)
p.add_argument('--out',required=True);p.add_argument('--mode',choices=['constant','diagonal','adaptive','coupled'],default='constant')
p.add_argument('--vocab',type=int,default=1024);p.add_argument('--width',type=int,default=256)
p.add_argument('--layers',type=int,default=8);p.add_argument('--heads',type=int,default=4)
p.add_argument('--context',type=int,default=128);p.add_argument('--batch',type=int,default=8)
p.add_argument('--steps',type=int,default=500);p.add_argument('--lr',type=float,default=3e-4)
p.add_argument('--probe-every',type=int,default=100);p.add_argument('--eval-every',type=int,default=100)
p.add_argument('--seed',type=int,default=42);p.add_argument('--resume',default='')
p.add_argument('--save-every',type=int,default=0)
p.add_argument('--bf16',action='store_true')
p.add_argument('--warmup',type=int,default=0)
a=p.parse_args()
rank=int(os.getenv('RANK','0'));world=int(os.getenv('WORLD_SIZE','1'));local=int(os.getenv('LOCAL_RANK','0'))
if world>1:
    dist.init_process_group('nccl');torch.cuda.set_device(local)
device=torch.device('cuda',local) if torch.cuda.is_available() else torch.device('cpu')
torch.manual_seed(a.seed);np.random.seed(a.seed+rank)
model=TinyLM(a.vocab,a.width,a.layers,a.heads,a.context).to(device)
groups=layer_groups(model)
opt=torch.optim.AdamW([{'params':g,'lr':a.lr} for g in groups],lr=a.lr,weight_decay=0.1)
start=0
if a.resume:
    ck=torch.load(a.resume,map_location='cpu',weights_only=False)
    model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=int(ck['step'])
module=model
if world>1: model=DDP(model,device_ids=[local] if device.type=='cuda' else None)
train=TokenStream(a.train,a.context,a.seed+rank*100000)
val=TokenStream(a.val,a.context,999+rank)
ctl=LayerScale(groups,mode='adaptive' if a.mode=='adaptive' else 'constant')
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
log=open(out/'metrics.jsonl','a',buffering=1) if rank==0 else None
scale=[1.]*len(groups)
start_time=time.perf_counter();probe_time=0.;train_time=0.
parameter_count=sum(p.numel() for p in module.parameters())
# Dense matmul estimate: forward 24 L d^2 + 4 L T d + 2 d V per token.
# Backward is estimated at twice forward. Norms, activations, and AdamW are excluded.
forward_flops_per_token=24*a.layers*a.width**2+4*a.layers*a.context*a.width+2*a.width*a.vocab
eval_tokens=0
for step in range(start,a.steps):
    model.train();x,y=train.batch(a.batch,device)
    t0=time.perf_counter();opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):
        loss=nll(model(x),y)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
    loss.backward()
    if a.mode=='diagonal':
        vals=ctl.grad_norm_scores();v=np.array(vals);v=1/np.sqrt(np.maximum(v,1e-16));v/=v.mean();scale=np.clip(v,0.5,1.5).tolist()
    if a.mode=='adaptive':
        ctl.update(ctl.grad_norm_scores());scale=ctl.factors()
    warm=min(1.,(step+1)/max(1,a.warmup))
    for pg,s in zip(opt.param_groups,scale):pg['lr']=a.lr*s*warm
    opt.step()
    if device.type=='cuda':torch.cuda.synchronize()
    train_time+=time.perf_counter()-t0
    # Probe from the same checkpoint on rank0. Other ranks wait here.
    if a.mode=='coupled' and (step+1)%a.probe_every==0:
        t1=time.perf_counter()
        if rank==0:
            px,py=train.batch(min(a.batch,2),device)
            module.zero_grad(set_to_none=True)
            probeloss=nll(module(px),py);probeloss.backward()
            directions=[]
            for g in groups:
                ng=torch.sqrt(sum((q.grad.detach().float()**2).sum() for q in g if q.grad is not None)).clamp_min(1e-12)
                directions.append([(-q.grad.detach()/ng) if q.grad is not None else torch.zeros_like(q) for q in g])
            b,G=probe_quadratic(module,px,py,directions)
            scale=allocate(b,G)
            module.zero_grad(set_to_none=True)
            torch.save({'b':b,'gram':G,'scale':scale,'step':step+1},out/f'probe_{step+1}.pt')
        if world>1:
            buf=torch.tensor(scale,dtype=torch.float64,device=device)
            dist.broadcast(buf,src=0);scale=buf.cpu().tolist()
        if device.type=='cuda':torch.cuda.synchronize()
        probe_time+=time.perf_counter()-t1
    if (step+1)%a.eval_every==0 or step==start or step+1==a.steps:
        model.eval()
        val.rng=np.random.default_rng(999+rank)
        with torch.no_grad():
            vl=[]
            for _ in range(8):
                vx,vy=val.batch(a.batch,device)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):
                    vl.append(float(nll(model(vx),vy)))
        eval_tokens+=8*a.batch*a.context*world
        val_loss=float(np.mean(vl))
        if world>1:
            t=torch.tensor([val_loss],device=device);dist.all_reduce(t);val_loss=float(t.item()/world)
        if rank==0:
            item={'step':step+1,'train_loss':float(loss.detach()),'val_nll':val_loss,
                  'train_seconds':train_time,'probe_seconds':probe_time,'wall_seconds':time.perf_counter()-start_time,
                  'nominal_tokens':(step+1)*a.batch*a.context*world,'lr_factors':scale,
                  'parameter_count':parameter_count,'world_size':world,'eval_tokens':eval_tokens,
                  'estimated_train_matmul_flops':3*forward_flops_per_token*(step+1-start)*a.batch*a.context*world,
                  'estimated_eval_matmul_flops':forward_flops_per_token*eval_tokens,
                  'flop_scope':'Dense forward/backward matmuls only. Excludes norms, nonlinearities, AdamW, communication, and probes.',
                  'peak_gpu_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0}
            log.write(json.dumps(item)+'\n');print(json.dumps(item),flush=True)
            torch.save({'model':module.state_dict(),'optimizer':opt.state_dict(),'step':step+1,'config':vars(a)},out/'last.pt')
    if rank==0 and a.save_every and (step+1)%a.save_every==0:
        torch.save({'model':module.state_dict(),'optimizer':opt.state_dict(),'step':step+1,'config':vars(a)},out/f'step_{step+1}.pt')
if log:log.close()
if world>1:dist.destroy_process_group()
