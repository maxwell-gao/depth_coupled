"""Fresh matched DDP training with complete AdamW or Muon states."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from depthresearch.model import TinyLM,nll,layer_groups
from depthresearch.data import TokenStream
from depthresearch.costs import forward_cost
from depthresearch.optimizer_study.optim import MatchedOptimizer,optimizer_flops

p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args()
cfg=json.loads(Path(a.config).read_text());rank=int(os.getenv('RANK','0'));world=int(os.getenv('WORLD_SIZE','1'));local=int(os.getenv('LOCAL_RANK','0'));device=torch.device('cuda',local)
torch.cuda.set_device(device)
if world>1:dist.init_process_group('nccl')
torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']+rank)
model=TinyLM(**{k:cfg[k] for k in ('vocab','width','layers','heads','context')}).to(device)
checksum=hashlib.sha256()
for name,t in model.state_dict().items():checksum.update(name.encode());checksum.update(t.cpu().numpy().tobytes())
initial_hash=checksum.hexdigest();opt=MatchedOptimizer(model,**cfg['optimizer']);module=model
if world>1:model=DDP(model,device_ids=[local])
train=TokenStream('data/wikitext103/train.bin',cfg['context'],cfg['seed']+rank*100000)
val=TokenStream('data/wikitext103/validation.bin',cfg['context'],999+rank)
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
if rank==0:
    if (out/'metrics.jsonl').exists():raise FileExistsError(out/'metrics.jsonl')
    log=open(out/'metrics.jsonl','w',buffering=1)
    (out/'parameter_groups.json').write_text(json.dumps(opt.parameter_settings(),indent=2))
    torch.save({'model':module.state_dict(),'step':0,'config':cfg,'initial_sha256':initial_hash},out/'initial.pt')
train_hash=hashlib.sha256();start=time.perf_counter();train_seconds=0.;optimizer_seconds=0.;evaluation_seconds=0.;checkpoint_seconds=0.;evaluation_tokens=0
params=sum(t.numel() for t in module.parameters());forward=sum(forward_cost(cfg).values());opt_flops=optimizer_flops(module,opt)
for step in range(1,cfg['steps']+1):
    record=step==1 or step%cfg['eval_every']==0 or step==cfg['steps']
    model.train();x,y=train.batch(cfg['batch'],'cpu');train_hash.update(x.numpy().tobytes());train_hash.update(y.numpy().tobytes());x=x.to(device);y=y.to(device)
    t=time.perf_counter();opt.zero_grad()
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=nll(model(x),y)
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
    loss.backward();opt.set_warmup(min(1.,step/max(1,cfg['warmup'])))
    before=[p.detach().clone() for p in module.parameters()] if record and rank==0 else None
    # Synchronize around optimizer work so its measured time is not hidden by the backward queue.
    torch.cuda.synchronize();topt=time.perf_counter();opt.step();torch.cuda.synchronize();optimizer_seconds+=time.perf_counter()-topt
    train_seconds+=time.perf_counter()-t
    updates=None
    if before is not None:
        changes={id(p):p.detach()-w for p,w in zip(module.parameters(),before)}
        updates=[float(sum(changes[id(p)].double().square().sum() for p in group).sqrt()) for group in layer_groups(module)]
        del before,changes
    if record:
        t=time.perf_counter();model.eval();val.rng=np.random.default_rng(999+rank);vl=[]
        with torch.no_grad():
            for _ in range(8):
                vx,vy=val.batch(cfg['batch'],device)
                with torch.autocast('cuda',dtype=torch.bfloat16):vl.append(nll(model(vx),vy))
        value=torch.stack(vl).mean()
        if world>1:dist.all_reduce(value);value/=world
        torch.cuda.synchronize();evaluation_seconds+=time.perf_counter()-t;evaluation_tokens+=8*cfg['batch']*cfg['context']*world
        if not torch.isfinite(value):raise RuntimeError('Nonfinite validation loss.')
        hashes=[None]*world
        if world>1:dist.all_gather_object(hashes,train_hash.hexdigest())
        else:hashes=[train_hash.hexdigest()]
        tokens=step*cfg['batch']*cfg['context']*world
        memory=torch.tensor([torch.cuda.max_memory_allocated(),opt.state_bytes()],device=device,dtype=torch.int64)
        if world>1:dist.all_reduce(memory,op=dist.ReduceOp.MAX)
        if rank==0:
            row={'step':step,'val_nll':float(value),'train_loss_rank0':float(loss),'tokens':tokens,'initial_sha256':initial_hash,'train_stream_sha256_by_rank':hashes,'world_size':world,'train_seconds':train_seconds,'optimizer_seconds':optimizer_seconds,'evaluation_seconds':evaluation_seconds,'checkpoint_seconds':checkpoint_seconds,'wall_seconds':time.perf_counter()-start,'peak_allocated_gpu_bytes_max_rank':int(memory[0]),'optimizer_state_bytes_max_rank':int(memory[1]),'actual_update_norms':updates,'estimated_training_flops':3*forward*tokens+opt_flops*world*step,'estimated_optimizer_flops':opt_flops*world*step,'estimated_evaluation_flops':forward*evaluation_tokens,'parameter_count':params,'flop_scope':'Forward/backward and approximate elementwise work plus replicated optimizer matrix operations. Communication is timed, not assigned arithmetic FLOPs.'}
            log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
    if step in cfg['save_steps'] or step==cfg['steps']:
        t=time.perf_counter();rngs=[None]*world;local_rng={'numpy':train.rng.bit_generator.state,'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(),'train_stream_sha256':train_hash.hexdigest()}
        if world>1:dist.all_gather_object(rngs,local_rng)
        else:rngs=[local_rng]
        if rank==0:torch.save({'model':module.state_dict(),'optimizer':opt.state_dict(),'step':step,'config':cfg,'initial_sha256':initial_hash,'rng_by_rank':rngs},out/f'step_{step}.pt')
        if world>1:dist.barrier()
        torch.cuda.synchronize();checkpoint_seconds+=time.perf_counter()-t
if rank==0:
    log.close();(out/'completion.json').write_text(json.dumps({'steps':cfg['steps'],'tokens':tokens,'initial_sha256':initial_hash,'training_stream_sha256_by_rank':hashes,'checkpoint_seconds':checkpoint_seconds,'wall_seconds':time.perf_counter()-start,'optimizer_seconds':optimizer_seconds,'numerical_pass':True},indent=2))
if world>1:dist.destroy_process_group()
