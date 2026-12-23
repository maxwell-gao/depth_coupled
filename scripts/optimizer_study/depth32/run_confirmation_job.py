"""Reserve staged GPU time and retain every bounded experiment."""
import argparse,datetime,fcntl,hashlib,json,os,signal,subprocess,time,zipfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--stage',required=True,choices=['calibration','training','geometry','scaling','conditional']);p.add_argument('--gpus',type=int,required=True);p.add_argument('--seconds',type=int,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
command=a.command[1:] if a.command[:1]==['--'] else a.command
assert command and 1<=a.gpus<=4 and a.seconds>0
root=Path('results/optimizer_study');plan=json.loads(Path('configs/optimizer_study/depth32/confirmation_budget.json').read_text());ledger=root/'gpu_ledger.jsonl'
with open(root/'budget.lock','w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    records=[json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else [];ended={r['name'] for r in records if r['event']=='end'}
    charges=[r for r in records if r['event']=='end']+[r for r in records if r['event']=='start' and r['name'] not in ended]
    used=sum(r.get('gpu_hours',r.get('reserved_gpu_hours',0)) for r in charges);stage_used=sum(r.get('gpu_hours',r.get('reserved_gpu_hours',0)) for r in charges if r['stage']==a.stage);reserve=(a.seconds+10)*a.gpus/3600
    assert used+reserve+plan['historical_gpu_hours']<=plan['total_gpu_hours'],'Total budget exceeded'
    assert stage_used+reserve<=plan['stage_limits'][a.stage],'Stage budget exceeded'
    if a.stage=='conditional':assert json.loads((root/'conditional_gate.json').read_text())['pass'] is True
    run=root/a.name;run.mkdir();env=os.environ.copy();visible=env.get('CUDA_VISIBLE_DEVICES','0,1,2,3').split(',');assert len(visible)>=a.gpus;env['CUDA_VISIBLE_DEVICES']=','.join(visible[:a.gpus]);env['OMP_NUM_THREADS']='4'
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for base in ['src','scripts/optimizer_study','configs/optimizer_study','tests/optimizer_study'] for p in Path(base).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    with zipfile.ZipFile(run/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in hashes:z.write(path,path)
    manifest={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'name':a.name,'stage':a.stage,'command':command,'gpus':a.gpus,'limit_seconds':a.seconds,'source_sha256':hashes,'hardware':subprocess.check_output(['nvidia-smi','-L'],text=True),'packages':subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True),'cuda_visible_devices':env['CUDA_VISIBLE_DEVICES']}
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with open(ledger,'a') as f:f.write(json.dumps({'event':'start','name':a.name,'stage':a.stage,'reserved_gpu_hours':reserve})+'\n')
    # Keep exclusive ownership for this four-GPU training queue.
    start=time.monotonic()
    with open(run/'console.log','w') as log:
        telemetry=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw','--format=csv','--loop=5','--filename='+str(run/'gpu_telemetry.csv')],stdout=subprocess.DEVNULL,stderr=log)
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);(run/'pid').write_text(str(process.pid));timeout=False
        try:code=process.wait(timeout=a.seconds)
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as err:
            timeout=isinstance(err,subprocess.TimeoutExpired);os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            code=124 if timeout else 130
        finally:telemetry.terminate();telemetry.wait(timeout=10)
    result={'event':'end','name':a.name,'stage':a.stage,'returncode':code,'timeout':timeout,'elapsed_seconds':time.monotonic()-start};result['gpu_hours']=result['elapsed_seconds']*a.gpus/3600
    with open(ledger,'a') as f:f.write(json.dumps(result)+'\n')
    (run/'exit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    raise SystemExit(code)
