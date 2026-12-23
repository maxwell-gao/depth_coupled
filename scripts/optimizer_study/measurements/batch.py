"""Run one independent paired probe on each reserved GPU."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--batch',required=True);p.add_argument('--out',required=True);a=p.parse_args()
jobs=json.loads(Path(a.batch).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
if len(jobs)>len(devices) or not jobs:raise ValueError('Batch does not match reserved GPUs.')
processes=[];logs=[];start=time.monotonic()
try:
    for index,job in enumerate(jobs):
        log=(out/f'probe_{index}.log').open('w');logs.append(log)
        command=[sys.executable,'scripts/optimizer_study/probe_pair.py','--depth',str(job['depth']),'--seed',str(job['seed']),'--step',str(job['step']),'--role',job['role'],'--out',str(out/f'probe_{index}.json')]
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':devices[index]})
        processes.append(process)
    while any(process.poll() is None for process in processes):
        failed=[process.returncode for process in processes if process.poll() not in (None,0)]
        if failed:raise RuntimeError(f'Probe failed: {failed}')
        time.sleep(.5)
    if any(process.returncode!=0 for process in processes):raise RuntimeError('A probe failed.')
    for index in range(len(jobs)):
        result=json.loads((out/f'probe_{index}.json').read_text())
        if not result['numerical_pass']:raise RuntimeError('Probe numerical check failed.')
    (out/'completion.json').write_text(json.dumps({'passed':True,'jobs':jobs,'wall_seconds':time.monotonic()-start},indent=2)+'\n')
finally:
    for process in processes:
        if process.poll() is None:process.terminate()
    for process in processes:
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
    for log in logs:log.close()
