"""Run the finite mechanism grid under a separate 12 GPU-hour cap."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

freeze=json.loads(Path('configs/mechanism/freeze.json').read_text())
for role in ('discovery','confirmation'):
    for depth in (8,16,24):
        for seed in (11,22,33):
            for p,h in freeze['sha256'].items():
                assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
            name=f'mechanism_{role}_d{depth}_s{seed}';root=Path('results')/name
            if root.exists():raise FileExistsError(root)
            ledger=[json.loads(x) for x in Path('results/gpu_ledger.jsonl').read_text().splitlines()]
            used=sum(r['gpu_hours'] for r in ledger if r['event']=='end' and r['name'].startswith('mechanism_'))
            assert used+1810/3600<12
            cmd=[sys.executable,'scripts/run_job.py','--name',name,'--gpus','1','--seconds','1800','--',sys.executable,'scripts/mechanism/probe_pair.py','--depth',str(depth),'--seed',str(seed),'--role',role,'--out',str(root/'probe.json')]
            print('Start',name,flush=True);subprocess.run(cmd,check=True,env={**os.environ,'OMP_NUM_THREADS':'4'})
            assert json.loads((root/'probe.json').read_text())['numerical_pass']
print('All 18 planned pairs passed numerical checks.',flush=True)
