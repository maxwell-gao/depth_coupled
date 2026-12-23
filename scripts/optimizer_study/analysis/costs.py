"""Save a dated resource audit without changing any scientific selection."""
import datetime
import json
from pathlib import Path
from depthresearch.optimizer_study.reporting.costs import report
from depthresearch.optimizer_study.analysis_io import digest

root=Path('results/optimizer_study');budget=json.loads(Path('configs/optimizer_study/budget.json').read_text())
result=report(root,budget);result['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
result['ledger_sha256']=digest(root/'gpu_ledger.jsonl')
out=root/'resource_audits';out.mkdir(exist_ok=True)
name=out/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json')
with name.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'saved':str(name),'completed_GPUh':result['completed_new_gpu_hours'],'pending_reserved_GPUh':result['pending_reserved_gpu_hours'],
                  'within_limits':result['within_total_limit'] and all(v['within_limit'] for v in result['stages'].values())}))
