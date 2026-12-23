"""Report total time for a saved training log, including probe work."""
import argparse,json
p=argparse.ArgumentParser();p.add_argument('metrics');a=p.parse_args()
rows=[json.loads(s) for s in open(a.metrics) if s.strip()]
if not rows:raise SystemExit('No data.')
r=rows[-1]
print(json.dumps({'last_step':r['step'],'validation_nll':r['val_nll'],
  'train_seconds':r['train_seconds'],'probe_seconds':r['probe_seconds'],
  'wall_seconds':r['wall_seconds'],'tokens':r['nominal_tokens'],
  'note':'Total GPU FLOPs must be profiled separately; this file only measures elapsed time.'},indent=2))
