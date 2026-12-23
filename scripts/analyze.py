"""Test H1 with a leave-one-probe-out spectral prediction control."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--probes',nargs='+',required=True)
p.add_argument('--out',required=True)
a=p.parse_args()
if len(a.probes)<6:raise SystemExit('Need at least six independent probe files.')
x=[];y=[]
for path in a.probes:
    d=json.loads(Path(path).read_text())
    A=np.array(d['readout_corr'],dtype=float)
    B=np.array(d['function_update_corr'],dtype=float)[1:,1:]
    if A.shape!=B.shape:raise SystemExit('Probe shapes do not match.')
    if not np.isfinite(A).all() or not np.isfinite(B).all():raise SystemExit('Invalid probe values.')
    # Sorted spectrum is the simple descriptive test. Control includes spectrum mean.
    x.append(np.linalg.eigvalsh(A)[::-1])
    y.append(np.linalg.eigvalsh(B)[::-1])
x=np.array(x);y=np.array(y)
if len(set(map(len,x)))>1:raise SystemExit('Compare equal model depths in one run.')
# Leave-one-out is diagnostic only. Held-out model or training seed is required for claims.
pred=[];simple=[]
for i in range(len(x)):
    tr=np.arange(len(x))!=i
    xm=x[tr].mean(0);ym=y[tr].mean(0)
    # Fit global gain and offset, not one parameter per eigenvalue.
    xx=(x[tr]-xm).reshape(-1)
    yy=(y[tr]-ym).reshape(-1)
    slope=float(xx@yy/(xx@xx+1e-8))
    pred.append(ym+slope*(x[i]-xm))
    simple.append(ym)
pred=np.array(pred);simple=np.array(simple)
out={'n_probes':len(x),'spectral_mse':float(np.mean((pred-y)**2)),
     'constant_spectrum_mse':float(np.mean((simple-y)**2)),
     'passes_weak_control':bool(np.mean((pred-y)**2)<np.mean((simple-y)**2)),
     'warning':'Leave-one-probe-out is a smoke-level correlation check. It is not an H1 confirmation. Use held-out depth, seed, and checkpoint tests.'}
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
Path(a.out).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
