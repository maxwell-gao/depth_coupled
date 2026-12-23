"""Audit charged GPU time and summarize only the reserved device telemetry."""
import csv
import datetime
import json
from pathlib import Path
import numpy as np


def telemetry(path, devices):
    samples={device:[] for device in devices}
    with Path(path).open() as f:
        for row in csv.DictReader(f,skipinitialspace=True):
            device=row['index'].strip()
            if device not in samples:continue
            stamp=datetime.datetime.strptime(row['timestamp'].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
            values=[float(row[key].split()[0]) for key in ('utilization.gpu [%]','memory.used [MiB]','power.draw [W]')]
            samples[device].append((stamp,*values))
    result={}
    for device,rows in samples.items():
        if not rows:
            result[device]={'status':'No telemetry samples'};continue
        a=np.asarray(rows);duration=float(a[-1,0]-a[0,0])
        average=np.sum((a[1:,1]+a[:-1,1])*.5*np.diff(a[:,0]))/duration if duration else a[0,1]
        energy=np.sum((a[1:,3]+a[:-1,3])*.5*np.diff(a[:,0]))
        result[device]={'samples':len(rows),'covered_seconds':duration,'time_weighted_utilization_percent':float(average),
                        'peak_sampled_memory_MiB':float(a[:,2].max()),'sampled_energy_joules':float(energy)}
    return result


def ledger_totals(records,budget):
    starts={};ends={}
    for r in records:
        name=r['name']
        if r['stage'] not in budget['stage_limits']:raise ValueError('Unknown budget stage.')
        if r['event']=='start':
            if name in starts:raise ValueError('Repeated job start.')
            starts[name]=r
        elif r['event']=='end':
            if name not in starts or name in ends or starts[name]['stage']!=r['stage']:raise ValueError('Unmatched job end.')
            if r['gpu_hours']<0:raise ValueError('Negative charged time.')
            ends[name]=r
        else:raise ValueError('Unknown ledger event.')
    pending=[r for name,r in starts.items() if name not in ends]
    stages={stage:{'completed_gpu_hours':sum(r['gpu_hours'] for r in ends.values() if r['stage']==stage),
                   'pending_reserved_gpu_hours':sum(r['reserved_gpu_hours'] for r in pending if r['stage']==stage),
                   'limit_gpu_hours':limit} for stage,limit in budget['stage_limits'].items()}
    for v in stages.values():
        v['within_limit']=v['completed_gpu_hours']+v['pending_reserved_gpu_hours']<=v['limit_gpu_hours']+1e-9
    historical=budget['historical_gpu_hours'];charged=sum(r['gpu_hours'] for r in ends.values());reserved=sum(r['reserved_gpu_hours'] for r in pending)
    return {'stages':stages,'historical_gpu_hours':historical,'completed_new_gpu_hours':charged,
            'pending_reserved_gpu_hours':reserved,'total_charged_and_reserved_gpu_hours':historical+charged+reserved,
            'within_total_limit':historical+charged+reserved<=budget['total_gpu_hours']+1e-9,
            'pending_jobs':pending,'completed_jobs':list(ends.values())}


def report(root,budget):
    root=Path(root);records=[json.loads(s) for s in (root/'gpu_ledger.jsonl').read_text().splitlines()]
    result=ledger_totals(records,budget);runs=[]
    for end in result['completed_jobs']:
        run=root/end['name'];manifest=json.loads((run/'manifest.json').read_text());saved_exit=json.loads((run/'exit.json').read_text())
        if end!=saved_exit:raise ValueError('Exit record and ledger differ.')
        if not np.isclose(end['gpu_hours'],end['elapsed_seconds']*manifest['gpus']/3600,rtol=1e-12):raise ValueError('Charged GPU time differs from wall time.')
        devices=manifest['cuda_visible_devices'].split(',')
        entry={'name':end['name'],'stage':end['stage'],'returncode':end['returncode'],'gpu_hours':end['gpu_hours'],
               'wall_seconds':end['elapsed_seconds'],'gpus':manifest['gpus'],'telemetry':telemetry(run/'gpu_telemetry.csv',devices)}
        metrics_path=run/'model/metrics.jsonl'
        if metrics_path.exists():
            metrics=[json.loads(s) for s in metrics_path.read_text().splitlines()]
            if metrics:
                last=metrics[-1];completion_path=run/'model/completion.json'
                completion=json.loads(completion_path.read_text()) if completion_path.exists() else None
                entry['training']={'tokens':last['tokens'],'tokens_per_wrapper_second':last['tokens']/end['elapsed_seconds'],
                                   'estimated_training_flops':last['estimated_training_flops'],'estimated_optimizer_flops_already_in_training':last['estimated_optimizer_flops'],
                                   'estimated_evaluation_flops':last['estimated_evaluation_flops'],
                                   'train_seconds':last['train_seconds'],'optimizer_seconds_within_train':last['optimizer_seconds'],
                                   'evaluation_seconds':last['evaluation_seconds'],
                                   'checkpoint_seconds':completion['checkpoint_seconds'] if completion else last['checkpoint_seconds'],
                                   'peak_allocated_gpu_bytes':last['peak_allocated_gpu_bytes_max_rank'],
                                   'optimizer_state_bytes':last['optimizer_state_bytes_max_rank'],
                                   'complete':completion is not None and end['returncode']==0}
        probes=list((run/'measurements').glob('probe*.json'))
        if probes:
            values=[json.loads(p.read_text()) for p in probes]
            entry['probes']={'count':len(values),'estimated_flops':sum(v['estimated_flops']['total_estimated'] for v in values),
                             'peak_allocated_gpu_bytes':max(v['peak_gpu_bytes'] for v in values),
                             'all_numerical_checks_pass':all(v['numerical_pass'] for v in values),
                             'flop_limits':sorted({v['estimate_limits'] for v in values})}
        if (run/'measurements/jvp_audit.json').exists():
            audit=json.loads((run/'measurements/jvp_audit.json').read_text())
            entry['independent_jvp']={'seconds':audit['jvp_seconds'],'peak_gpu_bytes':audit['peak_jvp_gpu_bytes'],
                                      'estimated_flops':None,'note':'Derivative arithmetic is not estimated. Full job wall time is charged.'}
        runs.append(entry)
    result['runs']=runs
    result['limits']='GPU-hours charge every reserved GPU for the full subprocess wall time. Telemetry covers sampled intervals only and excludes unreserved devices. Sampled utilization is not FLOP utilization. Arithmetic estimates are not hardware instruction counts. Pending reservations are not measured use.'
    return result
