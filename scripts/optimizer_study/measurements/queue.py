"""Run bounded probes, select on calibration data, then score final data."""
import json
import subprocess
import sys
from pathlib import Path
from depthresearch.optimizer_study.analysis_io import digest

ROOT=Path('results/optimizer_study')


def batches(jobs):
    result=[]
    for role in ('fit','selection','final'):
        for depth in (8,16,24):
            subset=[j for j in jobs if j['role']==role and j['depth']==depth]
            for offset in range(0,len(subset),4):
                group=subset[offset:offset+4]
                result.append({'name':f'geometry_{role}_d{depth}_{offset//4}','jobs':group,
                               'gpus':len(group),'limit_seconds':max(j['limit_seconds'] for j in group)+30})
    return result


def exact_write(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError(f'Existing manifest differs: {path}')
    else:path.write_text(json.dumps(value,indent=2)+'\n')


def verify_freeze():
    freeze=json.loads(Path('configs/optimizer_study/geometry_freeze.json').read_text())
    for path,expected in freeze['sha256'].items():
        if digest(path)!=expected:raise ValueError(f'Probe source changed: {path}')


def verify_selection():
    selection=json.loads((ROOT/'spectral_selection.json').read_text())
    for table in ('source_sha256','probe_sha256'):
        for path,expected in selection[table].items():
            if digest(path)!=expected:raise ValueError(f'Selection input changed: {path}')


def main():
    verify_freeze()
    complete=json.loads((ROOT/'main_training_complete.json').read_text())
    if not complete['passed'] or complete['runs']!=18 or complete['matched_pairs']!=9:raise ValueError('Main training is not complete.')
    pilot=json.loads((ROOT/'geometry_numerical_pilot/measurements/jvp_audit.json').read_text())
    if not pilot['passed']:raise ValueError('Independent derivative gate failed.')
    projection=json.loads((ROOT/'geometry_projection.json').read_text());groups=batches(projection['jobs'])
    batch_root=Path('configs/optimizer_study/geometry_batches');batch_root.mkdir(exist_ok=True)
    for group in groups:exact_write(batch_root/f"{group['name']}.json",group['jobs'])
    manifests={'fit_selection':[],'final':[]}
    for group in groups:
        for index,job in enumerate(group['jobs']):
            manifest='final' if job['role']=='final' else 'fit_selection'
            manifests[manifest].append({'role':job['role'],'path':str(ROOT/group['name']/f'measurements/probe_{index}.json')})
    for name,entries in manifests.items():exact_write(ROOT/f'geometry_{name}_manifest.json',entries)
    exact_write(ROOT/'geometry_schedule.json',{'batches':groups,'projection_sha256':digest(ROOT/'geometry_projection.json')})
    for number,group in enumerate(groups):
        verify_freeze()
        if group['jobs'][0]['role']=='final':
            if not (ROOT/'spectral_selection.json').exists():
                subprocess.run([sys.executable,'scripts/optimizer_study/analysis/select.py','--manifest',str(ROOT/'geometry_fit_selection_manifest.json')],check=True)
            verify_selection()
        run=ROOT/group['name']
        if run.exists():
            exit_record=json.loads((run/'exit.json').read_text())
            done=json.loads((run/'measurements/completion.json').read_text())
            if exit_record['returncode']!=0 or not done['passed'] or done['jobs']!=group['jobs']:raise ValueError(f'Cannot reuse failed or mismatched batch: {run}')
            continue
        # Include every remaining hard reservation before the next bounded launch.
        ledger=[json.loads(line) for line in (ROOT/'gpu_ledger.jsonl').read_text().splitlines()]
        used=sum(r['gpu_hours'] for r in ledger if r['event']=='end' and r['stage']=='geometry')
        remaining=sum((g['limit_seconds']+10)*g['gpus']/3600 for g in groups[number:])
        if used+remaining>70:raise RuntimeError('Remaining geometry hard limits exceed the stage budget.')
        print(json.dumps({'launch':group['name'],'gpus':group['gpus'],'seconds':group['limit_seconds'],'remaining_hard_GPUh':remaining}),flush=True)
        subprocess.run([sys.executable,'scripts/optimizer_study/run_job.py','--name',group['name'],'--stage','geometry',
                        '--gpus',str(group['gpus']),'--seconds',str(group['limit_seconds']),'--',sys.executable,
                        'scripts/optimizer_study/measurements/batch.py','--batch',str(batch_root/f"{group['name']}.json"),
                        '--out',str(run/'measurements')],check=True)
        # Check observed cost before a larger or later batch. Do not change limits from spectral scores.
        elapsed=json.loads((run/'exit.json').read_text())['elapsed_seconds']
        expected=max(j['expected_seconds'] for j in group['jobs'])
        if elapsed>1.4*expected:raise RuntimeError('Probe cost exceeded its projection; review remaining budget before continuing.')
    subprocess.run([sys.executable,'scripts/optimizer_study/analysis/score.py','--manifest',str(ROOT/'geometry_final_manifest.json')],check=True)
    (ROOT/'geometry_complete.json').write_text(json.dumps({'passed':True,'batch_count':len(groups),'probe_count':len(projection['jobs']),
                                                         'final_score_sha256':digest(ROOT/'spectral_final.json')},indent=2)+'\n')


if __name__=='__main__':main()
