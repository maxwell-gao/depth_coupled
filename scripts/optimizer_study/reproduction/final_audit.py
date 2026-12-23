"""Check the complete research scope against saved bytes and terminal jobs."""
import datetime
import itertools
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.reporting.costs import ledger_totals

ROOT = Path('results/optimizer_study')


def read(path):
    return json.loads(Path(path).read_text())


def verify(mapping):
    for path, expected in mapping.items():
        assert digest(path) == expected, path


def main():
    torch.set_num_threads(2)
    checks = {}
    evidence = {}

    def record(name, detail, paths):
        checks[name] = {'verified': True, 'detail': detail, 'evidence': paths}
        for path in paths:
            if Path(path).is_file():
                evidence[path] = digest(path)
        print(name, flush=True)

    objective = '/home/max/.codex/attachments/3964839b-f56d-48eb-a9d8-bd8b8b6480dd/pasted-text-1.txt'
    assert '400 GPU-hours' in Path(objective).read_text()
    verify(read(ROOT / 'prior_identity.json'))
    prior_ck = read('results/mechanism/completion_audit.json')['checkpoint_sha256']
    verify(prior_ck)
    for p in ('configs/analysis_freeze_v2.json', 'configs/mechanism/freeze.json'):
        verify(read(p)['sha256'])
    record('prior_evidence', 'Ten prior result identities, both old source freezes and 36 prior checkpoint identities remain unchanged.',
           [str(ROOT/'prior_identity.json'), 'results/completion_audit.json', 'results/mechanism/completion_audit.json'])

    frozen = []
    for path in sorted(Path('configs/optimizer_study').rglob('*freeze.json')):
        value = read(path)
        verify(value['sha256'])
        frozen.append({'path':str(path),'entries':len(value['sha256']),'sha256':digest(path)})
    selected = read(ROOT/'spectral_selection.json')
    verify(selected['source_sha256']);verify(selected['probe_sha256'])
    for name in ('runtime_amendment.json','state_reference_amendment.json'):
        verify(read(Path('configs/optimizer_study/utility')/name)['sha256'])
    verify(read(ROOT/'utility_selection_freeze.json')['sha256'])
    record('fixed_sources_and_amendments', 'All current freezes, spectral selection inputs and both reviewed runtime amendments match saved bytes.',
           [r['path'] for r in frozen]+[str(ROOT/'spectral_selection.json'),str(ROOT/'utility_selection_freeze.json')])

    dev=read(ROOT/'development_completion_audit.json')
    assert dev['passed'] and dev['runs']==28 and dev['round1_per_family']==12 and dev['round2_per_family']==2
    verify(dev['evidence_sha256'])
    assert dev['selection_sha256']==digest(ROOT/'development_selection.json')
    record('equal_development', 'All 28 development records and their selected settings retain exact source identities. Both families have equal declared search counts.',
           [str(ROOT/'development_completion_audit.json'),str(ROOT/'development_selection.json')])

    checkpoints = {}
    pairs = []
    for depth, seed in itertools.product((8,16,24,32),(11,22,33)):
        paired = []
        initial_models=[]
        for family in ('adamw','muon'):
            folder=ROOT/f'train_{family}_d{depth}_s{seed}'
            ck_audit=read(folder/'checkpoint_audit.json');complete=read(folder/'model/completion.json');ended=read(folder/'exit.json')
            assert ck_audit['passed'] and complete['numerical_pass'] and complete['steps']==32768 and complete['tokens']==268435456
            assert ended['returncode']==0 and not ended['timeout']
            metrics=[json.loads(s) for s in (folder/'model/metrics.jsonl').read_text().splitlines()]
            assert [r['step'] for r in metrics]==[1]+list(range(1024,32769,1024))
            assert all(len(r['actual_update_norms'])==depth+1 and len(r['train_stream_sha256_by_rank'])==4 and r['world_size']==4 for r in metrics)
            assert all(np.isfinite(r['actual_update_norms']).all() for r in metrics)
            initial=torch.load(folder/'model/initial.pt',map_location='cpu',weights_only=False)
            assert initial['initial_sha256']==complete['initial_sha256']
            cfg=initial['config'];assert (cfg['layers'],cfg['seed'],cfg['vocab'],cfg['width'],cfg['heads'],cfg['context'],cfg['warmup'])==(depth,seed,8192,256,4,128,200)
            assert cfg['optimizer']==dev['selected'][family]['optimizer']
            initial_models.append(initial['model'])
            paired.append([(r['step'],r['tokens'],r['initial_sha256'],r['train_stream_sha256_by_rank']) for r in metrics])
            assert [r['step'] for r in ck_audit['checkpoints']]==cfg['save_steps']
            for item in ck_audit['checkpoints']:
                path=folder/f'model/step_{item["step"]}.pt'
                assert item['state_finite'] and digest(path)==item['sha256']
                checkpoints[str(path)]=item['sha256']
        assert paired[0]==paired[1]
        a,b=initial_models
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) and torch.isfinite(a[k]).all() for k in a)
        pairs.append({'depth':depth,'seed':seed,'initial_tensors_identical':len(a),'matched_records':33})
        del initial_models,a,b,initial
    assert len(checkpoints)==192 and len(pairs)==12
    record('fresh_matched_training', 'All 24 runs completed. Twelve initial tensor pairs and all 33 four-rank stream records match. All 192 checkpoint hashes match their finite-state audits.',
           [str(ROOT/'main_training_complete.json'),str(ROOT/'depth32_confirmation_complete.json')])

    data_path=Path('data/wikitext103');manifest=read(data_path/'manifest.json')
    assert digest(data_path/'tokenizer.json')==manifest['tokenizer_sha256']
    indexes={};identities={};titles={}
    iso=read(ROOT/'data_isolation_audit.json');assert iso['passed'] and iso['data_manifest_sha256']==digest(data_path/'manifest.json')
    for split,values in manifest['splits'].items():
        binary=data_path/f'{split}.bin';index=data_path/f'{split}.documents.json';rows=read(index)
        assert digest(binary)==values['sha256'] and digest(index)==iso['splits'][split]['index_sha256']
        assert binary.stat().st_size==values['tokens']*np.dtype(np.uint32).itemsize and len(rows)==values['documents']
        stop=0
        for row in rows:
            assert row['start']==stop;stop+=row['length']
        assert stop==values['tokens']
        indexes[split]=len(rows);identities[split]={r['sha256'] for r in rows};titles[split]={r['title'] for r in rows}
    for a,b in itertools.combinations(indexes,2):
        assert not identities[a]&identities[b] and not titles[a]&titles[b]
    record('data_isolation', 'Tokenizer and all four token files match original hashes. Article indexes have contiguous valid offsets and disjoint exact identities and titles. Existing role and utility-window audit remains valid.',
           ['data/wikitext103/manifest.json',str(ROOT/'data_isolation_audit.json'),'configs/optimizer_study/documents.json','configs/optimizer_study/utility/documents.json'])

    description=read(ROOT/'readout_description.json');assert len(description['rows'])==1728 and len(description['probe_sha256'])==54
    verify(description['probe_sha256']);assert description['frozen_final_test_sha256']==digest(ROOT/'spectral_final.json')
    selected_at=datetime.datetime.fromisoformat(selected['utc'])
    for path in description['probe_sha256']:
        probe=read(path);assert probe['numerical_pass'] and not probe['pilot']
        for item in probe['checkpoints']:
            assert checkpoints[item['path']]==item['sha256']
        if probe['role']=='final':
            wrapper=Path(path).parent.parent/'manifest.json'
            assert selected_at < datetime.datetime.fromisoformat(read(wrapper)['utc'])
    spec=read(ROOT/'spectral_final_audit.json');sel_audit=read(ROOT/'spectral_selection_audit.json')
    assert spec['passed'] and sel_audit['passed'] and sel_audit['selection_sha256']==digest(ROOT/'spectral_selection.json')
    assert spec['final_score_sha256']==digest(ROOT/'spectral_final.json')
    assert spec['h1_gate_pass']=={'natural_native:adamw':False,'natural_native:muon':True,'normalized_common:adamw':False,'normalized_common:muon':True}
    assert spec['h2_gate_pass'] is True
    record('functional_geometry_and_heldout_prediction', 'All 54 numerical probes and 1728 readout records retain identities. Final launches follow predictor selection. Audited primary, secondary and H2 decisions match the unmodified score.',
           [str(ROOT/p) for p in ('geometry_complete.json','spectral_final_audit.json','spectral_selection_audit.json','readout_description.json','direction_description.json','summaries/spectral.json')])

    depth=read(ROOT/'depth32_scaling_confirmation.json');depth_audit=read(ROOT/'depth32_scaling_confirmation_audit.json')
    assert depth_audit['passed'] and depth_audit['analysis_sha256']==digest(ROOT/'depth32_scaling_confirmation.json')
    assert set(depth['axes'])=={'tokens','training_flops','total_flops','gpu_seconds'}
    assert all(not r['all_three_absolute_errors_at_most_0_01'] for forms in depth['primary_final_tokens'].values() for r in forms.values())
    utility=read(ROOT/'utility_final.json');utility_audit=read(ROOT/'utility_final_audit.json')
    assert utility_audit['passed_audit'] and utility_audit['utility_final_sha256']==digest(ROOT/'utility_final.json')
    assert utility['pass'] is False and utility['full_training_allowed'] is False
    verify(utility['input_sha256'])
    record('depth_scaling_and_conditional_stop', 'All four forms and four budget axes are retained. All eight added-depth gates fail. Independent utility confirmation fails; complete intervention training is prohibited and no alternative allocation was searched.',
           [str(ROOT/p) for p in ('scaling_analysis.json','depth32_scaling_confirmation.json','depth32_scaling_confirmation_audit.json','utility_final.json','utility_final_audit.json','conditional_gate.json','utility_runtime_complete.json')])

    budget=read('configs/optimizer_study/depth32/confirmation_budget.json')
    ledger=[json.loads(s) for s in (ROOT/'gpu_ledger.jsonl').read_text().splitlines()]
    total=ledger_totals(ledger,budget);resource=read(ROOT/'resource_final.json')
    assert not total['pending_jobs'] and total['within_total_limit'] and all(v['within_limit'] for v in total['stages'].values())
    assert total['completed_new_gpu_hours']==resource['completed_new_gpu_hours']
    assert total['total_charged_and_reserved_gpu_hours']==resource['total_charged_and_reserved_gpu_hours']
    assert total['stages']['conditional']['completed_gpu_hours']==0
    archive=read(ROOT/'reproduction_audits/20261023T024310/audit.json')
    assert archive['passed'] and archive['completed_jobs']==len(total['completed_jobs'])==86 and not archive['pending_job_names']
    assert archive['ledger_snapshot_sha256']==digest(ROOT/'gpu_ledger.jsonl')
    for row in archive['jobs']:
        folder=ROOT/row['name'];assert digest(folder/'source.zip')==row['archive_sha256'] and digest(folder/'manifest.json')==row['manifest_sha256']
        assert read(folder/'exit.json') in total['completed_jobs']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    record('budget_and_reproduction', 'All 86 jobs are terminal. Ledger totals reproduce and all stage caps pass. Source archives and manifests match the completed archive audit. No GPU process remains.',
           [str(ROOT/p) for p in ('resource_final.json','gpu_ledger.jsonl','reproduction_audits/20261023T024310/audit.json')])

    source=read(ROOT/'report_material/final_report_sources.json');report=Path('docs/optimizer_study/report.md');assert digest(report)==source['report_sha256'];verify(source['input_sha256'])
    text=report.read_text();missing=[];long=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if not target.startswith(('http:','https:','#')) and not (report.parent/target.split('#')[0]).exists():missing.append(target)
    for i,line in enumerate(text.splitlines(),1):
        if not line or line.startswith(('#','|','[','!')):continue
        for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z])',line):
            if len(sentence.split())>25:long.append(i)
    assert not missing and not long
    for phrase in ('local utility gate failed','No spectral change','not full Jacobian','113.564390'):
        assert phrase.lower() in text.lower(),phrase
    figures=[]
    for path in (ROOT/'figures').rglob('*.png'):
        figures.append(str(path));assert path.stat().st_size>1000
    assert len(figures)>=9
    counts=[]
    for folder,dirs,files in os.walk('.'):
        dirs[:]=[d for d in dirs if d not in {'.venv','.git','.pytest_cache','__pycache__'}]
        py=sum(p.endswith('.py') for p in files);md=sum(p.endswith('.md') for p in files)
        assert py<=10 and md<=5,(folder,py,md)
        if py or md:counts.append({'directory':folder,'python':py,'markdown':md})
    record('report_and_layout', 'Final report source hashes and all local links match. Plain prose passes the 25-word sentence review. All project directories meet file limits. Scientific claims were reviewed separately; this is not an automated ASD vocabulary certification.',
           [str(report),str(ROOT/'report_material/final_report_sources.json')])
    result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'passed':True,'objective_sha256':digest(objective),
            'checks':checks,'frozen_lists':frozen,'matched_pairs':pairs,'checkpoint_sha256':checkpoints,
            'data_documents':indexes,'directory_counts':counts,'figure_paths':figures,'evidence_sha256':evidence,
            'source_sha256':digest(__file__),'scientific_result':{'h1':spec['h1_gate_pass'],'h2':True,'h3_all_eight_forms_fail':True,'h4_local_utility':False,'full_intervention_training_allowed':False},
            'total_gpu_hours':total['total_charged_and_reserved_gpu_hours'],
            'scope':'Current byte and metadata audit reuses the linked tensor and score audits after identity checks. It is not a new training replay, an independent statistical method or a proof of an asymptotic law. The requirement-by-requirement review is saved separately.'}
    with (ROOT/'completion_audit.json').open('x') as handle:
        json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps({'passed':True,'checkpoint_count':len(checkpoints),'pairs':len(pairs),'gpu_hours':result['total_gpu_hours']}),flush=True)


if __name__=='__main__':
    main()
