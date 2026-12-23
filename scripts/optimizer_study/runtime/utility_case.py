"""Run paired local branches after their source and article freeze."""
import argparse
import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.geometry import load_checkpoint
from depthresearch.optimizer_study.utility.allocation import position_coefficients
from depthresearch.optimizer_study.utility.branches import run_branch
from depthresearch.optimizer_study.utility.preparation import prepare, sync


def prepare_with_isolated_reference(model, optimizer, checkpoint, *arguments):
    """Keep an independent source snapshot for the unchanged restoration check."""
    return prepare(model, optimizer, copy.deepcopy(checkpoint), *arguments)


def main():
    case_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('pilot', 'development', 'confirmation'), required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    config_root = Path('configs/optimizer_study/utility')
    freeze_name = 'pilot_freeze.json' if args.phase == 'pilot' else 'confirmation_freeze.json'
    freeze = json.loads((config_root / freeze_name).read_text())
    for path, expected in freeze['sha256'].items():
        assert digest(path) == expected, path
    assert json.loads((root / 'spectral_final_audit.json').read_text())['h1_gate_pass']['natural_native:muon']
    amendment_path = config_root / 'state_reference_amendment.json'
    amendment = json.loads(amendment_path.read_text())
    for path, expected in amendment['sha256'].items():
        assert digest(path) == expected, path
    documents = json.loads((config_root / 'documents.json').read_text())
    if args.phase == 'pilot':
        assert (args.depth, args.seed, args.step) == (8, 22, 20480)
        adaptation = documents['adaptation_calibration'][:2]
        evaluation = documents['adaptation_calibration'][:2]
        steps = 2
        exponents = [-.5, 0., .5]
    elif args.phase == 'development':
        assert args.depth in (8, 16) and args.seed == 11 and args.step == 20480
        adaptation = documents['adaptation_calibration'][:8]
        evaluation = documents['adaptation_calibration'][8:]
        steps = 64
        exponents = [-.5, 0., .5]
    else:
        assert args.depth == 24 and args.seed in (11, 22, 33) and args.step in (20480, 28672)
        selected = json.loads((root / 'utility_selection.json').read_text())
        assert selected['scope'] == 'Calibration utility only; no confirmation result loaded.'
        adaptation = documents['adaptation_calibration']
        evaluation = documents['confirmation_test']
        steps = 64
        exponents = [selected['position_exponent']]
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    selection_path = root / 'spectral_selection.json'
    selection = json.loads(selection_path.read_text())
    checkpoint_paths = {f: root / f'train_{f}_d{args.depth}_s{args.seed}/model/step_{args.step}.pt'
                        for f in ('adamw', 'muon')}
    checkpoint_hashes = {f: digest(p) for f, p in checkpoint_paths.items()}
    for family, path in checkpoint_paths.items():
        audit = json.loads((path.parent.parent / 'checkpoint_audit.json').read_text())
        assert audit['passed']
        expected = {r['step']: r['sha256'] for r in audit['checkpoints']}
        assert expected[args.step] == checkpoint_hashes[family]
    direction_seed = 7991 if args.step == 20480 else 8991
    started = time.perf_counter()
    model, optimizer, ck = load_checkpoint(checkpoint_paths['muon'])
    sync()
    preparation_loading = time.perf_counter() - started
    preparation_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    allocation = prepare_with_isolated_reference(model, optimizer, ck, checkpoint_hashes['muon'], selection, adaptation, direction_seed)
    sync()
    allocation['peak_allocated_gpu_bytes'] = torch.cuda.max_memory_allocated()
    preparation_wall = time.perf_counter() - preparation_started
    initial_hash = ck['initial_sha256']
    del model, optimizer, ck
    gc.collect()
    torch.cuda.empty_cache()
    methods = ['native_muon', 'native_adamw', 'candidate', 'controls'] + [f'position:{p}' for p in exponents]
    order = np.random.default_rng(args.depth * 100000 + args.seed * 100 + args.step).permutation(methods).tolist()
    results = {}
    measured_branches = {}
    matched_batches = None
    for method in order:
        sync()
        started = time.perf_counter()
        family = 'adamw' if method == 'native_adamw' else 'muon'
        model, optimizer, ck = load_checkpoint(checkpoint_paths[family])
        assert ck['initial_sha256'] == initial_hash
        sync()
        loading = time.perf_counter() - started
        if method in ('candidate', 'controls'):
            coefficients = allocation[method]
            overhead = preparation_loading + allocation['cost_seconds'][method]
        elif method.startswith('position:'):
            before = time.perf_counter()
            coefficients = position_coefficients(args.depth, float(method.split(':')[1])).tolist()
            overhead = time.perf_counter() - before
        else:
            coefficients, overhead = None, 0.
        result = run_branch(model, optimizer, ck, evaluation, direction_seed, coefficients,
                            overhead, loading, out / f'{method.replace(":", "_")}.pt', steps)
        sync()
        measured_branches[method] = time.perf_counter() - started
        if matched_batches is None:
            matched_batches = result['training_batch_sha256']
        assert matched_batches == result['training_batch_sha256'], 'Branch training tokens differ.'
        results[method] = result
        print(json.dumps({'completed': method, 'steps': steps, 'seconds': result['points'][-1]['gpu_seconds']}), flush=True)
        del model, optimizer, ck
        gc.collect()
        torch.cuda.empty_cache()
    case_wall = time.perf_counter() - case_started
    shared_seconds = max(0., case_wall - sum(measured_branches.values()) - preparation_loading - preparation_wall)
    output = {'phase': args.phase, 'depth': args.depth, 'seed': args.seed, 'step': args.step,
              'numerical_pass': True, 'implementation_amendment_sha256': digest(amendment_path), 'checkpoint_sha256': checkpoint_hashes,
              'selection_sha256': digest(selection_path), 'freeze_sha256': digest(config_root / freeze_name),
              'documents_sha256': digest(config_root / 'documents.json'),
              'allocation': allocation, 'order': order, 'methods': results,
              'case_measured_seconds': case_wall, 'branch_measured_seconds': measured_branches,
              'shared_unallocated_seconds': shared_seconds,
              'cost_completion_rule': 'Before scoring, add all shared unallocated time plus wrapper elapsed minus case measured time to every branch point. Charge this overhead in full to each hypothetical standalone method; do not amortize it across methods. The wrapper ledger retains actual total cost. Clamp only a negative timing difference from clock resolution to zero.',
              'limits': 'Paired local continuations from existing training seeds. All branches share new training tokens. This is not a complete-training result.'}
    with (out / 'result.json').open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
