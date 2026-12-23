"""Save each utility freeze before its permitted measurements."""
import argparse
import ast
import datetime
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest


def verify(freeze):
    for path, expected in freeze['sha256'].items():
        assert digest(path) == expected, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('pilot', 'development', 'selection'), required=True)
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    config = Path('configs/optimizer_study/utility')
    if args.phase == 'selection':
        parent = config / 'confirmation_freeze.json'
        freeze = json.loads(parent.read_text())
        verify(freeze)
        selection_path = root / 'utility_selection.json'
        selected = json.loads(selection_path.read_text())
        assert selected['scope'] == 'Calibration utility only; no confirmation result loaded.'
        assert not (root / 'utility_final.json').exists()
        for path, expected in selected['input_sha256'].items():
            assert digest(path) == expected, path
        mapping = {**freeze['sha256'], str(parent): digest(parent), str(selection_path): digest(selection_path),
                   **selected['input_sha256']}
        out = root / 'utility_selection_freeze.json'
        scope = 'Calibration position selection only. No utility confirmation measurement has started.'
    else:
        if args.phase == 'development':
            pilot = json.loads((root / 'utility_pilot_audit.json').read_text())
            assert pilot['passed'] and pilot['cost_projection_pass']
            verify(json.loads((config / 'pilot_freeze.json').read_text()))
            assert not (root / 'utility_selection.json').exists()
            out = config / 'confirmation_freeze.json'
        else:
            assert not (root / 'utility_pilot_manifest.json').exists()
            assert '18 passed' in (root / 'utility_implementation/tests_before_pilot_freeze.log').read_text()
            out = config / 'pilot_freeze.json'
        paths = []
        for base in ('src', 'scripts/optimizer_study', 'configs/optimizer_study', 'tests/optimizer_study'):
            paths += [p for p in Path(base).rglob('*') if p.is_file() and p.suffix in ('.py', '.json') and '__pycache__' not in p.parts]
        paths += [root / s for s in ('spectral_selection.json', 'spectral_final_audit.json', 'prior_identity.json')]
        if args.phase == 'development':
            paths.append(root / 'utility_pilot_audit.json')
        for path in paths:
            if path.suffix == '.py':
                ast.parse(path.read_text())
        mapping = {str(p): digest(p) for p in sorted(set(paths))}
        scope = ('Utility pilot sources, fixed design, articles and execution plan. No utility GPU measurement has started.'
                 if args.phase == 'pilot' else 'Full utility sources fixed after the calibration numerical pilot, before development and confirmation.')
    result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'scope': scope, 'sha256': mapping}
    with out.open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps({'saved': str(out), 'files': len(mapping), 'scope': scope}), flush=True)


if __name__ == '__main__':
    main()
