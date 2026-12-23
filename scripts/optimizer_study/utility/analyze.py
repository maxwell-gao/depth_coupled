"""Select only the calibration control, or score the fixed confirmation."""
import argparse
import datetime
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.utility.inputs import load_cases
from depthresearch.optimizer_study.utility.scoring import confirm, select_position


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('development', 'confirmation'), required=True)
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    out = root / ('utility_selection.json' if args.phase == 'development' else 'utility_final.json')
    if out.exists():
        raise FileExistsError(out)
    cases, hashes = load_cases(args.manifest, args.phase)
    if args.phase == 'development':
        result = select_position(cases)
    else:
        selection_path = root / 'utility_selection.json'
        selection_freeze = json.loads((root / 'utility_selection_freeze.json').read_text())
        for path, expected in selection_freeze['sha256'].items():
            assert digest(path) == expected, path
        result = confirm(cases, json.loads(selection_path.read_text()))
        result['selection_sha256'] = digest(selection_path)
    result['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result['input_sha256'] = hashes
    result['manifest_sha256'] = digest(args.manifest)
    with out.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    if args.phase == 'confirmation':
        gate = root / 'conditional_gate.json'
        with gate.open('x') as handle:
            json.dump({'pass': result['pass'], 'utility_final_sha256': digest(out),
                       'scope': 'Independent local utility gate. Complete training needs a new frozen protocol.'}, handle, indent=2)
            handle.write('\n')
    print(json.dumps({'saved': str(out), 'pass': result.get('pass')}), flush=True)


if __name__ == '__main__':
    main()
