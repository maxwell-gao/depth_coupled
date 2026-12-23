"""Save all fitted coefficients and the selection decision before final probes."""
import argparse
import datetime
import json
from pathlib import Path
from depthresearch.optimizer_study.analysis_io import digest, load_grid
from depthresearch.optimizer_study.selection import select

p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--out', default='results/optimizer_study/spectral_selection.json')
a = p.parse_args()
out = Path(a.out)
if out.exists():
    raise FileExistsError(out)
items, probe_hashes = load_grid(a.manifest, ('fit', 'selection'))
result = select(items)
paths = sorted(set(Path('src/depthresearch').rglob('*.py')) |
               set(Path('scripts/optimizer_study').rglob('*.py')) |
               set(Path('configs/optimizer_study').glob('*.json')))
result.update({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'probe_sha256': probe_hashes, 'manifest_sha256': digest(a.manifest),
               'source_sha256': {str(path): digest(path) for path in paths},
               'scope': 'Fit and selection only. No final measurement was loaded.'})
with out.open('x') as f:
    json.dump(result, f, indent=2, allow_nan=False)
    f.write('\n')
print(json.dumps({'saved': str(out), 'sha256': digest(out)}))
