"""Report all direction controls after the frozen final spectral test."""
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest, load_grid
from depthresearch.optimizer_study.descriptive import summarize


root = Path('results/optimizer_study')
out = root / 'direction_description.json'
if out.exists():
    raise FileExistsError(out)
if not (root / 'spectral_final.json').exists():
    raise RuntimeError('Complete the frozen final test first.')
fit, fit_hashes = load_grid(root / 'geometry_fit_selection_manifest.json', ('fit', 'selection'))
final, final_hashes = load_grid(root / 'geometry_final_manifest.json', ('final',))
result = summarize(fit + final)
result['probe_sha256'] = {**fit_hashes, **final_hashes}
result['frozen_final_test_sha256'] = digest(root / 'spectral_final.json')
result['description_protocol_sha256'] = digest(Path('configs/optimizer_study/direction_description.json'))
with out.open('x') as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
    handle.write('\n')
print(json.dumps({'saved': str(out), 'rows': len(result['rows'])}))
