"""Run the final test once with saved coefficients and all fixed controls."""
import argparse
import json
from pathlib import Path
from depthresearch.optimizer_study.analysis_io import digest, load_grid
from depthresearch.optimizer_study.scoring import evaluate, gates

p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--selection', default='results/optimizer_study/spectral_selection.json')
p.add_argument('--out', default='results/optimizer_study/spectral_final.json')
a = p.parse_args(); out = Path(a.out)
if out.exists():
    raise FileExistsError(out)
selection = json.loads(Path(a.selection).read_text())
for path, expected in selection['source_sha256'].items():
    if digest(path) != expected:
        raise ValueError(f'Selected model source changed: {path}')
for path, expected in selection['probe_sha256'].items():
    if digest(path) != expected:
        raise ValueError(f'Fit or selection measurement changed: {path}')
items, hashes = load_grid(a.manifest, ('final',))
h1, h2 = evaluate(items, selection)
result = {'selection_sha256': digest(a.selection), 'final_probe_sha256': hashes,
          'gates': gates(h1, h2), 'h1_rows': h1, 'h2_rows': h2}
with out.open('x') as f:
    json.dump(result, f, indent=2, allow_nan=False)
    f.write('\n')
print(json.dumps({'saved': str(out), 'gates': result['gates']}))
