"""Describe layer errors only after the frozen final spectral test is saved."""
import json
from pathlib import Path
from depthresearch.optimizer_study.analysis_io import load_grid,digest
from depthresearch.optimizer_study.reporting.readouts import describe

root=Path('results/optimizer_study');out=root/'readout_description.json'
if out.exists():raise FileExistsError(out)
if not (root/'spectral_final.json').exists():raise RuntimeError('Complete the frozen final test first.')
fit,fit_hashes=load_grid(root/'geometry_fit_selection_manifest.json',('fit','selection'))
final,final_hashes=load_grid(root/'geometry_final_manifest.json',('final',))
result=describe(fit+final);result['probe_sha256']={**fit_hashes,**final_hashes}
result['frozen_final_test_sha256']=digest(root/'spectral_final.json')
with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'saved':str(out),'unique_readout_rows':len(result['rows'])}))
