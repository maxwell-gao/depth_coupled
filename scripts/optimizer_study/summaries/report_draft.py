"""Build the research draft from checked report material."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

root = Path.cwd()
results = root / 'results/optimizer_study'
paths = [results / 'report_material' / name for name in
         ('methods.json', 'spectral_results.json', 'inverse_depth_reference_check.json', 'optimizer_reference_check.json')]
methods, spectral, inverse, references = [json.loads(p.read_text()) for p in paths]
for name, expected in methods['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
for name, expected in spectral['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
components = json.loads((results / 'figures/components/audit.json').read_text())
gaps = json.loads((results / 'summaries/eigengaps.json').read_text())
assert components['passed']
lines = ['# Draft research report on optimizer dependent depth geometry', '',
         'Status: incomplete. Depth confirmation, local utility and the final cost audit remain pending.', '',
         'The primary spectral prediction gate passed for Muon and failed for AdamW in the new matched study.',
         'The predictive model and direction identity gate also passed.',
         'These results justify the frozen local utility test. They do not establish a compute-efficient optimizer.', '',
         '## Methods and prior evidence', '']
for section in methods['sections']:
    lines += ['### ' + section['title'], '']
    for paragraph in section['text']:
        lines += [paragraph, '']
lines += ['## Measured spectral results', '']
for paragraph in spectral['paragraphs']:
    lines += [paragraph, '']
lines += ['### Complete gate outcomes', '',
          '| Target | Optimizer | Passed | Comparisons | Failed comparisons |',
          '| --- | --- | --- | ---: | ---: |']
for key, value in spectral['h1_details'].items():
    target, family = key.split(':')
    lines.append(f"| {target} | {family} | {value['pass']} | {value['comparison_count']} | {len(value['failed_comparisons'])} |")
lines += ['', 'The saved audit recomputed all clustered bootstrap gates.',
          'The complete tables retain all controls, methods and descriptive metrics.', '',
          '[Gate audit](../../results/optimizer_study/spectral_final_audit.json)', '',
          '[All gate comparisons](../../results/optimizer_study/tables/h1_gate_comparisons.csv)', '',
          '### Measured component errors', '',
          'In the primary AdamW comparison at depth 24 and step 32768, the selected predictor had greater leading-vector error than the sharpness control.',
          'Its lower errors for effective rank and leading eigenvalue share partly offset this difference.', '',
          '| Component | Sharpness error minus selected error |', '| --- | ---: |']
contrast = next(r for r in components['depth24_component_contrasts'] if r['target'] == 'natural_native' and r['family'] == 'adamw' and r['step'] == 32768)
for key, value in contrast['sharpness_minus_candidate_error'].items():
    lines.append(f'| {key} | {value:.9f} |')
lines += ['', 'A positive difference favors the selected predictor. These component differences are descriptive and have no new confidence bounds.', '',
          '![Primary component errors](../../results/optimizer_study/figures/components/natural_native.png)', '',
          'Bars show the range of three seed means. They are not confidence intervals. Panels use separate vertical ranges.', '',
          '### Measured target eigengaps', '']
gap = next(r for r in gaps['results'] if r['target_mode'] == 'natural_native' and r['family'] == 'adamw' and r['depth'] == 24)
late = gap['checkpoints']['32768']
lines += [f"At depth 24 and step 32768, the primary AdamW target had mean relative eigengap {late['relative_gap_mean']:.6f}.",
          f"The minimum across 96 observations was {late['relative_gap_minimum']:.6f}.",
          'The relative eigengap is the difference between the two largest eigenvalues, divided by the largest eigenvalue.', '',
          'INFERRED: The leading-vector error increase does not require nearly equal leading target eigenvalues in these observations.',
          'This check does not show that the target eigenvector stays fixed during training.',
          'It does not establish the cause of the prediction failure.', '',
          '[Full eigengap description](../../results/optimizer_study/summaries/eigengaps.json)', '',
          '## Reference definitions and limits', '']
for source in inverse['sources']:
    lines += [f"[Inverse-depth reference {source['version']}]({source['url']})", '', source['summary'], '']
for source in references['sources']:
    lines += [f"[{source['name']}]({source['url']})", '', source['scope'], '']
lines += ['## Remaining confirmation results', '',
          'Depth-32 confirmation will retain all four saved scaling predictions and the fixed error threshold.',
          'The local utility decision will include all measurement and update costs.',
          'A failed local utility gate stops this intervention. It does not reject every possible depth-aware optimizer.',
          'A passed local gate still requires a separate complete-training comparison.', '',
          '## Reproduction and final audit', '',
          'The final report must include the complete run inventory, source identities, numerical audits and measured cost totals.',
          'It must also include depth confirmation, the utility decision and the final requirement audit.',
          'The earlier negative studies and their numerical amendment remain unchanged.', '']
folder = root / 'docs/optimizer_study'
folder.mkdir(exist_ok=True)
out = folder / 'draft.md'
with out.open('x') as handle:
    handle.write('\n'.join(lines))
audit = {'utc': datetime.now(timezone.utc).isoformat(), 'status': 'Draft only. Full study remains incomplete.',
         'report_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
         'sources': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
         'checks': 'All method and spectral text source hashes matched. Numeric component and eigengap values came from saved measurements.'}
(results / 'report_material/draft_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
print(out)
