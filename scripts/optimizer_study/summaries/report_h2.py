"""Add the checked H2 numbers to the research draft."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

root = Path.cwd()
r = root / 'results/optimizer_study'
p = root / 'docs/optimizer_study/draft.md'
old = p.read_bytes()
summary_path = r / 'summaries/spectral.json'
summary = json.loads(summary_path.read_text())
selection_path = r / 'spectral_selection.json'
selection = json.loads(selection_path.read_text())
audit = json.loads((r / 'spectral_final_audit.json').read_text())
assert audit['passed'] and audit['h2_gate_pass']
assert summary['source_sha256'] == audit['final_score_sha256']
assert set(selection['h2']) == {'11', '22', '33'}
assert all(v['selected'] == 'full' for v in selection['h2'].values())
heading = '## Measured model and direction comparisons'
assert heading not in old.decode()
lines = [heading, '',
         'All three held-seed selections chose the full identity model before final scoring.',
         'This model includes trained-model identity, direction-source identity and their interaction.',
         'The final gate compares this selection with the predictor that omits both identities.', '',
         '| Step | Depth scope | Mean primary error improvement | Lower paired 95 percent bound | Upper paired 95 percent bound |',
         '| ---: | --- | ---: | ---: | ---: |']
for key, values in summary['gates']['h2']['comparisons'].items():
    step, depth = key.split(':')
    scope = 'All three depths' if depth == 'None' else depth
    lines.append(f"| {step} | {scope} | {values['mean_improvement']:.9f} | {values['lower']:.9f} | {values['upper']:.9f} |")
lines += ['', 'The gate passed at both final checkpoints and both depth scopes.',
          'It does not separately confirm that the full model beats each single-identity model.',
          'The following means retain those alternatives without adding a new significance test.', '',
          '| Step at depth 24 | Base | Model identity | Direction identity | Full identity |',
          '| ---: | ---: | ---: | ---: | ---: |']
for step in (16384, 32768):
    values = []
    for method in ('base', 'model', 'direction', 'full'):
        matches = [v for v in summary['h2'] if v['depth'] == 24 and v['step'] == step and v['method'] == method]
        assert len(matches) == 1
        values.append(matches[0]['statistics']['primary']['mean'])
    lines.append('| ' + str(step) + ' | ' + ' | '.join(f'{v:.9f}' for v in values) + ' |')
lines += ['', '### Measured factorial matrix differences', '',
          'The four cells cross two destination models with two native direction sources.',
          'The comparisons use equal group norms, a common output Fisher metric and trace-normalized block Grams.',
          'A transplanted direction remains a controlled diagnostic. It is not the native update of the destination model.', '',
          'Each distance divides the Frobenius norm of a contrast by the mean Frobenius norm of the four cell matrices.',
          'The interaction contrast is G11 - G10 - G01 + G00.', '',
          '| Contrast at depth 24 | Step 16384 | Step 32768 |',
          '| --- | ---: | ---: |']
for effect in ('model_at_adamw_direction', 'model_at_muon_direction', 'direction_at_adamw_model', 'direction_at_muon_model', 'interaction'):
    values = []
    for step in (16384, 32768):
        matches = [v for v in summary['factorial'] if v['depth'] == 24 and v['step'] == step and v['effect'] == effect]
        assert len(matches) == 1
        values.append(matches[0]['statistics']['relative_frobenius']['mean'])
    lines.append('| ' + effect.replace('_', ' ') + ' | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |')
lines += ['', 'These distances describe local matrix differences. They are not additive causal shares or fractions of explained variance.',
          'INFERRED: Model and direction identities retain predictive information after the fixed depth and progress controls.',
          'The measured interaction does not establish a change in the computational role of depth.', '',
          '[Complete H2 comparison table](../../results/optimizer_study/tables/h2_gate_comparisons.csv)', '',
          '[Complete factorial table](../../results/optimizer_study/tables/factorial_descriptive_seed_means.csv)', '', '']
anchor = '## Reference definitions and limits'
text = old.decode()
assert text.count(anchor) == 1
text = text.replace(anchor, '\n'.join(lines) + anchor)
now = datetime.now(timezone.utc)
archive = r / 'report_material/draft_versions' / now.strftime('%Y%m%dT%H%M%S')
archive.mkdir(parents=True)
(archive / 'before_h2.md').write_bytes(old)
p.write_text(text)
record = {'utc': now.isoformat(), 'scope': 'H2 text and numeric tables only. No change to gates or measurements.',
          'old_draft_sha256': hashlib.sha256(old).hexdigest(), 'new_draft_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
          'source_sha256': {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in (summary_path, selection_path, Path(__file__).resolve())},
          'prior_draft': str((archive / 'before_h2.md').relative_to(root))}
(r / 'report_material/draft_h2_audit.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({'saved': str(p), 'gate_rows': 4, 'identity_rows': 2, 'factorial_rows': 5}))
