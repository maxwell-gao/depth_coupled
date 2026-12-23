"""Add absolute held-depth errors and selected features to the draft."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

root = Path.cwd()
r = root / 'results/optimizer_study'
summary_path = r / 'summaries/spectral.json'
selection_path = r / 'spectral_selection.json'
summary = json.loads(summary_path.read_text())
selection = json.loads(selection_path.read_text())
audit = json.loads((r / 'spectral_final_audit.json').read_text())
assert audit['passed'] and summary['source_sha256'] == audit['final_score_sha256']
for target in ('natural_native', 'normalized_common'):
    for seed in (11, 22, 33):
        assert selection['h1'][f'{target}:0:{seed}']['selected'] == 'controls_scalar'
        assert selection['h1'][f'{target}:1:{seed}']['selected'] == 'controls_vector'
lines = ['### Selected features and absolute errors', '',
         'All held-seed AdamW selections used the full controls with scalar readout features.',
         'All held-seed Muon selections used the full controls with vector readout features.',
         'These choices were fixed before final scoring for both target definitions.', '',
         'The Muon gate therefore supports this combined predictor under the tested conditions.',
         'It does not show that inverse-depth statistics alone determine the update Gram.',
         'AdamW selected scalar features, but its complete gate failed.',
         'That failure does not prove that scalar features contain no useful information.', '',
         'The following values are absolute prediction errors at the excluded depth 24.',
         'They are means over the three seeds, fixed articles and direction batches.',
         'A relative improvement over controls can coexist with substantial absolute error.', '',
         '| Target | Optimizer | Step | Primary error | Rank error divided by depth | Leading share error | Leading vector error |',
         '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
for target in ('natural_native', 'normalized_common'):
    for family in ('adamw', 'muon'):
        for step in (16384, 32768):
            matches = [v for v in summary['h1'] if v['target_mode'] == target and v['family'] == family and v['step'] == step and v['depth'] == 24 and v['method'] == 'candidate']
            assert len(matches) == 1
            stat = matches[0]['statistics']
            values = [stat[k]['mean'] for k in ('primary', 'effective_rank', 'leading_share', 'leading_mode')]
            assert abs(values[0] - sum(values[1:])/3) < 1e-12
            lines.append('| ' + target + ' | ' + family + ' | ' + str(step) + ' | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |')
lines += ['', 'Leading vector error is one minus squared overlap. Zero means equal leading directions, up to sign.',
          'The gate compares the mean of three error components. It does not require each component to beat every control.',
          'Full seed ranges and all unselected methods remain in the complete tables.', '',
          '[All descriptive spectral scores](../../results/optimizer_study/tables/h1_descriptive_seed_means.csv)', '', '']
p = root / 'docs/optimizer_study/draft.md'
old = p.read_bytes()
assert '### Selected features and absolute errors' not in old.decode()
anchor = '### Measured component errors'
assert old.decode().count(anchor) == 1
text = old.decode().replace(anchor, '\n'.join(lines) + anchor)
now = datetime.now(timezone.utc)
archive = r / 'report_material/draft_versions' / now.strftime('%Y%m%dT%H%M%S')
archive.mkdir(parents=True)
(archive / 'before_absolute.md').write_bytes(old)
p.write_text(text)
record = {'utc': now.isoformat(), 'scope': 'Selected feature and absolute-error description. No new predictor or gate.',
          'old_draft_sha256': hashlib.sha256(old).hexdigest(),
          'new_draft_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
          'prior_draft': str(archive / 'before_absolute.md'),
          'source_sha256': {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in (summary_path, selection_path, Path(__file__).resolve())}}
(r / 'report_material/draft_absolute_audit.json').write_text(json.dumps(record, indent=2) + '\n')
print('Added eight absolute-error rows and all held-seed feature choices.')
