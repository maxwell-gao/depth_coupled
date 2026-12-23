"""Save result text from the completed spectral gates."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/optimizer_study'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    summary_path = OUT / 'summaries/spectral.json'
    audit_path = OUT / 'spectral_final_audit.json'
    summary = json.loads(summary_path.read_text())
    audit = json.loads(audit_path.read_text())
    assert audit['passed']
    assert summary['source_sha256'] == audit['final_score_sha256']
    gates = summary['gates']
    details = {}
    for target, gate in gates['h1'].items():
        comparisons = gate['comparisons']
        failures = {k: v for k, v in comparisons.items() if v['lower'] <= 0}
        weakest = min(comparisons, key=lambda k: comparisons[k]['lower'])
        assert gate['pass'] == audit['h1_gate_pass'][target]
        assert gate['pass'] == (len(failures) == 0)
        details[target] = {
            'pass': gate['pass'],
            'comparison_count': len(comparisons),
            'failed_comparisons': failures,
            'smallest_lower_bound_comparison': weakest,
            'smallest_lower_bound_result': comparisons[weakest],
        }
    paragraphs = [
        'The primary H1 gate passed for Muon and failed for AdamW.',
        'The separate normalized common-metric gate gave the same pass and fail pattern.',
        'The secondary result does not replace the failed primary AdamW gate.',
        'AdamW failed two primary comparisons against the sharpness control at step 32768.',
        'These comparisons used all depths together and depth 24 alone.',
        'Their mean improvements were positive, but their lower paired bounds were below zero.',
        'Thus, the failure does not show that all prediction information was absent.',
        'Muon passed every declared comparison at both final checkpoints and both depth scopes.',
        'The result applies to the fixed predictor selection procedure and the tested model family.',
        'It does not show that scalar NLL statistics are sufficient.',
        'The predictive H2 gate also passed.',
        'Model identity, direction identity and their interaction can supply predictive information under the fixed comparison.',
        'This result does not assign a causal share to each effect.',
        'Matrix distances are not fractions of explained variance.',
        'Only three independent training seeds were tested.',
        'Repeated windows and matrix entries are not independent samples.',
        'The bootstrap preserves seed and article groups, but cannot remove the small number of seeds.',
        'The measured matrices describe chosen update directions and the output Fisher metric.',
        'They are not full Jacobian spectra.',
        'The results do not establish a change in the computational role of depth.',
        'The earlier negative AdamW study and its failed mechanism tests remain separate evidence.',
        'The present Muon result does not explain the earlier transfer failure.',
        'A positive spectral gate permits the frozen independent local utility test.',
        'It does not establish improved loss per unit of total compute.',
        'Depth-32 confirmation, local utility results and the final resource audit remain pending.',
    ]
    assert all(len(s.split()) <= 25 for s in paragraphs)
    result = {
        'utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Completed spectral results only. This text creates no new test or gate.',
        'paragraphs': paragraphs,
        'h1_details': details,
        'h2_gate': gates['h2'],
        'source_sha256': {
            str(p.relative_to(ROOT)): sha(p)
            for p in (summary_path, audit_path, Path(__file__).resolve())
        },
        'incomplete': ['Depth-32 confirmation', 'Local utility', 'Final cost audit', 'Complete research report'],
    }
    path = OUT / 'report_material/spectral_results.json'
    assert not path.exists(), 'Preserve the earlier result file.'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'saved': str(path), 'h1_comparisons': sum(v['comparison_count'] for v in details.values()), 'failures': sum(len(v['failed_comparisons']) for v in details.values()), 'sentence_length_check': True}))


if __name__ == '__main__':
    main()
