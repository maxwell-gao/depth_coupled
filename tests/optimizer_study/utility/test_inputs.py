"""Reject other-phase manifests before opening any measurements."""
import json

import pytest

from depthresearch.optimizer_study.utility.inputs import load_cases


def test_other_phase_is_rejected_before_measurement_read(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([{'phase': 'confirmation', 'path': '/does/not/exist'}]))
    with pytest.raises(ValueError, match='another utility phase'):
        load_cases(manifest, 'development')
