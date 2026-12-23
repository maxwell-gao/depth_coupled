"""Check each completed job archive against its saved source hashes."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    root = Path('results/optimizer_study')
    ledger_raw = (root / 'gpu_ledger.jsonl').read_bytes()
    ledger_raw = ledger_raw[:ledger_raw.rfind(b'\n') + 1]
    records = [json.loads(line) for line in ledger_raw.splitlines()]
    starts, ends = {}, {}
    for row in records:
        name = row['name']
        if row['event'] == 'start':
            assert name not in starts
            starts[name] = row
        else:
            assert row['event'] == 'end' and name in starts and name not in ends
            ends[name] = row
    jobs = []
    for name, ended in sorted(ends.items()):
        folder = root / name
        manifest_path = folder / 'manifest.json'
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        assert manifest['name'] == name and manifest['stage'] == ended['stage']
        assert json.loads((folder / 'exit.json').read_text()) == ended
        assert manifest['command'] and manifest['gpus'] > 0
        assert manifest['packages'] and manifest['hardware']
        archive_path = folder / 'source.zip'
        with zipfile.ZipFile(archive_path) as archive:
            assert archive.testzip() is None
            names = archive.namelist()
            assert len(names) == len(set(names))
            expected = manifest['source_sha256']
            assert expected
            for path, digest in expected.items():
                assert path in names, (name, path)
                assert sha(archive.read(path)) == digest, (name, path)
        jobs.append({'name': name, 'stage': ended['stage'], 'returncode': ended['returncode'],
                     'timeout': ended['timeout'], 'command': manifest['command'],
                     'manifest_sha256': sha(raw), 'archive_sha256': sha(archive_path.read_bytes()),
                     'verified_source_entries': len(expected),
                     'archive_entries': len(names), 'packages_recorded': True, 'hardware_recorded': True})
    now = datetime.now(timezone.utc)
    output = root / 'reproduction_audits' / now.strftime('%Y%m%dT%H%M%S')
    output.mkdir(parents=True)
    (output / 'ledger.jsonl').write_bytes(ledger_raw)
    result = {'utc': now.isoformat(), 'passed': True, 'ledger_snapshot_sha256': sha(ledger_raw),
              'completed_jobs': len(jobs), 'jobs': jobs,
              'pending_job_names': sorted(set(starts) - set(ends)),
              'script_sha256': sha(Path(__file__).read_bytes()),
              'scope': 'Every completed job in this ledger snapshot has a readable source archive. All manifest source entries match archived bytes. Commands, package lists and hardware records exist. Exit records match the ledger. This check does not replay training, audit every checkpoint, or prove final study completion.'}
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'path': str(output), 'completed_jobs': len(jobs),
                      'verified_source_entries': sum(v['verified_source_entries'] for v in jobs),
                      'pending_jobs': result['pending_job_names']}))


if __name__ == '__main__':
    main()
