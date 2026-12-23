"""Continue approved frozen checks only after the depth32 queue succeeds."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest


def process_identity(pid):
    path = Path(f'/proc/{pid}')
    try:
        stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return {'start_ticks': stat[19], 'command': (path / 'cmdline').read_bytes().replace(b'\0', b' ').decode()}
    except FileNotFoundError:
        return None


def run(script, *arguments):
    print(json.dumps({'event': 'launch_followup', 'script': script, 'arguments': arguments}), flush=True)
    subprocess.run([sys.executable, script, *arguments], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent-pid', type=int, required=True)
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    identity = process_identity(args.parent_pid)
    assert identity and 'scripts/optimizer_study/depth32/run_confirmation.py' in identity['command']
    result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'watcher_pid': os.getpid(),
              'parent_pid': args.parent_pid, 'parent_identity': identity, 'source_sha256': digest(__file__),
              'scope': 'No extra optimizer training. Run fixed added-depth analysis, numerical utility pilot, calibration, frozen selection and utility confirmation in order. Any error stops the chain.'}
    with (root / 'depth32_followup_started.json').open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    while True:
        current = process_identity(args.parent_pid)
        if current is None:
            break
        assert current['start_ticks'] == identity['start_ticks'], 'The observed PID was reused.'
        print(json.dumps({'event': 'verified_wait', 'live_parent_pid': args.parent_pid,
                          'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}), flush=True)
        time.sleep(50)
    complete = json.loads((root / 'depth32_confirmation_complete.json').read_text())
    assert complete['passed'] and complete['runs'] == 6 and complete['matched_pairs'] == 3
    run('scripts/optimizer_study/depth32/analyze.py')
    run('scripts/optimizer_study/utility/queue.py', '--phase', 'pilot')
    pilot = json.loads((root / 'utility_pilot_audit.json').read_text())
    assert pilot['passed'] and pilot['cost_projection_pass']
    run('scripts/optimizer_study/utility/freeze.py', '--phase', 'development')
    run('scripts/optimizer_study/utility/queue.py', '--phase', 'development')
    run('scripts/optimizer_study/utility/freeze.py', '--phase', 'selection')
    run('scripts/optimizer_study/utility/queue.py', '--phase', 'confirmation')
    utility = json.loads((root / 'utility_final.json').read_text())
    with (root / 'depth32_followup_complete.json').open('x') as handle:
        json.dump({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'passed_execution': True,
                   'utility_gate_pass': utility['pass'], 'next': 'Audit all results and write the full research report. A positive local gate still needs a separately frozen complete-training design.'}, handle, indent=2)
        handle.write('\n')
    print('The fixed follow-up chain ended. The research report and full requirement audit remain.', flush=True)


if __name__ == '__main__':
    main()
