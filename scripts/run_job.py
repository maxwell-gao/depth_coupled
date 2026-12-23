"""Run a bounded GPU job and keep an append-only time record."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import zipfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--gpus', type=int, required=True, choices=range(1, 5))
    p.add_argument('--seconds', type=int, required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command or a.seconds <= 0:
        p.error('A command and positive time limit are required.')
    root = Path('results')
    root.mkdir(exist_ok=True)
    with open(root / 'budget.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = root / 'gpu_ledger.jsonl'
        records = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
        # Charge the full reservation if a previous supervisor has no end record.
        ended = {r['name'] for r in records if r['event'] == 'end'}
        used = sum(r['gpu_hours'] for r in records if r['event'] == 'end')
        used += sum(r['reserved_gpu_hours'] for r in records if r['event'] == 'start' and r['name'] not in ended)
        reserve = (a.seconds + 10) * a.gpus / 3600
        if used + reserve > 200:
            raise RuntimeError('The GPU time limit would be exceeded.')
        run = root / a.name
        run.mkdir()  # Never overwrite a run.
        environment = os.environ.copy()
        visible = environment.get('CUDA_VISIBLE_DEVICES', '0,1,2,3').split(',')
        if len(visible) < a.gpus:
            raise RuntimeError('Too few visible GPUs for this reservation.')
        environment['CUDA_VISIBLE_DEVICES'] = ','.join(visible[:a.gpus])
        hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                  for folder in ['src', 'scripts', 'configs', 'docs']
                  for f in Path(folder).rglob('*') if f.is_file() and '__pycache__' not in str(f)}
        with zipfile.ZipFile(run/'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path, digest in hashes.items():
                content = Path(path).read_bytes()
                if hashlib.sha256(content).hexdigest() != digest:
                    raise RuntimeError('Source changed during the run snapshot.')
                archive.writestr(path, content)
        manifest = dict(name=a.name, command=command, gpus=a.gpus, limit_seconds=a.seconds,
                        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), source_sha256=hashes,
                        hardware=subprocess.check_output(['nvidia-smi', '-L'], text=True),
                        cuda_visible_devices=environment['CUDA_VISIBLE_DEVICES'],
                        packages=subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True))
        (run / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        with open(ledger, 'a', buffering=1) as log, open(run / 'console.log', 'w') as output:
            log.write(json.dumps(dict(event='start', name=a.name, reserved_gpu_hours=reserve)) + '\n')
            start = time.monotonic()
            telemetry = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw',
                                          '--format=csv', '--loop=5', '--filename='+str(run/'gpu_telemetry.csv')],
                                         stdout=subprocess.DEVNULL, stderr=output)
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True, env=environment)
            (run / 'pid').write_text(str(process.pid))
            timeout = False
            try:
                code = process.wait(timeout=a.seconds)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                timeout = isinstance(error, subprocess.TimeoutExpired)
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 124 if timeout else 130
            finally:
                telemetry.terminate()
                telemetry.wait(timeout=10)
            elapsed = time.monotonic() - start
            result = dict(event='end', name=a.name, returncode=code, timeout=timeout,
                          elapsed_seconds=elapsed, gpu_hours=elapsed*a.gpus/3600)
            log.write(json.dumps(result) + '\n')
            (run / 'exit.json').write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
            raise SystemExit(code)


if __name__ == '__main__':
    main()
