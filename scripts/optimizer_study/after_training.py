"""Wait for the verified training pipeline, then run the fixed analyses."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--pipeline-pid',type=int,required=True);a=p.parse_args()
root=Path('results/optimizer_study');status=root/'after_training_status.json'
def record(stage,**extra):
    value={'stage':stage,'pipeline_pid':a.pipeline_pid,**extra}
    status.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)

try:
    record('waiting for complete main training')
    while not (root/'main_training_complete.json').exists():
        path=Path(f'/proc/{a.pipeline_pid}/cmdline')
        if not path.exists() or b'scripts/optimizer_study/pipeline.py' not in path.read_bytes():
            raise RuntimeError('Training pipeline ended before the main completion audit. Do not restart it automatically.')
        time.sleep(30)
    record('running validation scaling analysis')
    subprocess.run([sys.executable,'scripts/optimizer_study/analysis/scaling.py'],check=True)
    record('running bounded primary geometry and held-out tests')
    subprocess.run([sys.executable,'scripts/optimizer_study/measurements/queue.py'],check=True)
    record('fixed analyses complete; research report and conditional decisions remain')
except BaseException as error:
    record('stopped; inspection required',error=repr(error))
    raise
