"""Run the approved development search, then matched fresh training."""
import os,subprocess,sys
for script in ('develop.py','train_queue.py'):
    subprocess.run([sys.executable,'scripts/optimizer_study/'+script],check=True,env={**os.environ,'OMP_NUM_THREADS':'4'})
print('Development and matched training complete. Spectral and scaling work remains.',flush=True)
