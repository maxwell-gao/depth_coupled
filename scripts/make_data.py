"""Create synthetic data for smoke tests only."""
import argparse
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--tokens',type=int,default=1500000)
p.add_argument('--vocab',type=int,default=1024)
p.add_argument('--seed',type=int,default=0)
a=p.parse_args()
rng=np.random.default_rng(a.seed)
# A simple periodic pattern gives the model a solvable test signal.
base=rng.integers(0,a.vocab,size=4096,dtype=np.uint32)
arr=np.resize(base,a.tokens)
arr.tofile(a.out)
print('Created synthetic tokens. Do not use them for scientific claims.')
