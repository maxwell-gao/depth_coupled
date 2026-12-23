"""Convert newline-delimited text to token IDs with an installed tokenizer."""
import argparse
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--text',required=True)
p.add_argument('--out',required=True)
p.add_argument('--tokenizer',default='gpt2')
a=p.parse_args()
from transformers import AutoTokenizer
enc=AutoTokenizer.from_pretrained(a.tokenizer)
ids=[]
with open(a.text,encoding='utf-8') as f:
    for line in f:
        if line.strip(): ids.extend(enc.encode(line,add_special_tokens=False))
np.asarray(ids,dtype=np.uint32).tofile(a.out)
print(len(ids),'tokens; vocab',len(enc))
