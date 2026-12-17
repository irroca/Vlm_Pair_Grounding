"""A higher-resolution one-pass control, with the unchanged question and adapter."""
import argparse
import json
import time
import torch
from vlm import DEFAULT_MODEL, setup, inputs, generate, tokens
from task import view, score, load_jsonl
from stage4.core import ROOT,OUT,SEEDS,pictures


def resolution(proc,high):
    lo,hi=(416,640) if high else (64,384)
    proc.image_processor.size=dict(shortest_edge=lo*1024,longest_edge=hi*1024)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("seed",type=int,choices=SEEDS)
    ap.add_argument("split",choices=("test","confirm"))
    args=ap.parse_args()
    model,proc=setup(DEFAULT_MODEL,384,f"stage2/runs/w1-s{args.seed}/adapter")
    resolution(proc,True)
    rows=[view(r,f) for r in load_jsonl(ROOT/"data"/(args.split+".jsonl")) for f in (False,True)]
    path=OUT/f"high-{args.split}-s{args.seed}.jsonl"
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with path.open("x") as file:
        for i in range(0,len(rows),16):
            chunk=rows[i:i+16]
            batch=inputs(proc,chunk,"grounded",pictures(args.split))
            texts,_=generate(model,proc,batch,"grounded")
            for r,raw,t in zip(chunk,texts,tokens(batch),strict=True):
                rec=score(r,"grounded",raw)
                rec.update(budget=640,min_budget=416,visual_tokens=t)
                file.write(json.dumps(rec)+"\n")
            file.flush()
            print(args.split,i,len(rows))
    stats=dict(seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,rows=len(rows))
    path.with_suffix(".stats.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats)

if __name__=="__main__": main()
