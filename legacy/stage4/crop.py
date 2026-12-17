"""Decode a single target in a magnified crop for any saved prediction."""
import argparse
import json
import time
import torch
from PIL import Image
from vlm import DEFAULT_MODEL, setup, read_image, tokens
from task import load_jsonl
from stage4.core import OUT, SEEDS, SPLITS, SIDE, EXTRA, window, original, pictures


def crop_inputs(proc,rows,images):
    prompts,photos,info=[],[],[]
    for row,im in zip(rows,images,strict=True):
        w,h=im.size
        assert (w,h)==(row["width"],row["height"])
        role,crop=window(row["pred_a"],row["pred_b"],w,h)
        question = (f"Locate the {row[role]} in this image. Return only its bounding box "
                    "as [x1, y1, x2, y2] using integer coordinates normalized to 0-1000.")
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":question}]}]
        prompts.append(proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)+"[")
        photos.append(im.crop(crop).resize((SIDE,SIDE),Image.Resampling.BICUBIC))
        info.append(dict(id=row["id"],flip=row["flip"],role=role,crop=crop))
    return proc(text=prompts,images=photos,padding=True,return_tensors="pt").to("cuda"),info


@torch.inference_mode()
def refine(model,proc,rows,images):
    batch,info=crop_inputs(proc,rows,images)
    sizes=tokens(batch)
    assert set(sizes)=={EXTRA}
    out=model.generate(**batch,do_sample=False,temperature=None,top_p=None,top_k=None,
        max_new_tokens=23,pad_token_id=proc.tokenizer.pad_token_id,use_cache=True)
    ans=out[:,batch["input_ids"].shape[1]:]
    texts=proc.batch_decode(ans,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return [dict(r,local_raw="["+s,tokens=t) for r,s,t in zip(info,texts,sizes,strict=True)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("seed",type=int,choices=SEEDS)
    ap.add_argument("splits",nargs="+",choices=SPLITS)
    args=ap.parse_args()
    model,proc=setup(DEFAULT_MODEL,384,f"stage2/runs/w1-s{args.seed}/adapter")
    for split in args.splits:
        path=OUT/f"crop-{split}-s{args.seed}.jsonl"
        data=load_jsonl(original(split,args.seed))
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with path.open("x") as f:
            for i in range(0,len(data),32):
                chunk=data[i:i+32]
                result=refine(model,proc,chunk,[read_image(r,pictures(split)) for r in chunk])
                for rec in result: f.write(json.dumps(rec)+"\n")
                f.flush()
                print(split,i,len(data),result[0])
        stats=dict(seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,rows=len(data))
        path.with_suffix(".stats.json").write_text(json.dumps(stats,indent=2)+"\n")
        print(split,stats)

if __name__=="__main__": main()
