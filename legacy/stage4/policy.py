"""Fit a gain predictor and a failure-risk comparator on old images only."""
import argparse
import json
import math
import numpy as np
from task import iou,relation
from stage4.core import OUT, SEEDS, SIDE, joined, size, window

WEIGHT=.75
RIDGE=.25
FRACTION=.40
MODEL=OUT/"policy.json"


def load():
    return json.loads(MODEL.read_text())


def short(row):
    w,h=row["width"],row["height"]
    return min(min(size(row[key],w,h)) for key in ("pred_a","pred_b"))


def features(row):
    a,b=row["pred_a"],row["pred_b"]
    w,h=row["width"],row["height"]
    role,(l,t,r,d)=window(a,b,w,h)
    x,y=(a,b) if role=="a" else (b,a)
    u,v=size(x,w,h)
    p,q=size(y,w,h)
    gap=abs(sum(x[::2])-sum(y[::2]))/2 if x and y else 0
    edge=min(x[0],x[1],1000-x[2],1000-x[3]) if x else 0
    return dict(short=math.log1p(min(u,v)),other_short=math.log1p(min(p,q)),
                shape=abs(math.log((1+u)/(1+v))),
                enlargement=math.log(SIDE/math.sqrt((r-l)*(d-t))),
                edge=math.log1p(edge),overlap=iou(x,y),gap=math.log1p(gap),
                conflict=float(row["answer"]!=relation(a,b)))


def fit(data,target):
    x=np.array([list(features(r).values()) for r in data])
    y=np.array([target(r) for r in data])
    mean,sd=x.mean(0),x.std(0)
    sd[sd<1e-10]=1
    z=(x-mean)/sd
    beta=np.linalg.solve(np.einsum("ij,ik->jk",z,z)+len(y)*RIDGE*np.eye(z.shape[1]), np.einsum("ij,i->j",z,y-y.mean()))
    return dict(names=list(features(data[0])),mean=mean.tolist(),scale=sd.tolist(),
                intercept=float(y.mean()),beta=beta.tolist())


def estimate(row,model):
    f=features(row)
    return model["intercept"]+sum((f[k]-m)/s*b for k,m,s,b in zip(
        model["names"],model["mean"],model["scale"],model["beta"],strict=True))


def choose(row,policy):
    value=estimate(row,policy["gain"])
    return short(row)<=policy["gate_px"],value


def summaries(rows):
    diff=np.asarray([r["after"]-r["before"] for r in rows])
    return dict(n=len(rows),success=sum(r["before"] for r in rows),rescued=int((diff==1).sum()),
                spoiled=int((diff==-1).sum()),net=int(diff.sum()))


def develop():
    train=[r for sp in ("fit","hold") for seed in SEEDS for r in joined(sp,seed,WEIGHT)]
    dev=[r for seed in SEEDS for r in joined("dev",seed,WEIGHT)]
    assert len({r["id"] for r in train+dev})==792 and len(train)==2144 and len(dev)==1024
    gain=fit(train,lambda r:r["after"]-r["before"])
    risk=fit(train,lambda r:1-r["before"])
    thresh=float(np.quantile([estimate(r,gain) for r in dev],1-FRACTION))
    model=dict(gate_px=float(np.quantile([short(r) for r in dev],FRACTION)),weight=WEIGHT,ridge=RIDGE,target_fraction=FRACTION,gain=gain,risk=risk,threshold=thresh)
    scores=dict(train=summaries(train),dev=summaries(dev))
    scores['fusion']={str(w):summaries([r for seed in SEEDS for r in joined("dev",seed,w)]) for w in (1,.75,.50,.25)}
    chosen=[r for r in dev if estimate(r,gain)>=thresh]
    scores["dev_gain"]=summaries(chosen)
    scores["dev_risk"]=summaries(sorted(dev,key=lambda r:-estimate(r,risk))[:len(chosen)])
    scores["dev_short"]=summaries([r for r in dev if choose(r,model)[0]])
    scores["dev_grid"]={str(f):summaries(sorted(dev,key=lambda r:-estimate(r,gain))[:round(f*len(dev))]) for f in (.2,.3,.4,.5,.6,.8)}
    return model,scores


def close(x,y):
    if isinstance(x,dict): return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,list): return len(x)==len(y) and all(close(v,w) for v,w in zip(x,y))
    if isinstance(x,float): return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10)
    return x==y


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    model,scores=develop()
    for data,path in ((model,MODEL),(scores,OUT/"development.json")):
        if args.check: assert close(data,json.loads(path.read_text())),path
        else:
            with path.open("x") as f: json.dump(data,f,indent=2); f.write("\n")
    print(scores)

if __name__=="__main__": main()
