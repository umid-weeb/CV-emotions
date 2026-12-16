"""Local four-class experiment. No held-out metric is computed."""
from pathlib import Path
import csv, json, math, os, random, shutil, subprocess
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F
from model import EmotionCNN

HERE = Path(__file__).resolve().parent
DATA = (HERE.parent / "data").resolve()
LABELS = ("Xursand", "Oddiy", "Jahldor", "Xafa")


def load():
    buckets = {k: defaultdict(list) for k in LABELS}
    visited = set()
    skipped = defaultdict(int)
    helper=HERE/"face_detector"
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    with (DATA / "Augmentation_preview/manifest.csv").open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            label, filename = row["label"], row["source_frame"]
            if label not in buckets or filename in visited:
                continue
            visited.add(filename)
            path = (DATA / filename).resolve()
            assert path.is_relative_to(DATA / label) and path.is_file(), path
            width=256
            raw=subprocess.check_output([ffmpeg,"-nostdin","-v","error","-i",str(path),
                "-vf","scale=256:-2,format=gray","-frames:v","1","-f","rawvideo","-"])
            height=len(raw)//width
            if not 32<=height<=400 or len(raw)!=width*height:
                width=160
                raw=subprocess.check_output([ffmpeg,"-nostdin","-v","error","-i",str(path),
                    "-vf","scale=160:-2,format=gray","-frames:v","1","-f","rawvideo","-"])
                height=len(raw)//width
            if not 32<=height<=400 or len(raw)!=width*height:
                skipped[label]+=1
                continue
            boxes=json.loads(subprocess.check_output([str(helper),str(width),str(height)],input=raw,timeout=4))
            if not boxes:
                skipped[label]+=1
                continue
            a=max(boxes,key=lambda b:b["w"]*b["h"]-.05*math.hypot(b["x"]+b["w"]/2-.5,b["y"]+b["h"]/2-.5))
            l=max(0,a["x"]-.12*a["w"]);t=max(0,a["y"]-.18*a["h"])
            r=min(1,a["x"]+1.12*a["w"]);b=min(1,a["y"]+1.10*a["h"])
            crop=torch.tensor(list(raw),dtype=torch.float32).reshape(1,1,height,width)
            crop=crop[:,:,round(t*height):round(b*height),round(l*width):round(r*width)]
            x=F.interpolate(crop,(32,32),mode="bilinear",align_corners=False)[0]/255
            buckets[label][row["source_id"]].append(x)
    assert all(buckets.values()),"At least one class has no verified face crops"
    counts={k:sum(map(len,v.values())) for k,v in buckets.items()}
    return buckets,counts,dict(skipped)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(23)
    rng=random.Random(23)
    buckets,counts,skipped=load()
    print(json.dumps({"face_crops":counts,"skipped":skipped}),flush=True)
    model=EmotionCNN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    loss_fn=nn.CrossEntropyLoss()
    for step in range(280):
        batch,labels=[],[]
        for label_id,k in enumerate(LABELS):
            for _ in range(4):
                source=rng.choice(tuple(buckets[k]))
                img=rng.choice(buckets[k][source])
                batch.append(img.flip((-1,)) if rng.random()<.5 else img)
                labels.append(label_id)
        x,y=torch.stack(batch),torch.tensor(labels)
        theta=torch.zeros(len(x),2,3)
        angle=(torch.rand(len(x))*2-1)*math.radians(5)
        theta[:,0,0]=theta[:,1,1]=angle.cos()
        theta[:,0,1]=-angle.sin();theta[:,1,0]=angle.sin()
        theta[:,:,2]=(torch.rand(len(x),2)*2-1)*.08
        x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),padding_mode="border",align_corners=False)
        x=(x*(.92+.16*torch.rand(len(x),1,1,1)) + .025*torch.randn_like(x)).clamp(0,1)
        optimizer.zero_grad(set_to_none=True)
        loss=loss_fn(model(x),y)
        loss.backward();optimizer.step()
        if step in (0,79,159,279):print(f"Update {step+1}: training loss {loss.item():.4f}",flush=True)
    assert math.isfinite(loss.item())
    dest=HERE/"camera_demo_facecrop.pt"
    if dest.exists():raise FileExistsError(dest)
    tmp=HERE/".camera_demo_facecrop.tmp"
    torch.save({"model":model.state_dict(),"labels":LABELS,"purpose":"unvalidated_demo",
                "source_images":sum(counts.values()),"preprocessing":"vision_face_crop_v1",
                "crop_counts":counts,"skipped":skipped},tmp)
    os.replace(tmp,dest)
    print(f"Face crop experimental checkpoint: {sum(counts.values())} images; no independent test")

if __name__=="__main__":
    main()
