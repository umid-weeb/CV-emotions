"""Local four-class experiment. No held-out metric is computed."""
from pathlib import Path
import csv, math, random, shutil, subprocess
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
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    with (DATA / "Augmentation_preview/manifest.csv").open(newline="", encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            label, filename = r["label"], r["source_frame"]
            if label not in buckets or filename in visited:
                continue
            p = (DATA / filename).resolve()
            assert p.is_relative_to(DATA / label) and p.is_file(), p
            raw = subprocess.check_output([ffmpeg,"-nostdin","-v","error","-xerror","-i",str(p),
                "-vf","scale=32:32,format=gray","-frames:v","1","-f","rawvideo","pipe:1"])
            if len(raw) != 1024:
                raise ValueError(f"Could not decode {filename}")
            buckets[label][r["source_id"]].append(torch.tensor(list(raw),dtype=torch.float32).reshape(1,32,32)/255)
            visited.add(filename)
    assert all(buckets.values())
    return buckets, len(visited)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(23)
    rng=random.Random(23)
    buckets,count=load()
    model=EmotionCNN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    loss_fn=nn.CrossEntropyLoss()
    for step in range(320):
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
        if step in (0,79,159,319):print(f"Update {step+1}: training loss {loss.item():.4f}",flush=True)
    assert math.isfinite(loss.item())
    dest=HERE/"camera_demo.pt"
    if dest.exists():raise FileExistsError(dest)
    torch.save({"model":model.state_dict(),"labels":LABELS,"purpose":"unvalidated_demo","source_images":count},dest)
    print(f"Experimental checkpoint: {count} base images/frames; no independent test")


if __name__=="__main__":
    main()
