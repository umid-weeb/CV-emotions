"""Five epochs, one untouched group split, no pretrained weights."""
import csv, itertools, json, math, os, random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model import EmotionCNN
from train_camera_facecrop import load, LABELS

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
SEED=47
EPOCHS=5
BATCH=8


def augment(x):
    n=len(x)
    theta=torch.zeros(n,2,3)
    angle=(torch.rand(n)*2-1)*math.radians(5)
    theta[:,0,0]=theta[:,1,1]=angle.cos()
    theta[:,0,1]=-angle.sin();theta[:,1,0]=angle.sin()
    theta[:,:,2]=(torch.rand(n,2)*2-1)*.07
    x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),padding_mode="border",align_corners=False)
    x=torch.where((torch.rand(n,1,1,1)<.5),x.flip((-1,)),x)
    return (x*(.94+.12*torch.rand(n,1,1,1))+.016*torch.randn_like(x)).clamp(0,1)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    buckets,crop_counts,skipped=load()
    with (DATA/"Participant_codes.csv").open(newline="",encoding="utf8") as f:
        people={r["source_id"]:r["participant_code"].strip() for r in csv.DictReader(f)
                if r["participant_code"].strip() and r["participant_code"].strip().upper()!="UNKNOWN"}
    rows=[(f"person:{people[source]}" if source in people else f"source:{source}",source,i,x)
          for i,label in enumerate(LABELS) for source,values in buckets[label].items() for x in values]
    groups=sorted({g for g,_,_,_ in rows})
    n_test=max(1,round(.20*len(groups)))
    coverage={g:Counter(i for gp,_,i,_ in rows if gp==g) for g in groups}
    target=Counter(i for _,_,i,_ in rows)
    rng=random.Random(SEED)
    best=None
    # Choose by label counts alone, before creating or training the CNN.
    selections={tuple(sorted(rng.sample(groups,n_test))) for _ in range(6000)}
    for choice in sorted(selections):
        test_counts=sum((coverage[g] for g in choice),Counter())
        if any(test_counts[i]==0 or test_counts[i]==target[i] for i in range(4)):continue
        objective=(abs(sum(test_counts.values())-len(rows)*.2),
                   sum(abs(test_counts[i]/target[i]-.2) for i in range(4)))
        if best is None or objective<best[0]:best=(objective,choice)
    if best is None:raise RuntimeError("No 80/20 split covers all four labels on both sides")
    test_set=set(best[1])
    train=[r for r in rows if r[0] not in test_set]
    test=[r for r in rows if r[0] in test_set]
    assert {r[0] for r in train}.isdisjoint(r[0] for r in test)
    assert {r[1] for r in train}.isdisjoint(r[1] for r in test)
    counts=Counter(r[2] for r in train)
    per_source=Counter((r[2],r[1]) for r in train)
    n_sources=Counter()
    for label_id,_ in per_source:n_sources[label_id]+=1
    weights=[len(train)/(4*n_sources[r[2]]*per_source[r[2],r[1]]) for r in train]
    loader=DataLoader(TensorDataset(torch.stack([r[3] for r in train]),
                     torch.tensor([r[2] for r in train]),torch.tensor(weights)),
                     batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    model=EmotionCNN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.004)
    history=[]
    for epoch in range(1,EPOCHS+1):
        model.train();total=0.
        for x,y,w in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=(F.cross_entropy(model(augment(x)),y,reduction="none")*w).sum()/w.sum()
            loss.backward();optimizer.step()
            total+=loss.item()*len(y)
        loss_epoch=total/len(train)
        history.append(loss_epoch)
        print(f"Epoch {epoch}/{EPOCHS}: train loss {loss_epoch:.4f}",flush=True)
    model.eval()
    matrix=[[0]*4 for _ in LABELS]
    with torch.inference_mode():
        yhat=model(torch.stack([r[3] for r in test])).argmax(1).tolist()
    for row,pred in zip(test,yhat):matrix[row[2]][pred]+=1
    correct=sum(matrix[i][i] for i in range(4))
    report={
        "epochs":EPOCHS,"batch_size":BATCH,"train_loss":history,
        "train_groups":len(groups)-len(test_set),"test_groups":len(test_set),
        "group_kind":"person where supplied, otherwise original source",
        "known_person_codes":len(set(people.values())),
        "independent_people_test":all(r[1] in people for r in rows),
        "train_frames":len(train),"test_frames":len(test),"test_correct":correct,
        "test_frame_accuracy":correct/len(test),"labels":list(LABELS),
        "per_class_correct_and_total":{label:[matrix[i][i],sum(matrix[i])] for i,label in enumerate(LABELS)},
        "confusion_true_rows":matrix,"extra_kaggle_images":0,"skipped_face_crops":skipped,
        "test_source_ids":sorted({r[1] for r in test}),
    }
    out=HERE/"five_epoch_result.json"
    weights_path=HERE/"camera_five_epoch.pt"
    assert not out.exists() and not weights_path.exists()
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    torch.save({"model":model.state_dict(),"labels":LABELS,"purpose":"unvalidated_demo",
                "preprocessing":"vision_face_crop_v1","note":"5 epochs; source-level test, not independent people"},weights_path)
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
