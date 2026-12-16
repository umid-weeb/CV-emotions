"""Fit a scratch CNN on FER-2013 plus local training crops, then test on both."""
import csv,json,math,random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from model import EmotionCNN
from train_camera_facecrop import load,LABELS
from train_five import augment

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
EXTERNAL=DATA/"External"/"Kaggle_FER2013_1500"

def external_rows():
    train={k:[] for k in LABELS}
    test=[]
    with (EXTERNAL/"manifest.csv").open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k=r["label"]
            p=(EXTERNAL/r["file"]).resolve()
            assert p.is_relative_to(EXTERNAL) and p.is_file()
            with Image.open(p) as im:
                img=im.convert("L").resize((32,32),Image.Resampling.BILINEAR)
                x=torch.from_numpy(np.asarray(img,dtype=np.float32).copy())[None]/255
            if r["split"]=="train":train[k].append(x)
            elif r["split"]=="test":test.append(("Kaggle",r["file"],k,x))
            else:raise ValueError(r["split"])
    assert all(len(x)==300 for x in train.values()) and len(test)==300
    return train,test

def evaluate(model, rows):
    model.eval();results=[]
    with torch.inference_mode():
        for offset in range(0,len(rows),64):
            batch=rows[offset:offset+64]
            pred=model(torch.stack([r[3] for r in batch])).argmax(1).tolist()
            for (origin,source,truth,_),choice in zip(batch,pred,strict=True):
                results.append((origin,source,truth,LABELS[choice]))
    return results

def score(rows):
    return {"correct":sum(r[2]==r[3] for r in rows),"total":len(rows),
            "per_class":{k:[sum(r[2]==r[3]==k for r in rows),sum(r[2]==k for r in rows)] for k in LABELS}}

def main():
    torch.manual_seed(47);torch.set_num_threads(3)
    rng=random.Random(47)
    external,test_ext=external_rows()
    local,counts,skipped=load()
    earlier=json.loads((HERE/"five_epoch_result.json").read_text())
    test_ids=set(earlier["test_source_ids"])
    local_train={k:{i:xs for i,xs in groups.items() if i not in test_ids} for k,groups in local.items()}
    local_test=[("Sinf",f"{i}:{j}",k,x) for k,g in local.items() for i,xs in g.items() if i in test_ids for j,x in enumerate(xs)]
    assert len(local_test)==11 and all(local_train.values())
    assert all(test_ids.isdisjoint(g) for g in local_train.values())
    model=EmotionCNN()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005)
    loss_fn=nn.CrossEntropyLoss()
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=250,eta_min=.0007)
    history=[]
    for epoch in range(1,6):
        model.train();losses=[]
        for group in external.values():rng.shuffle(group)
        for offset in range(0,300,6):
            examples=[];y=[]
            for i,k in enumerate(LABELS):
                examples+=external[k][offset:offset+6]
                for _ in range(2):
                    key=rng.choice(tuple(local_train[k]));examples.append(rng.choice(local_train[k][key]))
                y += [i]*8
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(augment(torch.stack(examples))),torch.tensor(y))
            loss.backward();optimizer.step();scheduler.step()
            losses.append(loss.item())
        history.append(sum(losses)/len(losses))
        print(f"Epoch {epoch}/5: train loss {history[-1]:.4f}",flush=True)
    assert math.isfinite(history[-1])
    mixed=test_ext+local_test;rng.shuffle(mixed)
    res=evaluate(model,mixed)
    stats={origin:score([r for r in res if r[0]==origin]) for origin in ("Kaggle","Sinf")}
    stats["Aralash"]=score(res)
    ext_old=EmotionCNN()
    old=torch.load(HERE/"camera_demo.pt",map_location="cpu",weights_only=True)
    assert tuple(old["labels"])==LABELS
    ext_old.load_state_dict(old["model"])
    stats["old_camera_Kaggle_only"]=score(evaluate(ext_old,test_ext))
    report={"epochs":5,"batch_size":32,"external_train":1200,"external_test":300,
            "classroom_test_sources":len(test_ids),"classroom_test_already_used_in_previous_comparison":True,
            "independent_people_test":False,"train_loss":history,"results":stats}
    path=HERE/"mixed_fer1500_result.json"
    weights=HERE/"camera_fer1500_candidate.pt"
    predictions=HERE/"mixed_fer1500_predictions.csv"
    assert not any(x.exists() for x in (path,weights,predictions))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with predictions.open("w",newline="",encoding="utf-8") as out:
        w=csv.writer(out);w.writerow(["test_origin","source","expected","predicted"]);w.writerows(res)
    torch.save({"model":model.state_dict(),"labels":LABELS,"purpose":"unvalidated_demo",
                "preprocessing":"vision_face_crop_v1","note":"5 epochs, classroom plus sourced FER-2013"},weights)
    print(json.dumps(report,ensure_ascii=False))

if __name__=="__main__":main()
