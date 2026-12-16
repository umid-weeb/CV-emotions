"""Train CNN from random weights for 90 epochs. Validation selects the checkpoint."""
import copy,csv,hashlib,json,math,os,random,signal,statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from model_v2 import CameraCNNv2
from train_camera_facecrop import load,LABELS
from train_five import augment
from train_mix_fer1500 import evaluate,score

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
EXTERNAL=DATA/"External"
RUN=HERE/"run90"
EPOCHS=90
BATCH=64
SEED=142

def read(p):
    with p.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))

def atomic_json(path,value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    os.replace(temp,path)

def atomic_torch(path,value):
    temp=path.with_suffix(".tmp")
    torch.save(value,temp)
    os.replace(temp,path)

def image32(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert("L").resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32).copy()
    return torch.from_numpy(a)[None]/255

def capture_rows():
    result=[]
    for k in LABELS:
        for p in sorted((DATA/"Camera_captures"/k).glob("P*/manifest.json")):
            r=json.loads(p.read_text(encoding="utf-8"))
            if r.get("consent_confirmed") is not True or r.get("label")!=k:continue
            paths=[p.parent/x for x in r["frames"]]
            assert all(x.is_file() and x.parent==p.parent for x in paths)
            result.append((r["participant_code"],r["capture_id"],k,paths))
    return result

def construct():
    train=[];validation=[];test_plan=[];ids=[]
    folder=EXTERNAL/"Kaggle_FER2013_1500"
    all_rows=read(folder/"manifest.csv")
    plan={k:[] for k in LABELS}
    hashes=set()
    split_rng=random.Random(117)  # Reuse v2's validation split, before viewing final metrics.
    for r in all_rows:
        assert r["sha256"] not in hashes
        hashes.add(r["sha256"])
        k=r["label"]; p=folder/r["file"]
        if r["split"]=="test":test_plan.append(("Kaggle",r["file"],k,p))
        else:plan[k].append((p,r["sha256"]))
    for k in LABELS:
        values=plan[k];split_rng.shuffle(values)
        validation.extend(("validation",str(p.relative_to(folder)),k,image32(p)) for p,_ in values[:50])
        for p,dg in values[50:]:
            train.append((k,image32(p),1.0));ids.append(dg)
    for dirname,index in (("Kaggle_FER2013","provenance.csv"),("Kaggle_FER2013_Xafa_Jahldor_2000","manifest.csv")):
        folder=EXTERNAL/dirname
        for r in read(folder/index):
            assert r["usage"]=="train_only"
            if r["sha256"] in hashes:continue
            hashes.add(r["sha256"])
            train.append((r["label"],image32(folder/r["file"]),1.0));ids.append(r["sha256"])
    local,_,_=load()
    local_holdout=set(json.loads((HERE/"five_epoch_result.json").read_text())["test_source_ids"])
    codes={r["source_id"]:r["participant_code"].strip() for r in read(DATA/"Participant_codes.csv") if r["participant_code"].strip()}
    held_people={codes[key] for key in local_holdout if key in codes}
    local_test=[];local_train=0
    for k,groups in local.items():
        for key,tensors in groups.items():
            for i,x in enumerate(tensors):
                identity=f"{key}:{i}"
                if key in local_holdout:local_test.append(("Sinf avvalgi",identity,k,x))
                elif codes.get(key) not in held_people:
                    train.append((k,x,1.7));ids.append(identity);local_train+=1
    captures=capture_rows()
    by_person=defaultdict(set)
    for code,clip,k,paths in captures:by_person[code].add(k)
    matched=sorted(p for p,ks in by_person.items() if {"Oddiy","Xafa","Jahldor"}<=ks)
    capture_test_people=set(matched[-max(1,round(.2*len(matched))):]) if len(matched)>=3 else set()
    capture_test=[];n_capture_train=0
    for code,clip,k,paths in captures:
        for p in paths:
            if code in capture_test_people or code in held_people:
                capture_test.append(("Jonli yangi",clip+"/"+p.name,k,p))
            else:
                train.append((k,image32(p),1.4));ids.append(clip+"/"+p.name);n_capture_train+=1
    assert len(validation)==200 and len(test_plan)==300 and len(local_test)==11
    data_sig=hashlib.sha256("\n".join(ids+[row[1] for row in local_test+capture_test]).encode()).hexdigest()
    return train,validation,test_plan,local_test,capture_test,data_sig,{"external_train":len(train)-local_train-n_capture_train,
        "local_train_frames":local_train,"new_camera_train_frames":n_capture_train,
        "new_camera_test_people":len(capture_test_people),"validation":len(validation),"external_test":len(test_plan)}

def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    RUN.mkdir(exist_ok=True)
    lock=RUN/"running.pid"
    if lock.exists():
        try:os.kill(int(lock.read_text()),0)
        except (ProcessLookupError,ValueError):lock.unlink()
        else:raise RuntimeError("A training run is already active")
    with lock.open("x") as f:f.write(str(os.getpid()))
    status=RUN/"status.json"
    def interrupted(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    try:
        if (RUN/"result.json").exists():
            print("This 90-epoch run already finished.",flush=True);return
        atomic_json(status,{"state":"preparing","epoch":0,"epochs":EPOCHS,"pid":os.getpid()})
        print("Preparing the split and face crops",flush=True)
        rows,validation,test_plan,local_test,camera_test,data_sig,counts=construct()
        all_y=torch.tensor([LABELS.index(k) for k,x,w in rows])
        all_x=torch.stack([x for k,x,w in rows])
        class_counts=Counter(all_y.tolist())
        class_weight=torch.tensor([math.sqrt(len(rows)/(4*class_counts[i])) for i in range(4)])
        row_weight=torch.tensor([w for k,x,w in rows])
        ds=TensorDataset(all_x,all_y,row_weight)
        steps=math.ceil(len(ds)/BATCH)
        net=CameraCNNv2()
        opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.012)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS*steps,eta_min=.00015)
        loss_fn=nn.CrossEntropyLoss(weight=class_weight,reduction="none",label_smoothing=.05)
        start=1
        last=RUN/"last_training.pt"
        best_path=RUN/"best_model.pt"
        best_score=-1.;best_epoch=0
        history=[]
        if last.exists():
            saved=torch.load(last,map_location="cpu",weights_only=True)
            if saved["data_sig"]!=data_sig:raise RuntimeError("Dataset changed; keep the original run separate")
            net.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["scheduler"])
            start=saved["epoch"]+1;history=saved["history"];best_score=saved["best_score"];best_epoch=saved["best_epoch"]
        atomic_json(status,{"state":"training","epoch":start-1,"epochs":EPOCHS,"pid":os.getpid(),"counts":counts})
        print(json.dumps({**counts,"batch":BATCH,"steps":steps}),flush=True)
        for epoch in range(start,EPOCHS+1):
            torch.manual_seed(SEED+epoch)
            batches=DataLoader(ds,batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED+epoch))
            net.train();losses=[]
            for x,y,w in batches:
                opt.zero_grad(set_to_none=True)
                loss=(loss_fn(net(augment(x)),y)*w).sum()/w.sum()
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step();schedule.step()
                losses.append(loss.item())
            metric=score(evaluate(net,validation))
            rates={k:a/b for k,(a,b) in metric["per_class"].items()}
            macro=statistics.mean(rates.values())
            priority=.8*macro+.2*statistics.mean(rates[k] for k in ("Xafa","Jahldor"))
            event={"epoch":epoch,"train_loss":statistics.mean(losses),"validation":metric,"validation_macro_recall":macro}
            if not math.isfinite(event["train_loss"]):raise RuntimeError("Training loss is not finite")
            history.append(event)
            if priority>best_score:
                best_score=priority;best_epoch=epoch
                atomic_torch(best_path,{"architecture":"CameraCNNv2","model":copy.deepcopy(net.state_dict()),"labels":LABELS,
                    "purpose":"unvalidated_demo","training_run":"full90","preprocessing":"vision_face_crop_v1","selected_epoch":epoch})
            atomic_torch(last,{"data_sig":data_sig,"epoch":epoch,"model":net.state_dict(),"optimizer":opt.state_dict(),
                               "scheduler":schedule.state_dict(),"history":history,"best_epoch":best_epoch,"best_score":best_score})
            atomic_json(status,{"state":"training","epoch":epoch,"epochs":EPOCHS,"pid":os.getpid(),"counts":counts,
                                "best_epoch":best_epoch,"latest":event})
            print(f"Epoch {epoch:02}/{EPOCHS} | loss {event['train_loss']:.4f} | validation {metric['correct']}/200",flush=True)
        checkpoint=torch.load(best_path,map_location="cpu",weights_only=True)
        net.load_state_dict(checkpoint["model"])
        p1=evaluate(net,[(o,i,k,image32(p)) for o,i,k,p in test_plan])
        p2=evaluate(net,local_test)
        p3=evaluate(net,[(o,i,k,image32(p)) for o,i,k,p in camera_test])
        result={"epochs":EPOCHS,"best_epoch":best_epoch,"counts":counts,"history":history,"Kaggle_test":score(p1),
                "classroom_original_source_test":score(p2),"new_camera_participant_test":score(p3) if p3 else None,
                "legacy_test_not_person_independent":True}
        with (RUN/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["origin","example","expected","predicted"]);w.writerows(p1+p2+p3)
        atomic_json(RUN/"result.json",result)
        atomic_json(status,{"state":"complete","epoch":EPOCHS,"epochs":EPOCHS,"best_epoch":best_epoch,**counts})
        print(json.dumps({k:v for k,v in result.items() if k!="history"},ensure_ascii=False),flush=True)
    except KeyboardInterrupt:
        old=json.loads(status.read_text()) if status.exists() else {};old["state"]="paused";atomic_json(status,old)
        print("Paused. Open Start_Training90.command again to resume.",flush=True)
    except Exception as err:
        old=json.loads(status.read_text()) if status.exists() else {};old.update(state="failed",error=str(err));atomic_json(status,old)
        raise
    finally:
        lock.unlink(missing_ok=True)

if __name__=="__main__": main()
