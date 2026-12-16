"""Fine-tune our own CNN v2, with additional Xafa/Jahldor training data."""
import copy,csv,json,math,random,statistics
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn

from model_v2 import CameraCNNv2
from train_camera_facecrop import load,LABELS
from train_five import augment
from train_mix_fer1500 import external_rows,evaluate,score

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
FOLDER=DATA/"External"/"Kaggle_FER2013_Xafa_Jahldor_2000"
RARE=("Jahldor","Xafa")


def calc(model, rows):
    s=score(evaluate(model,rows))
    return s,statistics.mean(a/b for a,b in s["per_class"].values() if b)


def main():
    torch.manual_seed(193);torch.set_num_threads(4)
    rng=random.Random(193)
    split_rng=random.Random(117)  # Same validation rows as v2.
    ext,ext_test=external_rows()
    validation=[]
    for k,values in ext.items():
        split_rng.shuffle(values)
        validation.extend(("FER_validation",f"{k}:{i}",k,x) for i,x in enumerate(values[:50]))
        ext[k]=values[50:]
    counts={k:0 for k in RARE}
    with (FOLDER/"manifest.csv").open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k=row["label"]
            assert k in RARE and row["usage"]=="train_only"
            with Image.open(FOLDER/row["file"]) as im:
                x=torch.from_numpy(np.asarray(im.convert("L").resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32).copy())[None]/255
            ext[k].append(x);counts[k]+=1
    assert counts=={k:1000 for k in RARE}
    local,_,_=load()
    holdout=set(json.loads((HERE/"five_epoch_result.json").read_text())["test_source_ids"])
    local_train={k:{i:xs for i,xs in g.items() if i not in holdout} for k,g in local.items()}
    local_test=[("Sinf",f"{i}:{n}",k,x) for k,g in local.items() for i,xs in g.items() if i in holdout for n,x in enumerate(xs)]
    assert len(local_test)==11 and all(local_train.values())
    assert all(holdout.isdisjoint(g) for g in local_train.values())
    cp=torch.load(HERE/"camera_v2_trained.pt",map_location="cpu",weights_only=True)
    assert cp["architecture"]=="CameraCNNv2" and tuple(cp["labels"])==LABELS
    model=CameraCNNv2();model.load_state_dict(cp["model"])
    baseline_val,_=calc(model,validation)
    opt=torch.optim.AdamW(model.parameters(),lr=.00085,weight_decay=.009)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=625,eta_min=.00024)
    loss_fn=nn.CrossEntropyLoss(label_smoothing=.04)
    epochs=[]; best=None;best_score=float("-inf");best_epoch=0
    for epoch in range(1,6):
        for x in ext.values():rng.shuffle(x)
        model.train();losses=[]
        for step in range(125):
            imgs=[]; ids=[]
            for i,k in enumerate(LABELS):
                seq=ext[k]; imgs.extend(seq[(step*10+j)%len(seq)] for j in range(10))
                pool=local_train[k]
                imgs.append(rng.choice(pool[rng.choice(tuple(pool))]))
                ids += [i]*11
            x=augment(torch.stack(imgs));y=torch.tensor(ids)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y);loss.backward();opt.step();schedule.step()
            losses.append(loss.item())
        v,macro=calc(model,validation)
        rare=statistics.mean(v["per_class"][k][0]/v["per_class"][k][1] for k in RARE)
        objective=.68*macro+.32*rare
        epochs.append({"epoch":epoch,"train_loss":statistics.mean(losses),"validation":v,"score":objective})
        print(f"Epoch {epoch}/5: loss={epochs[-1]['train_loss']:.4f}, validation={v['correct']}/{v['total']}, Jahldor={v['per_class']['Jahldor']}, Xafa={v['per_class']['Xafa']}",flush=True)
        if objective>best_score:
            best_score=objective;best=copy.deepcopy(model.state_dict());best_epoch=epoch
    assert best is not None and math.isfinite(epochs[-1]["train_loss"])
    model.load_state_dict(best)
    pred_ext=evaluate(model,ext_test);pred_local=evaluate(model,local_test)
    result={"new_external":counts,"epochs":5,"batch_size":44,"best_epoch_via_validation":best_epoch,
            "baseline_validation":baseline_val,"training_log":epochs,
            "independent_people_test":False,"reused_test_splits":True,
            "Kaggle_test":score(pred_ext),"Classroom_test":score(pred_local),"Mixed_test":score(pred_ext+pred_local)}
    path=HERE/"camera_v2_rare_results.json"; ck=HERE/"camera_v2_rare_candidate.pt"; pred=HERE/"camera_v2_rare_predictions.csv"
    assert not any(p.exists() for p in (path,ck,pred))
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with pred.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["test_origin","source","expected","predicted"]);w.writerows(pred_ext+pred_local)
    torch.save({"architecture":"CameraCNNv2","model":best,"labels":LABELS,"purpose":"unvalidated_demo",
                "preprocessing":"vision_face_crop_v1","selected_epoch":best_epoch,"training_run":"rare_2000"},ck)
    print(json.dumps({k:v for k,v in result.items() if k not in ("training_log","baseline_validation")},ensure_ascii=False))

if __name__=="__main__":main()
