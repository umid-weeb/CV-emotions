"""Five scratch-training epochs; select by validation, then open held-out data."""
import copy,csv,json,random,statistics
from pathlib import Path
import torch
from torch import nn

from model_v2 import CameraCNNv2
from train_camera_facecrop import load,LABELS
from train_five import augment
from train_mix_fer1500 import external_rows,evaluate,score

HERE=Path(__file__).resolve().parent


def metric(model, rows):
    summary=score(evaluate(model,rows))
    macro=statistics.mean(a/b for a,b in summary["per_class"].values() if b)
    return summary,macro


def main():
    torch.manual_seed(117)
    torch.set_num_threads(4)
    rng=random.Random(117)
    ext,external_test=external_rows()
    validation=[]
    for k,values in ext.items():
        rng.shuffle(values)
        validation.extend(("FER_validation",f"{k}:{i}",k,x) for i,x in enumerate(values[:50]))
        ext[k]=values[50:]
    assert all(len(v)==250 for v in ext.values()) and len(validation)==200
    local,_,_=load()
    holdout=set(json.loads((HERE/"five_epoch_result.json").read_text())["test_source_ids"])
    train_local={k:{src:xs for src,xs in group.items() if src not in holdout} for k,group in local.items()}
    local_test=[("Sinf",f"{src}:{i}",k,x) for k,g in local.items() for src,xs in g.items() if src in holdout for i,x in enumerate(xs)]
    assert len(local_test)==11 and all(train_local.values())
    assert all(holdout.isdisjoint(g) for g in train_local.values())
    model=CameraCNNv2()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0025,total_steps=250,pct_start=.14)
    objective=nn.CrossEntropyLoss(label_smoothing=.04)
    best_score=-1;best=None;best_epoch=0
    history=[]
    for epoch in range(1,6):
        for values in ext.values():rng.shuffle(values)
        model.train();total=0
        for offset in range(0,250,5):
            imgs=[];labels=[]
            for i,k in enumerate(LABELS):
                xs=ext[k][offset:offset+5]
                key=rng.choice(tuple(train_local[k]))
                imgs+=xs+[rng.choice(train_local[k][key])]
                labels += [i]*6
            x=augment(torch.stack(imgs));y=torch.tensor(labels)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=objective(logits,y)
            loss.backward();optimizer.step();scheduler.step()
            total+=loss.item()
        val,macro=metric(model,validation)
        history.append({"epoch":epoch,"loss":total/50,"validation":val,"validation_macro_recall":macro})
        print(f"Epoch {epoch}/5: loss={total/50:.4f}, validation={val['correct']}/{val['total']}, anger={val['per_class']['Jahldor']}",flush=True)
        if macro>best_score:
            best_score=macro;best_epoch=epoch;best=copy.deepcopy(model.state_dict())
    assert best is not None
    model.load_state_dict(best)
    pred_ext=evaluate(model,external_test)
    pred_local=evaluate(model,local_test)
    result={"epochs":5,"batch_size":24,"architecture":"CameraCNNv2","best_epoch_via_validation":best_epoch,
            "external_train":1000,"external_validation":200,"external_test":300,
            "local_test_source_count":len(holdout),"local_test_previously_used":True,
            "independent_people_test":False,"training_log":history,
            "Kaggle_test":score(pred_ext),"Classroom_test":score(pred_local),
            "Mixed_test":score(pred_ext+pred_local)}
    checkpoint=HERE/"camera_v2_trained.pt";report=HERE/"camera_v2_results.json"
    comparison=HERE/"camera_v2_predictions.csv"
    assert not any(p.exists() for p in (checkpoint,report,comparison))
    torch.save({"architecture":"CameraCNNv2","model":best,"labels":LABELS,"purpose":"unvalidated_demo",
                "preprocessing":"vision_face_crop_v1","selected_epoch":best_epoch},checkpoint)
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with comparison.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["test_origin","source","expected","predicted"]);w.writerows(pred_ext+pred_local)
    print(json.dumps({k:v for k,v in result.items() if k!="training_log"},ensure_ascii=False))

if __name__=="__main__":main()
