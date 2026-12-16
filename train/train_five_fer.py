"""FER-2013 supplementary experiment: five balanced epochs on Mac."""
import csv, json, shutil, subprocess, math, random
from collections import defaultdict, Counter
from pathlib import Path

import torch
from torch import nn
from model import EmotionCNN
from train_camera_facecrop import load, LABELS
from train_five import augment

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
ADD=DATA/"External"/"Kaggle_FER2013"

def main():
    torch.manual_seed(47);torch.set_num_threads(2)
    rng=random.Random(47)
    local,_,_=load()
    previous=json.loads((HERE/"five_epoch_result.json").read_text())
    test_source=set(previous["test_source_ids"])
    train={k:{i:xs for i,xs in g.items() if i not in test_source} for k,g in local.items()}
    test=[(i,k,x) for k,g in local.items() for i,xs in g.items() if i in test_source for x in xs]
    assert len(test)==previous["test_frames"]
    assert all(train.values())
    assert all(test_source.isdisjoint(g) for g in train.values())
    with (ADD/"provenance.csv").open(newline="",encoding="utf8") as f: extras=list(csv.DictReader(f))
    assert len(extras)==5 and all(x["label"]=="Jahldor" and x["usage"]=="train_only" for x in extras)
    ff=shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    external=[]
    for x in extras:
        p=ADD/x["file"]
        raw=subprocess.check_output([ff,"-nostdin","-v","error","-i",str(p),"-vf","scale=32:32,format=gray","-frames:v","1","-f","rawvideo","-"])
        assert len(raw)==1024
        external.append(torch.tensor(list(raw),dtype=torch.float32).reshape(1,32,32)/255)
    def example(k):
        src=rng.choice(tuple(train[k]))
        return rng.choice(train[k][src])
    model=EmotionCNN()
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.008)
    objective=nn.CrossEntropyLoss()
    history=[]
    for epoch in range(1,6):
        losss=[]
        for step in range(20):
            samples=[];y=[]
            for class_id,k in enumerate(LABELS):
                samples.append(example(k))
                # One of the two anger positions uses FER only on alternate batches.
                samples.append(external[((epoch-1)*10+step//2)%5] if k=="Jahldor" and step%2==0 else example(k))
                y.extend((class_id,class_id))
            opt.zero_grad(set_to_none=True)
            pred=model(augment(torch.stack(samples)))
            loss=objective(pred,torch.tensor(y));loss.backward();opt.step()
            losss.append(loss.item())
        history.append(sum(losss)/len(losss))
        print(f"Epoch {epoch}/5: training loss {history[-1]:.4f}",flush=True)
    with torch.inference_mode():
        model.eval()
        yhat=model(torch.stack([x for _,_,x in test])).argmax(1).tolist()
    matrix=[[0]*4 for _ in LABELS]
    for (_,k,_),i in zip(test,yhat):matrix[LABELS.index(k)][i]+=1
    correct=sum(matrix[i][i] for i in range(4))
    report={"epochs":5,"batch_size":8,"updates_per_epoch":20,"train_loss":history,
            "test_groups":previous["test_groups"],"test_source_ids":sorted(test_source),
            "test_frames":len(test),"test_correct":correct,"test_frame_accuracy":correct/len(test),
            "independent_people_test":False,"reuse_of_source_heldout":True,"external_train_examples":5,
            "labels":list(LABELS),"per_class_correct_and_total":{k:[matrix[i][i],sum(matrix[i])] for i,k in enumerate(LABELS)},
            "confusion_true_rows":matrix}
    report_path=HERE/"five_epoch_fer_result.json"; model_path=HERE/"camera_five_epoch_fer.pt"
    assert not report_path.exists() and not model_path.exists()
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    torch.save({"model":model.state_dict(),"labels":LABELS,"purpose":"unvalidated_demo",
                "preprocessing":"vision_face_crop_v1","note":"5 epochs, 5 sourced FER-2013 anger images, reused source holdout"},model_path)
    print(json.dumps(report,ensure_ascii=False))

if __name__=="__main__": main()
