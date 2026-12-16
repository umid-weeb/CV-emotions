"""Private, project-only expression reference examples (not identity matching)."""
from collections import defaultdict
from pathlib import Path
import json
import re
import threading

ROOT=Path(__file__).resolve().parent.parent/"data"/"Classroom_gallery"
LOCK=threading.Lock()
VALID_ID=re.compile(r"[0-9a-f]{20}\Z")
LABELS=("Xursand","Oddiy","Jahldor","Xafa")
CACHE={"key":None,"banks":None}


def items():
    p=ROOT/"manifest.json"
    if not p.is_file():return []
    rows=json.loads(p.read_text(encoding="utf-8"))["items"]
    return [r for r in rows if VALID_ID.fullmatch(r["id"]) and r["label"] in LABELS]


def preview(identifier):
    if not VALID_ID.fullmatch(identifier) or identifier not in {r["id"] for r in items()}:return None
    file=ROOT/(identifier+".jpg")
    return file.read_bytes() if file.is_file() else None


def references(model,feature):
    import torch
    from torch.nn import functional as F
    manifest=ROOT/"manifest.json"
    if not manifest.is_file():return {}
    key=(id(model),manifest.stat().st_mtime_ns)
    with LOCK:
        if CACHE["key"]!=key:
            rows=items();bank=defaultdict(list)
            if not rows:return {}
            pixels=[(ROOT/(r["id"]+".gray")).read_bytes() for r in rows]
            if any(len(p)!=1024 for p in pixels):return {}
            batch=torch.tensor([list(p) for p in pixels],dtype=torch.float32).reshape(-1,1,32,32)/255
            with torch.inference_mode():
                embeddings=F.normalize(model.expression_features(batch).flatten(1),dim=1)
            for i,r in enumerate(rows):bank[r["label"]].append((r,embeddings[i]))
            CACHE.update(key=key,banks={lab:([x[0] for x in group],torch.stack([x[1] for x in group])) for lab,group in bank.items()})
        banks=CACHE["banks"]
    with torch.inference_mode():
        query=F.normalize(feature.flatten(1),dim=1)[0]
        result={}
        for lab,(rows,vecs) in banks.items():
            i=int((vecs@query).argmax())
            r=rows[i]
            result[lab]={"id":r["id"],"label":lab,"source_id":r["source_id"],"original_name":r["original_name"],"url":"/classroom-reference/"+r["id"]+".jpg"}
    return result
