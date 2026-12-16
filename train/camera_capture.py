"""Local camera capture and participant-aware inventory. No full frames saved."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import uuid

LABELS=("Xursand","Oddiy","Jahldor","Xafa")
FRAME_COUNT=8
FRAME_BYTES=32*32
PGM_HEADER=b"P5\n32 32\n255\n"
DATA=Path(__file__).resolve().parent.parent/"data"
CAPTURES=Path(os.environ.get("CV_CAPTURE_DIR", DATA/"Camera_captures"))
CODE=re.compile(r"P[0-9]{2,4}\Z")


def save_capture(code,label,data):
    if not CODE.fullmatch(code) or label not in LABELS or len(data)!=FRAME_COUNT*FRAME_BYTES:
        raise ValueError("Invalid capture metadata")
    frames=[data[i:i+FRAME_BYTES] for i in range(0,len(data),FRAME_BYTES)]
    if len({hashlib.sha256(c).digest() for c in frames})<5:
        raise ValueError("Kamera kadrlari juda o‘xshash yoki to‘xtab qolgan.")
    if any(max(c)-min(c)<20 for c in frames):
        raise ValueError("Kadr juda qorong‘i yoki yuz ravshan emas.")
    now=datetime.now(timezone.utc)
    id=f"{code}_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    root=CAPTURES/label
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    temp=root/("."+id)
    temp.mkdir(mode=0o700)
    try:
        files=[]
        for i,c in enumerate(frames,1):
            name=f"frame_{i:02}.pgm"
            (temp/name).write_bytes(PGM_HEADER+c)
            files.append(name)
        meta={"capture_id":id,"participant_code":code,"label":label,"consent_confirmed":True,
              "created_utc":now.isoformat(),"source":"local_camera","input":"vision_face_crop_v1",
              "split":"unassigned","independent_source_count":1,"frames":files}
        (temp/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        temp.rename(root/id)
        return meta
    except Exception:
        shutil.rmtree(temp,ignore_errors=True)
        raise


def inventory():
    by_person=defaultdict(set)
    counts=Counter()
    for label in LABELS:
        for path in (CAPTURES/label).glob("P*/manifest.json"):
            try:
                data=json.loads(path.read_text(encoding="utf-8"))
                code=data["participant_code"]
                if data["label"]!=label or not CODE.fullmatch(code) or not data["consent_confirmed"]:continue
                if len(data["frames"])!=FRAME_COUNT:continue
                if not all(re.fullmatch(r"frame_0[1-8]\.pgm",x) and (path.parent/x).is_file() for x in data["frames"]):continue
                counts[label]+=1
                by_person[code].add(label)
            except (OSError,ValueError,TypeError,KeyError):continue
    matched=sum({"Xafa","Jahldor","Oddiy"}<=labels for labels in by_person.values())
    return {"clips":{label:counts[label] for label in LABELS},
            "participants":len(by_person),"matched_core_participants":matched}
