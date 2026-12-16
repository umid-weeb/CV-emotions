"""Local-only camera dashboard. No frames are saved or uploaded."""
from pathlib import Path
from collections import defaultdict, Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import csv
import json
import math
import threading
import subprocess

from camera_capture import save_capture, inventory, FRAME_COUNT, FRAME_BYTES, LABELS as CAPTURE_LABELS, CODE

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LABELS = ("Xursand", "Oddiy", "Jahldor", "Xafa")
STATE = {"model": None, "key": None, "error": "", "accuracy": None, "mode": "none"}
LOCK = threading.Lock()
FACE_SLOTS = threading.BoundedSemaphore(2)
FACE_HELPER = HERE / "face_detector"


def read_csv(path):
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        # The public demo is distributed without the private classroom dataset.
        return []


def get_stats():
    photos, frames, sources = (defaultdict(set) for _ in range(3))
    aug = Counter()
    for row in read_csv(DATA / "Augmentation_preview/manifest.csv"):
        label = row["label"]
        if label not in LABELS or not (DATA / row["source_frame"]).is_file():
            continue
        (frames if row["timestamp_s"] else photos)[label].add(row["source_frame"])
        sources[label].add(row["source_id"])
        if (DATA / "Augmentation_preview" / row["variant_relpath"]).is_file():
            aug[label] += 1
    counts = {k: {"photos": len(photos[k]), "frames": len(frames[k]),
                  "variants": aug[k], "sources": len(sources[k])} for k in LABELS}
    total = {name: sum(i[name] for i in counts.values()) for name in ("photos", "frames", "variants")}
    total["base"] = total["photos"] + total["frames"]
    total["people"] = len({r["participant_code"].strip() for r in
                           read_csv(DATA / "Participant_codes.csv") if r["participant_code"].strip()})
    return counts, total


def get_model():
    path = HERE / "run90" / "best_model.pt"
    if not path.is_file():
        path = HERE / "camera_v2_rare_candidate.pt"
    if not path.is_file():
        path = HERE / "camera_v2_trained.pt"
    mode = "demo"
    if not path.is_file():
        path = HERE / "camera_demo.pt"
    with LOCK:
        if not path.is_file():
            STATE.update(model=None, key=None, accuracy=None, error="", mode="none")
            return None
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key == STATE["key"]:
            return STATE["model"]
        STATE.update(model=None, key=key, accuracy=None, error="", mode="none")
        try:
            import torch
            from model import EmotionCNN
            torch.set_num_threads(2)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if tuple(checkpoint["labels"]) != LABELS:
                raise ValueError("class order")
            accuracy = None
            if mode == "validated":
                accuracy = float(checkpoint["heldout_accuracy"])
                if (checkpoint.get("heldout_by_person") is not True or int(checkpoint["heldout_count"]) < 4 or
                    set(checkpoint.get("heldout_labels", ())) != set(LABELS) or not 0 <= accuracy <= 1):
                    raise ValueError("missing independent evaluation")
            elif checkpoint.get("purpose") != "unvalidated_demo":
                raise ValueError("not a demo checkpoint")
            architecture = checkpoint.get("architecture", "EmotionCNN")
            if architecture == "CameraCNNv2":
                from model_v2 import CameraCNNv2
                model = CameraCNNv2()
            elif architecture == "EmotionCNN":
                model = EmotionCNN()
            else:
                raise ValueError("unknown architecture")
            model.load_state_dict(checkpoint["model"])
            run=checkpoint.get("training_run","v2_base")
            model_info={"architecture":architecture,"family":"CNN","parameters":sum(t.numel() for t in model.parameters()),
                        "input":"32 × 32 · kulrang","classes":len(LABELS),"training_epochs":None,"selected_epoch":checkpoint.get("selected_epoch"),
                        "training_examples":None,"classroom_frames":None,"external_photos":None}
            if run=="full90" and (HERE/"run90/result.json").is_file():
                report=json.loads((HERE/"run90/result.json").read_text(encoding="utf-8"))
                counts=report["counts"]
                local=counts["local_train_frames"]+counts.get("new_camera_train_frames",0)
                external=counts["external_train"]
                model_info.update(training_epochs=report["epochs"],training_examples=local+external,
                                  classroom_frames=local,external_photos=external)
            STATE.update(model=model.eval(),accuracy=accuracy,mode=mode,version=architecture,training_run=run,model_info=model_info)
        except Exception:
            STATE["error"] = "Model faylini ochib bo‘lmadi."
        return STATE["model"]

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, data, content_type="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def local_host(self):
        return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def do_GET(self):
        if not self.local_host():
            return self.reply(403, {"error": "Local host only"})
        if self.path == "/":
            return self.reply(200, (HERE / "camera.html").read_bytes(), "text/html; charset=utf-8")
        if self.path in {"/expression-gif/"+k+ext for k in ("happy","angry","sad","neutral") for ext in (".gif",".png")}:
            file=HERE/"expression_gifs"/self.path.rsplit("/",1)[-1]
            if not file.is_file():
                return self.reply(404,{"error":"Animation missing"})
            return self.reply(200,file.read_bytes(),"image/gif" if file.suffix==".gif" else "image/png")
        if self.path == "/api/capture/status":
            return self.reply(200,inventory())
        if self.path != "/api/status":
            return self.reply(404, {"error": "Not found"})
        try:
            classes, totals = get_stats()
            ready = get_model() is not None
            return self.reply(200, {"classes": classes, "totals": totals, "model_ready": ready,
                                    "validation_accuracy": STATE["accuracy"], "model_error": STATE["error"],
                                    "model_mode": STATE["mode"], "model_version": STATE.get("version") if ready else None, "training_run": STATE.get("training_run") if ready else None, "model_info": STATE.get("model_info") if ready else None, "face_detector_ready": FACE_HELPER.is_file()})
        except (OSError, ValueError, KeyError):
            return self.reply(503, {"error": "Dataset ro‘yxatini o‘qib bo‘lmadi."})

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local_host() or (origin and origin != "http://" + self.headers["Host"]):
            return self.reply(403, {"error": "Local request only"})
        if self.path == "/api/capture":
            return self.capture()
        if self.path == "/api/face":
            return self.detect_face()
        if self.path != "/api/predict":
            return self.reply(404, {"error": "Not found"})
        if self.headers.get("Content-Length") != "1024":
            return self.reply(400, {"error": "Expected a 32 × 32 grayscale crop"})
        model = get_model()
        if model is None:
            return self.reply(409, {"error": "Model hali yo‘q."})
        import torch
        pixels = self.rfile.read(1024)
        if len(pixels) != 1024:
            return self.reply(400, {"error": "Incomplete frame"})
        x = torch.tensor(list(pixels), dtype=torch.float32).reshape(1, 1, 32, 32) / 255
        if self.headers.get("X-Prediction-View") == "scores":
            with torch.inference_mode():
                scores=model(x).softmax(1)[0].tolist()
            if not all(math.isfinite(v) for v in scores):
                return self.reply(503,{"error":"Model natijasi yaroqsiz."})
            return self.reply(200,{"scores":dict(zip(LABELS,scores)),"mode":STATE["mode"]})
        # Controlled masking: one unmodified view plus four identical crops with one patch covered.
        patches = {"Ko‘z va qosh": (3,14,2,30), "Burun": (12,22,10,22),
                   "Og‘iz": (20,30,4,28), "Yonoqlar": None}
        expanded = x.repeat(1+len(patches),1,1,1)
        fill=x.mean()
        for j,coords in enumerate(patches.values(),1):
            if coords is None:
                expanded[j,0,12:23,1:9]=fill
                expanded[j,0,12:23,23:31]=fill
            else:
                y1,y2,x1,x2=coords
                expanded[j,0,y1:y2,x1:x2]=fill
        with torch.inference_mode():
            probs=model(expanded).softmax(1)
        scores=probs[0].tolist()
        if not all(math.isfinite(score) for row in probs.tolist() for score in row):
            return self.reply(503, {"error": "Model natijasi yaroqsiz."})
        winner=int(probs[0].argmax())
        effects_by_label={
            label:{name:round((scores[i]-float(probs[j,i]))*100,1)
                   for j,name in enumerate(patches,1)}
            for i,label in enumerate(LABELS)
        }
        return self.reply(200, {"scores":dict(zip(LABELS,scores)),
                                "effects_by_label":effects_by_label,
                                "effects_pp":effects_by_label[LABELS[winner]],
                                "effect_label":LABELS[winner], "mode":STATE["mode"]})

    def capture(self):
        code = self.headers.get("X-Participant-Code","")
        label = self.headers.get("X-Expression-Label","")
        if self.headers.get("X-Consent-Confirmed") != "yes":
            return self.reply(400,{"error":"Ishtirokchi roziligi kerak."})
        expected=FRAME_COUNT*FRAME_BYTES
        if self.headers.get("Content-Length") != str(expected) or not CODE.fullmatch(code) or label not in CAPTURE_LABELS:
            return self.reply(400,{"error":"Odam kodi yoki namuna formati noto‘g‘ri."})
        self.connection.settimeout(4)
        try:
            meta=save_capture(code,label,self.rfile.read(expected))
        except ValueError as err:
            return self.reply(400,{"error":str(err)})
        except OSError:
            return self.reply(503,{"error":"Namunani Mac’ga saqlab bo‘lmadi."})
        return self.reply(201,{"capture_id":meta["capture_id"],"frames":FRAME_COUNT})

    def detect_face(self):
        try:
            w=int(self.headers["X-Frame-Width"]);h=int(self.headers["X-Frame-Height"])
            length=int(self.headers["Content-Length"])
        except (TypeError,ValueError):
            return self.reply(400,{"error":"Missing frame size"})
        if not (32<=w<=400 and 32<=h<=400 and length==w*h):
            return self.reply(400,{"error":"Invalid frame size"})
        if not FACE_HELPER.is_file():
            return self.reply(503,{"error":"Face helper unavailable"})
        if not FACE_SLOTS.acquire(blocking=False):
            return self.reply(429,{"error":"Detector busy"})
        try:
            data=self.rfile.read(length)
            if len(data)!=length:
                return self.reply(400,{"error":"Incomplete frame"})
            result=subprocess.run([str(FACE_HELPER),str(w),str(h)],input=data,capture_output=True,check=True,timeout=2.5)
            faces=json.loads(result.stdout)
            return self.reply(200,{"faces":faces})
        except (subprocess.SubprocessError,OSError,ValueError):
            return self.reply(503,{"error":"Face detection unavailable"})
        finally:
            FACE_SLOTS.release()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"CV-emotions: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
