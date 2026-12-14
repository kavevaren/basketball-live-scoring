"""Server demo skor basket dengan model YOLO hasil training (kelas: basketball, rim).

Jalankan dari folder utama repo:
    python -m uvicorn demo.server:app --port 8002
lalu buka http://localhost:8002

Model bola + ring: model/basketball.pt (ganti lewat env MODEL).
Opsional: taruh model/yolo11n.pt (COCO) untuk mendeteksi pemain, dipakai fitur "tim dari warna baju".
Skor hanya hidup di halaman; tidak ada data yang disimpan.
"""

import io
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from demo.rims import RIM_LABELS, pick, rims_from_backboard, rims_from_color
from demo.shots import RimLine, detect_made_shots

# Tanpa ini ultralytics mencoba memasang paket sendiri.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).with_name("index.html")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
RIM_CONF = 0.25

app = FastAPI(title="Basketball YOLO demo")
_lock = threading.Lock()


def model_path() -> Path:
    return Path(os.environ.get("MODEL") or ROOT / "model" / "basketball.pt")


def person_model_path() -> Path:
    return Path(os.environ.get("PERSON_MODEL") or ROOT / "model" / "yolo11n.pt")


def device() -> str:
    """cuda:0 bila ada GPU NVIDIA, selain itu cpu. Paksa lewat env DEVICE=cpu."""
    import torch

    if os.environ.get("DEVICE") == "cpu" or not torch.cuda.is_available():
        return "cpu"
    return "cuda:0"


def gpu_info() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"gpu": None}
    free, total = torch.cuda.mem_get_info(0)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "vramUsedMB": round((total - free) / 2**20),
        "vramTotalMB": round(total / 2**20),
    }


@lru_cache(maxsize=2)
def load_model(path: str):
    from ultralytics import YOLO

    return YOLO(path)


def open_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, ImportError, Image.DecompressionBombError) as e:
        raise HTTPException(400, "File bukan gambar yang bisa dibaca") from e


def predict(path: Path, image: Image.Image, conf: float, classes=None):
    dev = device()
    # imgsz 1280: bola jauh dari kamera hanya beberapa piksel, di 640 sering hilang.
    return load_model(str(path)).predict(
        image, conf=conf, classes=classes, imgsz=1280, device=dev, half=dev != "cpu", verbose=False
    )[0]


def boxes(result) -> list[dict]:
    return [
        {"label": result.names[int(c)], "confidence": round(s, 3), "box": [round(v, 1) for v in b]}
        for b, s, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True)
    ]


def rims_from_detections(detections: list[dict]) -> list[dict]:
    return [
        {"x1": d["box"][0], "y1": d["box"][1], "x2": d["box"][2], "y2": d["box"][3], "conf": d["confidence"]}
        for d in detections
        if d["label"].lower() in RIM_LABELS and d["confidence"] >= RIM_CONF
    ]


def color_rims(image: Image.Image, count: int) -> dict:
    """Cadangan bila model tidak menemukan ring: cari ring oranye, lalu papan putih."""
    scale = min(1.0, 960 / max(image.size))
    small = image if scale == 1 else image.resize((round(image.width * scale), round(image.height * scale)))
    rgb = np.asarray(small)

    def back(rims: list[dict]) -> list[dict]:
        return [{**r, **{k: round(r[k] / scale, 1) for k in ("x1", "y1", "x2", "y2")}} for r in rims]

    orange = pick(rims_from_color(rgb), count)
    if len(orange) >= count:
        return {"source": "warna oranye", "rims": back(orange)}
    return {"source": "papan putih + ring", "rims": back(pick(orange + rims_from_backboard(rgb), count))}


def find_rims(detections: list[dict], image: Image.Image, count: int) -> dict:
    rims = rims_from_detections(detections)
    if rims:
        return {"source": model_path().name, "rims": pick(rims, count)}
    return color_rims(image, count)


def detect_image(data: bytes, conf: float, rim_count: int) -> dict:
    path = model_path()
    if not path.is_file():
        raise HTTPException(503, f"Model tidak ditemukan: {path}")
    image = open_image(data)
    with _lock:
        started = time.perf_counter()
        # conf rendah supaya ring tetap ikut; bola disaring lagi di halaman.
        detections = boxes(predict(path, image, min(conf, RIM_CONF)))
        people = person_model_path()
        if people.is_file():
            detections += boxes(predict(people, image, 0.25, classes=[0]))  # kelas 0 COCO = person
        elapsed_ms = (time.perf_counter() - started) * 1000
    out = {
        "width": image.width,
        "height": image.height,
        "model": path.name,
        "device": device(),
        "ms": round(elapsed_ms, 1),
        "detections": [d for d in detections if d["confidence"] >= conf or d["label"] == "rim"],
    }
    if rim_count:
        out["rims"] = find_rims(detections, image, rim_count)
    return out


@app.on_event("startup")
def warm_up():
    """Muat model dan jalankan satu prediksi kosong, supaya permintaan pertama tidak lambat."""
    path = model_path()
    if not path.is_file():
        return
    with _lock:
        predict(path, Image.new("RGB", (640, 360)), 0.25)
    print(f"[demo] model {path.name} siap di {device()} {gpu_info().get('gpu') or ''}".strip(), flush=True)


@app.get("/")
def page():
    return FileResponse(PAGE, media_type="text/html")


@app.get("/status")
def status():
    path = model_path()
    return {
        "model": path.name,
        "modelReady": path.is_file(),
        "rimModel": path.name if path.is_file() else None,
        "personModel": person_model_path().name if person_model_path().is_file() else None,
        **gpu_info(),
        "device": device(),
    }


class Observation(BaseModel):
    t_ms: int
    x: float
    y: float
    conf: float


class ShotsRequest(BaseModel):
    """Ring = dua ujung bibir ring; semua koordinat dalam piksel frame yang sama."""

    x1: float
    y1: float
    x2: float
    y2: float
    observations: list[Observation] = Field(max_length=600)


@app.post("/shots")
def shots(body: ShotsRequest):
    rim = RimLine(min(body.x1, body.x2), max(body.x1, body.x2), (body.y1 + body.y2) / 2)
    if rim.width < 5:
        raise HTTPException(400, "Tandai ring dari ujung kiri ke ujung kanan")
    observations = [SimpleNamespace(**o.model_dump()) for o in body.observations]
    return [{"t_ms": m.t_ms, "confidence": m.confidence} for m in detect_made_shots(observations, rim)]


async def read_image_body(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Gambar terlalu besar (maksimal 8 MB)")
    if not data:
        raise HTTPException(400, "Body kosong")
    return bytes(data)


@app.post("/detect")
async def detect(
    request: Request,
    conf: float = Query(0.25, ge=0.01, le=1.0),
    rims: int = Query(0, ge=0, le=2, description="Juga cari ring sebanyak ini (0 = tidak)"),
):
    """Body = byte gambar mentah (JPEG/PNG)."""
    return await run_in_threadpool(detect_image, await read_image_body(request), conf, rims)


@app.post("/rims")
async def rims(request: Request, count: int = Query(1, ge=1, le=2)):
    """Cari `count` ring (1 = half court, 2 = full court). Body = byte gambar mentah."""
    data = await read_image_body(request)
    result = await run_in_threadpool(detect_image, data, RIM_CONF, count)
    return result["rims"]
