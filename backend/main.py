import io
import sys
from contextlib import asynccontextmanager
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from backend.service import VALID_MODELS, VisionGuardService

service_state = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service_state["svc"] = VisionGuardService()
    yield
    service_state.clear()


app = FastAPI(title="VisionGuard AI v2 API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_service() -> VisionGuardService:
    svc = service_state.get("svc")
    if svc is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return svc


async def _read_image(file: UploadFile) -> Image.Image:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")


@app.get("/api/health")
def health():
    return _get_service().get_health()


@app.get("/api/metrics")
def metrics():
    return _get_service().get_metrics()


@app.get("/api/plots/{filename}")
def get_plot(filename: str):
    svc = _get_service()
    # Enforce basename-only PNG lookup to block directory traversal requests.
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid plot filename")
    path = svc.results_dir / "plots" / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(path, media_type="image/png")


@app.get("/api/samples")
def list_samples():
    return {"samples": _get_service().list_samples()}


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str):
    path = _get_service().get_sample_path(sample_id)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Sample not found")
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path, media_type=media)


@app.post("/api/screen")
async def screen(
    file: UploadFile = File(...),
    model_type: str = Query("ensemble"),
    diag_threshold: float = Query(0.5, ge=0.05, le=0.95),
    enable_tta: bool = Query(True),
    enable_xai: bool = Query(True),
):
    if model_type not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"model_type must be one of {VALID_MODELS}")
    image = await _read_image(file)
    return _get_service().screen(
        image=image,
        model_type=model_type,
        diag_threshold=diag_threshold,
        enable_tta=enable_tta,
        enable_xai=enable_xai,
    )


@app.post("/api/compare")
async def compare(
    file: UploadFile = File(...),
    diag_threshold: float = Query(0.5, ge=0.05, le=0.95),
    enable_tta: bool = Query(False),
):
    image = await _read_image(file)
    return _get_service().compare_all(
        image=image,
        diag_threshold=diag_threshold,
        enable_tta=enable_tta,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
