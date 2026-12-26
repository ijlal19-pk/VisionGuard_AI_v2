import io
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app


def _make_png_bytes():
    img = Image.new("RGB", (224, 224), color=(140, 80, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# Fetch a real held-out fundus sample so OOD rejection does not trigger on blank images.
def _get_test_fundus_bytes(client):
    res = client.get("/api/samples")
    if res.status_code == 200:
        samples = res.json().get("samples") or []
        if samples:
            img_res = client.get(f"/api/samples/{samples[0]['id']}")
            if img_res.status_code == 200:
                return img_res.content
    return _make_png_bytes()


def test_health():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "online"
        assert set(body["loaded_weights"].keys()) == {"teacher", "student", "transformer", "mlp", "ensemble"}
        assert body["param_counts"]["teacher"] > 20_000_000
        assert body["param_counts"]["mlp"] < 1_000_000


def test_metrics_returns_real_audit():
    with TestClient(app) as client:
        res = client.get("/api/metrics")
        assert res.status_code == 200
        body = res.json()
        assert "benchmark_ready" in body
        assert body["dataset_audit"] is not None
        assert body["dataset_audit"]["total_images"] == 2341
        assert body["dataset_audit"]["total_masks"] == 1151
        assert body["dataset_audit"]["passed"] is True
        if not body["benchmark_ready"]:
            assert body["benchmark"] is None


def test_samples_and_traversal_guard():
    with TestClient(app) as client:
        res = client.get("/api/samples")
        assert res.status_code == 200
        samples = res.json()["samples"]
        assert len(samples) > 0
        first = client.get(f"/api/samples/{samples[0]['id']}")
        assert first.status_code == 200
        bad_sample = client.get("/api/samples/nonexistent")
        assert bad_sample.status_code == 404
        bad_plot = client.get("/api/plots/..%2Fdataset_audit.json")
        assert bad_plot.status_code in (400, 404)


def test_screen_all_models():
    with TestClient(app) as client:
        img_bytes = _get_test_fundus_bytes(client)
        for model_name in ("student", "teacher", "transformer", "mlp", "ensemble"):
            enable_xai = model_name == "student"
            res = client.post(
                f"/api/screen?model_type={model_name}&enable_tta=false&enable_xai={str(enable_xai).lower()}",
                files={"file": ("test.png", img_bytes, "image/png")},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["status"] == "success"
            assert body["model_type"] == model_name
            assert 0.0 <= body["glaucoma_probability"] <= 1.0
            assert isinstance(body["segmentation_overlay"], str) and len(body["segmentation_overlay"]) > 50
            assert isinstance(body["disc_detected"], bool)
            if enable_xai:
                assert isinstance(body["gradcam_heatmap"], str) and len(body["gradcam_heatmap"]) > 50


def test_compare_endpoint():
    with TestClient(app) as client:
        img_bytes = _get_test_fundus_bytes(client)
        res = client.post(
            "/api/compare?enable_tta=false",
            files={"file": ("test.png", img_bytes, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "success"
        assert len(body["models"]) == 5
        assert body["consensus_diagnosis"] in ("Normal", "Glaucoma")
        assert 1 <= body["agreement_count"] <= 5


def test_invalid_image_returns_400():
    with TestClient(app) as client:
        res = client.post(
            "/api/screen?model_type=student",
            files={"file": ("bad.png", b"not-an-image", "image/png")},
        )
        assert res.status_code == 400
