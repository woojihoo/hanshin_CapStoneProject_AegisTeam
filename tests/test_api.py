"""FastAPI 엔드포인트 통합 테스트 — 중고거래 흐름 (fastapi, httpx 설치 시에만 실행)."""
import os
import tempfile
from pathlib import Path

import cv2
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from wm_core import attacks as A  # noqa: E402
from wm_core import synth  # noqa: E402


@pytest.fixture()
def client():
    with tempfile.TemporaryDirectory() as d:
        os.environ["WM_DATA_DIR"] = d
        from backend.app.config import Settings
        from backend.app.main import create_app
        settings = Settings(data_dir=Path(d), wm_key=os.urandom(32), hmac_key=os.urandom(32),
                            enc_key=os.urandom(32), admin_key="k")
        yield TestClient(create_app(settings))


H = {"X-API-Key": "k"}


def png(img) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def test_auth_required(client):
    assert client.get("/api/listings").status_code == 401
    health = client.get("/api/health").json()
    assert health["token_bits"] == 64 and health["code"] == "BCH(127,64)"


def test_full_flow(client):
    files = [("photos", ("a.png", png(synth.product_photo(1)), "image/png")),
             ("photos", ("b.png", png(synth.product_photo(2)), "image/png"))]
    r = client.post("/api/listings", headers=H, files=files,
                    data={"listing_no": "A-1", "title": "카메라", "seller_id": "seller-kim"})
    assert r.status_code == 200, r.text
    photo = r.json()["photos"][0]
    assert len(r.json()["photos"]) == 2 and not photo["precheck"]["suspected"]

    marked = client.get(f"/api/photos/{photo['id']}/marked", headers=H)
    assert marked.status_code == 200 and marked.headers["content-type"] == "image/png"
    stolen = cv2.imdecode(__import__("numpy").frombuffer(marked.content, "uint8"), cv2.IMREAD_COLOR)

    # 도용자가 같은 사진을 반전해 다시 올리려 하면 거부
    r = client.post("/api/listings", headers=H, files=[("photos", ("x.png", png(A.mirror(stolen)), "image/png"))],
                    data={"listing_no": "B-9", "seller_id": "thief", "on_conflict": "reject"})
    assert r.status_code == 409

    shot = cv2.imencode(".jpg", A.app_screenshot(stolen, seed=3))[1].tobytes()
    r2 = client.post("/api/trace", headers=H, files={"file": ("shot.jpg", shot, "image/jpeg")},
                     data={"reported_seller_id": "thief"})
    assert r2.status_code == 200, r2.text
    body = r2.json()
    assert body["status"] == "identified" and body["verdict"] == "stolen"
    assert body["token_ref"] == photo["token_ref"] and body["original"]["listing_no"] == "A-1"
    assert "seller_id" not in str(body)  # 신원은 열람 절차로만

    r3 = client.post(f"/api/traces/{body['trace_id']}/reveal", headers=H, json={"reason": "도용 신고 조사"})
    assert r3.status_code == 200 and r3.json()["subject"]["seller_id"] == "seller-kim"
    assert client.get("/api/traces", headers=H).json()[0]["verdict"] == "stolen"
    v = client.get("/api/verify", headers=H).json()
    assert v["ok"] and v["ledger"]["entries"] == 2
