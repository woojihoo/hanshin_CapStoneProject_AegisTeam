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


# ---------------- 기업 문서 유출 추적 (/api/doc) ----------------

def test_document_auth_and_health(client):
    assert client.get("/api/doc/documents").status_code == 401
    health = client.get("/api/health").json()
    assert health["document"]["token_bits"] == 24 and health["document"]["code"] == "BCH(63,24)"


def test_document_full_flow(client):
    page = png(synth.document_page(1))
    r = client.post("/api/doc/documents", headers=H, files={"file": ("doc.png", page, "image/png")},
                    data={"title": "보안 문서"})
    assert r.status_code == 200, r.text
    doc_id = r.json()["id"]
    r = client.post("/api/doc/issue", headers=H, json={"document_id": doc_id, "subject_id": "E1", "subject_name": "kim"})
    assert r.status_code == 200 and r.headers["X-Token-Ref"]

    # 배포본을 화면에 띄워 폰으로 찍은 것처럼 만든 촬영본으로 역추적
    leaked = cv2.imdecode(__import__("numpy").frombuffer(r.content, "uint8"), cv2.IMREAD_COLOR)
    shot, _ = A.screen_shoot(leaked, seed=1)
    r2 = client.post("/api/doc/trace", headers=H, files={"file": ("leak.jpg", cv2.imencode(".jpg", shot)[1].tobytes(), "image/jpeg")})
    assert r2.status_code == 200, r2.text
    body = r2.json()
    assert body["status"] == "identified" and body["token_ref"] == r.headers["X-Token-Ref"]
    r3 = client.post(f"/api/doc/traces/{body['trace_id']}/reveal", headers=H, json={"reason": "유출 사고 조사"})
    assert r3.status_code == 200 and r3.json()["subject"]["subject_id"] == "E1"
    assert client.get("/api/doc/traces", headers=H).json()[0]["status"] == "identified"
    v = client.get("/api/doc/verify", headers=H).json()
    assert v["ok"] and v["ledger"]["entries"] == 1
    actions = [a["action"] for a in client.get("/api/doc/audit", headers=H).json()]
    assert "identity.reveal" in actions


def test_two_systems_keep_separate_ledgers(client):
    page = png(synth.document_page(2))
    doc_id = client.post("/api/doc/documents", headers=H, files={"file": ("d.png", page, "image/png")}).json()["id"]
    assert client.post("/api/doc/issue", headers=H, json={"document_id": doc_id, "subject_id": "E2"}).status_code == 200
    # 문서 발급은 중고거래 원장에 들어가지 않는다
    assert client.get("/api/verify", headers=H).json()["ledger"]["entries"] == 0
    assert client.get("/api/doc/verify", headers=H).json()["ledger"]["entries"] == 1
    assert client.get("/api/tokens", headers=H).json() == []
