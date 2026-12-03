"""중고거래 사진 도용 추적 서비스 테스트: 등록 전 검사, 도용 판정, 정합 경로, 신원 보호."""
import os
import sqlite3
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.ledger import ServiceError
from backend.app.market import MarketplaceService
from wm_core import attacks as A
from wm_core import synth


def png(img) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def jpg(img, q=85) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture()
def svc():
    with tempfile.TemporaryDirectory() as d:
        yield MarketplaceService(Settings(data_dir=Path(d), wm_key=os.urandom(32), hmac_key=os.urandom(32),
                                          enc_key=os.urandom(32), admin_key="k"))


@pytest.fixture()
def listed(svc):
    a = svc.register_listing("A-100", "중고 카메라", "seller-kim",
                             [("a.jpg", png(synth.product_photo(1))), ("b.jpg", png(synth.product_photo(2)))])
    svc.register_listing("A-200", "자전거", "seller-lee", [("c.jpg", png(synth.product_photo(3)))])
    photo = a["photos"][0]
    return svc, photo, decode(svc.marked_photo(photo["id"]))


def test_each_photo_gets_its_own_64bit_token(svc):
    a = svc.register_listing("A-1", "", "s1", [("a.png", png(synth.product_photo(1))), ("b.png", png(synth.product_photo(2)))])
    refs = [p["token_ref"] for p in a["photos"]]
    assert len(set(refs)) == 2 and svc.engine.token_bytes == 8
    assert svc.verify()["ok"] and svc.verify_ledger()["entries"] == 2


def test_large_photo_is_normalized(svc):
    big = cv2.resize(synth.product_photo(4), (2400, 1800))
    p = svc.register_listing("A-1", "", "s1", [("big.jpg", png(big))])["photos"][0]
    assert (p["width"], p["height"]) == (1280, 960)
    with pytest.raises(ServiceError):
        svc.register_listing("A-2", "", "s1", [("tiny.png", png(synth.product_photo(5, (300, 300))))])


def test_precheck_flags_and_rejects_stolen_upload(listed):
    svc, photo, marked = listed
    flagged = svc.register_listing("B-1", "급처", "thief", [("x.jpg", jpg(A.mirror(marked)))])["photos"][0]
    assert flagged["precheck"]["suspected"]
    assert flagged["precheck"]["findings"][0]["type"] == "watermark"
    assert flagged["precheck"]["findings"][0]["listing_no"] == "A-100"
    with pytest.raises(ServiceError) as e:
        svc.register_listing("B-2", "급처", "thief", [("x.jpg", jpg(marked))], on_conflict="reject")
    assert e.value.status == 409
    assert "listing.rejected" in [a["action"] for a in svc.list_audit()]


def test_own_photo_reuse_is_not_suspected(listed):
    svc, photo, marked = listed
    p = svc.register_listing("A-101", "재등록", "seller-kim", [("a.jpg", jpg(marked))])["photos"][0]
    assert p["precheck"]["findings"] and not p["precheck"]["suspected"]


def test_unmarked_duplicate_found_by_phash(listed):
    svc, _, _ = listed
    p = svc.register_listing("B-3", "", "thief", [("x.jpg", jpg(synth.product_photo(2), 70))])["photos"][0]
    f = p["precheck"]["findings"][0]
    assert p["precheck"]["suspected"] and f["type"] == "visual_duplicate" and f["listing_no"] == "A-100"


def test_trace_verdicts(listed):
    svc, photo, marked = listed
    stolen = svc.trace(jpg(A.mirror(marked), 75), reported_seller_id="thief")
    assert stolen["status"] == "identified" and stolen["verdict"] == "stolen"
    assert stolen["token_ref"] == photo["token_ref"] and stolen["original"]["listing_no"] == "A-100"
    assert stolen["detail"]["view"].startswith("flip:")

    own = svc.trace(jpg(marked), reported_listing_no="A-100")
    assert own["verdict"] == "own_photo" and own["reported"]["registered"]

    other = svc.trace(jpg(marked), reported_listing_no="A-200")  # 등록된 다른 판매자의 판매글
    assert other["verdict"] == "stolen" and other["reported"]["same_seller"] is False

    assert svc.trace(jpg(marked))["verdict"] == "origin_found"


def test_app_screenshot_uses_reference_alignment(listed):
    svc, photo, marked = listed
    shot = A.app_screenshot(marked, seed=1, crop_frac=0.5)
    r = svc.trace(jpg(shot), reported_seller_id="thief")
    assert r["verdict"] == "stolen" and r["detail"]["path"] == "reference"
    assert r["visual"]["listing_no"] == "A-100" and r["visual"]["inliers"] >= 40


def test_unmarked_original_is_similar_only_and_unrelated_is_no_evidence(listed):
    svc, _, _ = listed
    sim = svc.trace(png(synth.product_photo(1)))  # 워터마크 넣기 전 원본이 밖에서 돌아다니는 경우
    assert sim["status"] == "undecidable" and sim["verdict"] == "similar_only"
    assert sim["original"]["listing_no"] == "A-100" and sim["token_ref"] is None
    with pytest.raises(ServiceError):
        svc.reveal(sim["trace_id"], "조사 목적 열람")
    none = svc.trace(png(synth.product_photo(99)))
    assert none["verdict"] == "no_evidence" and none["original"] is None


def test_unissued_token_is_not_attributed(listed):
    svc, _, _ = listed
    foreign = svc.engine.embed(synth.product_photo(50), os.urandom(8))  # 같은 키, 발급되지 않은 토큰
    r = svc.trace(png(foreign))
    assert r["status"] == "unissued" and r["verdict"] == "no_evidence"


def test_tampered_ledger(listed):
    svc, photo, marked = listed
    con = sqlite3.connect(str(svc.vault_db))
    con.execute("UPDATE ledger SET document_id='forged' WHERE id=2")
    con.commit()
    con.close()
    r = svc.trace(jpg(marked))
    assert r["status"] == "tampered" and r["verdict"] == "tampered"
    with pytest.raises(ServiceError):
        svc.reveal(r["trace_id"], "조사 목적 열람")


def test_seller_identity_encrypted_and_reveal_audited(listed):
    svc, photo, marked = listed
    raw = svc.vault_db.read_bytes() + svc.app_db.read_bytes()
    assert b"seller-kim" not in raw and b"seller-lee" not in raw
    r = svc.trace(jpg(marked), reported_seller_id="thief")
    with pytest.raises(ServiceError):
        svc.reveal(r["trace_id"], "")
    out = svc.reveal(r["trace_id"], "도용 신고 #2026-12")
    assert out["subject"] == {"seller_id": "seller-kim", "listing_no": "A-100", "photo_seq": 1}
    assert b"thief" not in svc.app_db.read_bytes()  # 신고 대상 판매자도 HMAC 참조값으로만 저장
    assert "identity.reveal" in [a["action"] for a in svc.list_audit()]


def test_validation(svc):
    with pytest.raises(ServiceError):
        svc.register_listing("", "", "s", [("a.png", png(synth.product_photo(1)))])
    with pytest.raises(ServiceError):
        svc.register_listing("A-1", "", "s", [("a.txt", b"hello")])
    with pytest.raises(ServiceError):
        svc.register_listing("A-1", "", "s", [])
    svc.register_listing("A-1", "", "s", [("a.png", png(synth.product_photo(1)))])
    with pytest.raises(ServiceError):
        svc.register_listing("A-1", "", "s", [("a.png", png(synth.product_photo(2)))])
