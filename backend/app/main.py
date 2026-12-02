"""FastAPI REST API + 관제 UI 정적 파일 제공 — 중고거래 사진 도용 추적.

핵심 API (논문의 /issue /trace /verify 를 중고거래 흐름에 맞춘 것):
  POST /api/listings   판매글 등록 = 사진별 64비트 가명 토큰 발급 + 워터마크 게시본 생성 (+ 등록 전 도용 검사)
  POST /api/trace      도용 신고 이미지 분석 (그림 2 판정 절차 + 판매자 비교로 도용 판정)
  GET  /api/verify     발급 원장·감사 로그 해시 체인 무결성 검증
기업 문서 시나리오(논문 원 사양, 24비트·PDF)는 backend/app/services.py 의 ForensicService 와
scripts/ 로 재현할 수 있다.

실행: uvicorn backend.app.main:app --reload   (프로젝트 루트에서)
"""

import hmac
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import ROOT, Settings, load_settings
from .ledger import ServiceError
from .market import MarketplaceService

MAX_UPLOAD = 50 * 1024 * 1024


class RevealRequest(BaseModel):
    reason: str


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or load_settings()
    svc = MarketplaceService(settings)
    app = FastAPI(title="중고거래 사진 도용 추적 시스템", version="0.3.0")
    app.state.service = svc

    def admin(x_api_key: str = Header(default="")) -> str:
        if not hmac.compare_digest(x_api_key.encode(), settings.admin_key.encode()):
            raise HTTPException(status_code=401, detail="API 키가 올바르지 않습니다.")
        return "admin"

    def run(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ServiceError as e:
            raise HTTPException(status_code=e.status, detail=e.message)

    def read_upload(file: UploadFile) -> bytes:
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(status_code=413, detail="파일이 너무 큽니다 (최대 50MB).")
        if not data:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")
        return data

    @app.get("/api/health")
    def health():
        from wm_core.dwt import HAVE_PYWT
        return {"status": "ok", "pywavelets": HAVE_PYWT, "profile": "marketplace",
                "code": svc.engine.code.name, "token_bits": svc.engine.code.k, "tile_px": svc.engine.tile}

    # ---- 판매글 등록 (토큰 발급) ----
    @app.post("/api/listings")
    def register_listing(photos: List[UploadFile] = File(...), listing_no: str = Form(...), title: str = Form(""),
                         seller_id: str = Form(...), on_conflict: str = Form("flag"), actor: str = Depends(admin)):
        files = [(f.filename or "photo", read_upload(f)) for f in photos]
        return run(svc.register_listing, listing_no, title, seller_id, files, on_conflict, actor)

    @app.get("/api/listings")
    def list_listings(actor: str = Depends(admin)):
        return svc.list_listings()

    @app.get("/api/photos/{photo_id}/marked")
    def marked_photo(photo_id: str, actor: str = Depends(admin)):
        data = run(svc.marked_photo, photo_id)
        return Response(content=data, media_type="image/png",
                        headers={"Content-Disposition": f'attachment; filename="{photo_id}_wm.png"'})

    @app.get("/api/tokens")
    def list_tokens(actor: str = Depends(admin)):
        return svc.list_tokens()

    # ---- 도용 신고 분석 ----
    @app.post("/api/trace")
    def trace(file: UploadFile = File(...), reported_listing_no: str = Form(""), reported_seller_id: str = Form(""),
              deep: bool = Form(False), actor: str = Depends(admin)):
        return run(svc.trace, read_upload(file), reported_listing_no, reported_seller_id, deep, actor)

    @app.get("/api/traces")
    def list_traces(actor: str = Depends(admin)):
        return svc.list_traces()

    @app.post("/api/traces/{trace_id}/reveal")
    def reveal(trace_id: str, body: RevealRequest, actor: str = Depends(admin)):
        return run(svc.reveal, trace_id, body.reason, actor)

    # ---- 감사 로그 ----
    @app.get("/api/audit")
    def list_audit(actor: str = Depends(admin)):
        return svc.list_audit()

    @app.get("/api/verify")
    def verify(actor: str = Depends(admin)):
        result = svc.verify()
        svc._audit(actor, "chain.verify", {"ok": result["ok"]})
        return result

    frontend = ROOT / "frontend"
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend), html=True), name="ui")
    return app


app = create_app()
