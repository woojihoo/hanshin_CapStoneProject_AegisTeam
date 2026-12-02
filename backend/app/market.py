"""중고거래 사진 도용 추적 서비스 (프레임워크 비의존 서비스 계층).

흐름
  1. 판매글 등록: 판매자가 올린 사진마다 64비트 가명 토큰을 발급(발급 원장, 판매자 ID 는 AES-GCM 암호화)하고
     워터마크를 넣은 게시용 사본을 만든다. 넣기 전에 '등록 전 도용 검사'를 한다:
       - 이미 다른 판매글의 워터마크가 들어 있는 사진인가 (퍼 온 게시 사진을 그대로 다시 올린 경우)
       - 등록된 다른 판매자의 사진과 pHash 가 거의 같은가 (워터마크가 지워진 경우)
  2. 도용 신고 분석: 신고된 이미지(다른 판매글·외부 사이트의 사진, 앱 화면 캡처, 재촬영본)에서
       블라인드 추출(그대로·반전·등록 크기 리사이즈) -> 실패하면 pHash 순으로 후보 원본과 특징점 정합 후 추출
     논문 그림 2 의 판정(BCH 복호 / 발급 토큰 / 해시 체인)을 거친 뒤, 신고된 판매글의 판매자와
     원본 판매자를 비교해 도용 여부를 판정한다. 판매자 비교는 HMAC 참조값끼리만 한다.
  3. 신원 열람: 원본 판매자 ID 는 사유를 남겨야만 복호화되고 감사 로그에 기록된다.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from wm_core import ReferenceFeatures, WatermarkEngine, WMConfig
from wm_core import phash as PH

from .config import Settings
from .db import MARKET_SCHEMA, connect
from .ledger import STATUS_LABELS, LedgerCore, ServiceError, _now

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_PHOTOS = 10
VISUAL_MIN_INLIERS = 40     # 워터마크 없이 '유사 원본'으로 볼 최소 특징점 인라이어 수

VERDICT_LABELS = {
    "stolen": "도용 확인 (원 판매자와 다른 판매자)",
    "own_photo": "본인 사진 (같은 판매자)",
    "origin_found": "원본 판매글 확인",
    "similar_only": "유사 원본 발견 (워터마크 미검출 · 보조 증거)",
    "no_evidence": "근거 없음",
    "tampered": "기록 위·변조 경고",
}


class MarketplaceService(LedgerCore):
    def __init__(self, settings: Settings):
        base = settings.data_dir / "market"
        super().__init__(settings, base / "app.db", base / "vault.db", MARKET_SCHEMA)
        self.photo_dir = base / "photos"
        self.photo_dir.mkdir(parents=True, exist_ok=True)
        self.engine = WatermarkEngine(settings.wm_key, WMConfig.marketplace())
        self._refs: dict = {}  # 사진 ID -> ReferenceFeatures (특징점 캐시)

    # ------------------------------------------------------------ 내부 도구
    def seller_ref(self, seller_id: str) -> str:
        """판매자 ID 의 HMAC 참조값. 업무 DB 에는 이 값만 두고 판매자끼리 같은지 비교할 때 쓴다."""
        return hmac.new(self.s.hmac_key, b"seller:" + seller_id.strip().encode("utf-8"), hashlib.sha256).hexdigest()

    @staticmethod
    def _decode(content: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ServiceError(400, "이미지를 해석할 수 없습니다.")
        return img

    def _normalize(self, img: np.ndarray) -> np.ndarray:
        """게시용 해상도로 정규화 (긴 변 max_side 이하). 워터마크는 이 해상도에서 넣는다."""
        h, w = img.shape[:2]
        s = self.s.max_side / max(h, w)
        if s < 1.0:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        if min(img.shape[:2]) < 2 * self.engine.tile:
            raise ServiceError(400, f"사진이 너무 작습니다. 짧은 변이 {2 * self.engine.tile}px 이상이어야 합니다.")
        return img

    def _photo_path(self, photo_id: str, marked: bool = False) -> Path:
        return self.photo_dir / f"{photo_id}{'_wm' if marked else ''}.png"

    def _photos(self) -> list:
        with connect(self.app_db) as con:
            return con.execute(
                "SELECT p.*, l.listing_no, l.title, l.seller_ref FROM photos p JOIN listings l ON l.id = p.listing_id"
            ).fetchall()

    def _photo(self, photo_id: str):
        with connect(self.app_db) as con:
            return con.execute(
                "SELECT p.*, l.listing_no, l.title, l.seller_ref FROM photos p JOIN listings l ON l.id = p.listing_id"
                " WHERE p.id=?", (photo_id,)).fetchone()

    def _listing_by_no(self, listing_no: str):
        with connect(self.app_db) as con:
            return con.execute("SELECT * FROM listings WHERE listing_no=?", (listing_no.strip(),)).fetchone()

    def _reference(self, photo_id: str) -> Optional[ReferenceFeatures]:
        ref = self._refs.get(photo_id)
        if ref is None:
            path = self._photo_path(photo_id)
            if not path.exists():
                return None
            img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            ref = self._refs[photo_id] = ReferenceFeatures.of(img)
        return ref

    def _sizes(self) -> list:
        return sorted({(r["width"], r["height"]) for r in self._photos()})

    def _lookup_token(self, token: bytes):
        """토큰 -> (색인, 원장 행, 사진 행). 원장에 없으면 원장 행이 None."""
        index = self.token_index(token)
        vrow = self._ledger_row(index)
        photo = self._photo(vrow["document_id"]) if vrow is not None else None
        return index, vrow, photo

    def _ranked_candidates(self, img: np.ndarray) -> List[Tuple[int, object]]:
        """등록 사진을 pHash 거리(반전본 포함 최솟값) 순으로 정렬."""
        q, qf = PH.phash_pair(img)
        out = [(min(PH.distance(q, r["phash"]), PH.distance(qf, r["phash"])), r) for r in self._photos()]
        out.sort(key=lambda t: t[0])
        return out

    # ------------------------------------------------------------ 등록 전 도용 검사
    def _precheck(self, img: np.ndarray, seller_ref: str) -> dict:
        findings = []
        res = self.engine.extract(img, page_sizes=self._sizes(), flip=True, detect_pages=False)
        if res.ok:
            index, vrow, photo = self._lookup_token(res.token)
            if photo is not None:
                findings.append({"type": "watermark", "listing_no": photo["listing_no"], "photo_seq": photo["seq"],
                                 "same_seller": photo["seller_ref"] == seller_ref})
        for dist, r in self._ranked_candidates(img):
            if dist > PH.DUPLICATE_DISTANCE:
                break
            if any(f["listing_no"] == r["listing_no"] and f["photo_seq"] == r["seq"] for f in findings):
                continue
            findings.append({"type": "visual_duplicate", "listing_no": r["listing_no"], "photo_seq": r["seq"],
                             "phash_distance": dist, "same_seller": r["seller_ref"] == seller_ref})
        suspected = any(not f["same_seller"] for f in findings)
        return {"suspected": suspected, "findings": findings}

    # ------------------------------------------------------------ 판매글 등록 (= 토큰 발급)
    def register_listing(self, listing_no: str, title: str, seller_id: str, photos: List[Tuple[str, bytes]],
                         on_conflict: str = "flag", actor: str = "admin") -> dict:
        """판매글과 사진을 등록하고 사진마다 토큰을 발급해 워터마크 게시본을 만든다.

        on_conflict: 등록 전 검사에서 다른 판매자의 사진으로 의심되면 'flag'(표시만 하고 등록) 또는 'reject'(거부).
        """
        listing_no, seller_id = (listing_no or "").strip(), (seller_id or "").strip()
        if not listing_no or not seller_id:
            raise ServiceError(400, "판매글 번호와 판매자 ID 는 필수입니다.")
        if on_conflict not in ("flag", "reject"):
            raise ServiceError(400, "on_conflict 는 flag 또는 reject 여야 합니다.")
        if not 1 <= len(photos) <= MAX_PHOTOS:
            raise ServiceError(400, f"사진은 1~{MAX_PHOTOS}장이어야 합니다.")
        if self._listing_by_no(listing_no) is not None:
            raise ServiceError(409, "이미 등록된 판매글 번호입니다.")
        imgs = []
        for name, content in photos:
            if Path(name or "").suffix.lower() not in IMAGE_EXTS:
                raise ServiceError(400, "사진은 PNG/JPG/BMP/WEBP 파일만 등록할 수 있습니다.")
            imgs.append(self._normalize(self._decode(content)))

        sref = self.seller_ref(seller_id)
        checks = [self._precheck(img, sref) for img in imgs]
        if on_conflict == "reject" and any(c["suspected"] for c in checks):
            self._audit(actor, "listing.rejected", {"listing_no": listing_no, "seller_ref": sref[:16],
                                                    "findings": [c["findings"] for c in checks]})
            raise ServiceError(409, "다른 판매자의 사진으로 의심되어 등록을 거부했습니다.")

        listing_id = uuid.uuid4().hex[:12]
        created = _now()
        with connect(self.app_db) as con:
            con.execute("INSERT INTO listings(id, listing_no, title, seller_ref, created_at) VALUES (?,?,?,?,?)",
                        (listing_id, listing_no, (title or "").strip() or listing_no, sref, created))
        out_photos = []
        for seq, ((name, _), img, check) in enumerate(zip(photos, imgs, checks), 1):
            photo_id = uuid.uuid4().hex[:12]
            subject = {"seller_id": seller_id, "listing_no": listing_no, "photo_seq": seq}
            token, index, _ = self._ledger_append(photo_id, subject, self.engine.token_bytes)
            marked = self.engine.embed(img, token, strength=self.s.strength)
            orig_png = cv2.imencode(".png", img)[1].tobytes()
            marked_png = cv2.imencode(".png", marked)[1].tobytes()
            self._photo_path(photo_id).write_bytes(orig_png)
            self._photo_path(photo_id, marked=True).write_bytes(marked_png)
            row = {"id": photo_id, "listing_id": listing_id, "seq": seq, "filename": Path(name).name,
                   "width": int(img.shape[1]), "height": int(img.shape[0]),
                   "sha256": hashlib.sha256(orig_png).hexdigest(), "marked_sha256": hashlib.sha256(marked_png).hexdigest(),
                   "phash": PH.phash_hex(img), "token_ref": index[:16], "precheck": json.dumps(check, ensure_ascii=False),
                   "created_at": created}
            with connect(self.app_db) as con:
                con.execute("INSERT INTO photos(id, listing_id, seq, filename, width, height, sha256, marked_sha256,"
                            " phash, token_ref, precheck, created_at) VALUES (:id,:listing_id,:seq,:filename,:width,"
                            ":height,:sha256,:marked_sha256,:phash,:token_ref,:precheck,:created_at)", row)
            out_photos.append(self._photo_public(row))
        self._audit(actor, "listing.register", {
            "listing_id": listing_id, "listing_no": listing_no, "seller_ref": sref[:16], "photos": len(imgs),
            "token_refs": [p["token_ref"] for p in out_photos],
            "suspected_photos": [p["seq"] for p in out_photos if p["precheck"]["suspected"]]})
        return {"id": listing_id, "listing_no": listing_no, "title": (title or "").strip() or listing_no,
                "created_at": created, "photos": out_photos}

    @staticmethod
    def _photo_public(row) -> dict:
        d = {k: row[k] for k in ("id", "seq", "filename", "width", "height", "phash", "token_ref", "created_at")}
        d["precheck"] = json.loads(row["precheck"]) if isinstance(row["precheck"], str) else row["precheck"]
        return d

    def list_listings(self) -> list:
        with connect(self.app_db) as con:
            listings = con.execute("SELECT * FROM listings ORDER BY created_at DESC, rowid DESC").fetchall()
            photos = con.execute("SELECT * FROM photos ORDER BY seq").fetchall()
        by_listing: dict = {}
        for p in photos:
            by_listing.setdefault(p["listing_id"], []).append(self._photo_public(p))
        return [{"id": r["id"], "listing_no": r["listing_no"], "title": r["title"], "seller_ref": r["seller_ref"][:16],
                 "created_at": r["created_at"], "photos": by_listing.get(r["id"], [])} for r in listings]

    def marked_photo(self, photo_id: str) -> bytes:
        path = self._photo_path(photo_id, marked=True)
        if not path.exists():
            raise ServiceError(404, "사진을 찾을 수 없습니다.")
        return path.read_bytes()

    # ------------------------------------------------------------ 도용 신고 분석 (/trace)
    def trace(self, image_bytes: bytes, reported_listing_no: str = "", reported_seller_id: str = "",
              deep: bool = False, actor: str = "admin") -> dict:
        img = self._decode(image_bytes)
        res = self.engine.extract(img, page_sizes=self._sizes(), flip=True, detect_pages=False, deep=deep)
        path = "blind"
        ranked = self._ranked_candidates(img)
        visual, checked = None, 0  # visual: (인라이어, 정합, 사진 행)
        if not res.ok:
            for dist, r in ranked[: self.s.max_candidates]:
                ref = self._reference(r["id"])
                if ref is None:
                    continue
                checked += 1
                cand, a = self.engine.extract_with_reference(img, ref)
                if a is not None and (visual is None or a.inliers > visual[0]):
                    visual = (a.inliers, a, r)
                if cand.ok:
                    res, path = cand, "reference"
                    break
                if cand.sync_score > res.sync_score:
                    res = cand

        # 논문 그림 2: BCH 복호 -> 발급 토큰 -> 해시 체인
        steps = {"bch_decoded": res.ok, "issued": None, "chain_intact": None}
        index, vrow, photo = None, None, None
        if not res.ok:
            status = "undecidable"
        else:
            index, vrow, photo = self._lookup_token(res.token)
            steps["issued"] = vrow is not None
            if vrow is None:
                status = "unissued"
            else:
                steps["chain_intact"] = self.verify_ledger()["ok"]
                status = "identified" if steps["chain_intact"] else "tampered"

        # 신고된 판매글의 판매자 (등록된 판매글이면 그 판매자, 아니면 입력한 판매자 ID)
        reported_ref, reported_registered = None, False
        if reported_listing_no.strip():
            rl = self._listing_by_no(reported_listing_no)
            if rl is not None:
                reported_ref, reported_registered = rl["seller_ref"], True
        if reported_ref is None and reported_seller_id.strip():
            reported_ref = self.seller_ref(reported_seller_id)

        phash_of = {r["id"]: d for d, r in ranked}
        origin = photo
        if status == "tampered":
            verdict = "tampered"
        elif status == "identified" and photo is not None:
            verdict = ("origin_found" if reported_ref is None
                       else "own_photo" if reported_ref == photo["seller_ref"] else "stolen")
        else:
            near = ranked[0] if ranked and ranked[0][0] <= PH.DUPLICATE_DISTANCE else None
            if visual is not None and visual[0] >= VISUAL_MIN_INLIERS:
                origin = visual[2]
            elif near is not None:
                origin = near[1]
            verdict = "similar_only" if origin is not None else "no_evidence"

        same_seller = None if (reported_ref is None or origin is None) else reported_ref == origin["seller_ref"]
        trace_id = uuid.uuid4().hex[:12]
        detail = {
            "steps": steps,
            "path": path,
            "sync_score": round(res.sync_score, 2),
            "regions_locked": res.regions_locked,
            "repetitions": res.repetitions,
            "bch_corrected_bits": res.corrected,
            "bch_capacity": self.engine.code.t,
            "ber": round(res.ber, 4),
            "view": res.view,
            "image_size": [int(img.shape[1]), int(img.shape[0])],
            "candidates_checked": checked,
        }
        out = {
            "trace_id": trace_id,
            "status": status,
            "status_label": STATUS_LABELS[status],
            "verdict": verdict,
            "verdict_label": VERDICT_LABELS[verdict],
            "token_ref": index[:16] if index and vrow is not None else None,
            "issued_at": vrow["issued_at"] if vrow is not None else None,
            # precheck: 원본으로 나온 사진 자체가 등록 때 다른 판매자 사진으로 의심됐다면(flag 정책으로 등록된 경우)
            #           그 사진의 워터마크는 도용자 것일 수 있으므로 등록 당시 근거를 함께 보여 준다.
            "original": None if origin is None else {
                "listing_no": origin["listing_no"], "title": origin["title"], "photo_id": origin["id"],
                "photo_seq": origin["seq"], "phash_distance": phash_of.get(origin["id"]),
                "precheck": json.loads(origin["precheck"])},
            "reported": {"listing_no": reported_listing_no.strip() or None, "registered": reported_registered,
                         "same_seller": same_seller},
            "visual": None if visual is None else {
                "listing_no": visual[2]["listing_no"], "photo_seq": visual[2]["seq"], "inliers": visual[0],
                "coverage": round(visual[1].coverage, 3), "scale": round(visual[1].scale, 3),
                "flipped": visual[1].flipped},
            "detail": detail,
        }
        with connect(self.app_db) as con:
            con.execute(
                "INSERT INTO reports(id, created_at, status, verdict, token_index, photo_id, reported_listing_no,"
                " reported_seller_ref, detail, image_sha256) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (trace_id, _now(), status, verdict, vrow["token_index"] if vrow is not None else None,
                 origin["id"] if origin is not None else None, reported_listing_no.strip() or None, reported_ref,
                 json.dumps({**detail, "original": out["original"], "visual": out["visual"],
                             "reported": out["reported"]}, ensure_ascii=False),
                 hashlib.sha256(image_bytes).hexdigest()))
        self._audit(actor, "trace.run", {"trace_id": trace_id, "status": status, "verdict": verdict,
                                         "token_ref": out["token_ref"], "path": path})
        return out

    def reveal(self, trace_id: str, reason: str, actor: str = "admin") -> dict:
        """워터마크로 원본이 식별된 신고의 원 판매자 열람. 사유를 남기고 감사 로그에 기록한다."""
        if len((reason or "").strip()) < 5:
            raise ServiceError(400, "열람 사유를 5자 이상 입력해야 합니다.")
        with connect(self.app_db) as con:
            t = con.execute("SELECT * FROM reports WHERE id=?", (trace_id,)).fetchone()
        if t is None:
            raise ServiceError(404, "신고 분석 기록을 찾을 수 없습니다.")
        if t["status"] != "identified" or not t["token_index"]:
            raise ServiceError(409, "워터마크로 원본이 식별된 기록만 열람할 수 있습니다.")
        if not self.verify_ledger()["ok"]:
            raise ServiceError(409, "발급 원장의 해시 체인이 깨져 있어 열람할 수 없습니다.")
        v = self._ledger_row(t["token_index"])
        if v is None:
            raise ServiceError(404, "원장 기록을 찾을 수 없습니다.")
        subject = self._ledger_open(v)
        self._audit(actor, "identity.reveal", {"trace_id": trace_id, "token_ref": t["token_index"][:16],
                                               "reason": reason.strip()})
        return {"trace_id": trace_id, "token_ref": t["token_index"][:16], "photo_id": v["document_id"],
                "issued_at": v["issued_at"], "subject": subject}

    def list_traces(self, limit: int = 100) -> list:
        with connect(self.app_db) as con:
            rows = con.execute("SELECT * FROM reports ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"])
            d["token_ref"] = d.pop("token_index")[:16] if d["token_index"] else None
            d.pop("reported_seller_ref", None)
            d["status_label"] = STATUS_LABELS.get(d["status"], d["status"])
            d["verdict_label"] = VERDICT_LABELS.get(d["verdict"], d["verdict"])
            out.append(d)
        return out
