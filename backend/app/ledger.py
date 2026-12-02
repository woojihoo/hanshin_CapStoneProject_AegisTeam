"""발급 원장(해시 체인 + AES-GCM)과 감사 로그 — 문서 서비스와 중고거래 서비스가 함께 쓰는 공통 계층.

발급 원장(vault.db) 각 행 = 토큰 HMAC 색인 + AES-256-GCM 으로 암호화한 대상 정보 + 직전 행 해시.
토큰 원문은 저장하지 않고, 행을 고치거나 지우거나 끼워 넣으면 verify_ledger 가 실패한다.
감사 로그(app.db audit_log)도 같은 방식의 해시 체인이다.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import Settings
from .db import VAULT_SCHEMA, connect, init_db

GENESIS = "0" * 64

STATUS_LABELS = {
    "identified": "배포 대상 식별",
    "undecidable": "판정 불가 (재촬영)",
    "unissued": "미발급 토큰 (오탐 처리)",
    "tampered": "기록 위·변조 경고",
}


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _ledger_hash(prev: str, row_id: int, token_index: str, enc_subject: bytes, document_id: str, issued_at: str) -> str:
    return _sha256(prev, str(row_id), token_index, enc_subject.hex(), document_id, issued_at)


def _aad(token_index: str, document_id: str, issued_at: str) -> bytes:
    return f"{token_index}|{document_id}|{issued_at}".encode("utf-8")


class LedgerCore:
    def __init__(self, settings: Settings, app_db: Path, vault_db: Path, app_schema: str):
        self.s = settings
        self.app_db = app_db
        self.vault_db = vault_db
        app_db.parent.mkdir(parents=True, exist_ok=True)
        init_db(self.app_db, app_schema)
        init_db(self.vault_db, VAULT_SCHEMA)
        self._aes = AESGCM(settings.enc_key)
        self._lock = threading.Lock()

    # ------------------------------------------------------------ 색인·감사
    def token_index(self, token: bytes) -> str:
        """토큰의 HMAC 색인. 원장은 토큰 원문 대신 이 값으로만 조회한다."""
        return hmac.new(self.s.hmac_key, token, hashlib.sha256).hexdigest()

    def _audit(self, actor: str, action: str, detail: dict) -> None:
        payload = json.dumps(detail, ensure_ascii=False, sort_keys=True)
        with self._lock, connect(self.app_db) as con:
            row = con.execute("SELECT entry_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
            prev = row["entry_hash"] if row else GENESIS
            ts = _now()
            con.execute(
                "INSERT INTO audit_log(ts, actor, action, detail, prev_hash, entry_hash) VALUES (?,?,?,?,?,?)",
                (ts, actor, action, payload, prev, _sha256(prev, ts, actor, action, payload)),
            )

    # ------------------------------------------------------------ 발급 원장
    def _ledger_append(self, document_id: str, subject: dict, token_bytes: int) -> Tuple[bytes, str, str]:
        """CSPRNG 토큰을 뽑아 원장에 한 행을 추가한다. 반환: (토큰, HMAC 색인, 발급 시각)."""
        plain = json.dumps(subject, ensure_ascii=False).encode("utf-8")
        with self._lock:
            for _ in range(16):  # 색인 충돌(같은 토큰)이면 새로 뽑는다
                token = secrets.token_bytes(token_bytes)
                index = self.token_index(token)
                issued_at = _now()
                nonce = secrets.token_bytes(12)
                enc = nonce + self._aes.encrypt(nonce, plain, _aad(index, document_id, issued_at))
                try:
                    with connect(self.vault_db) as con:
                        last = con.execute("SELECT id, row_hash FROM ledger ORDER BY id DESC LIMIT 1").fetchone()
                        prev = last["row_hash"] if last else GENESIS
                        row_id = (last["id"] + 1) if last else 1
                        con.execute(
                            "INSERT INTO ledger(id, token_index, enc_subject, document_id, issued_at, prev_hash, row_hash)"
                            " VALUES (?,?,?,?,?,?,?)",
                            (row_id, index, enc, document_id, issued_at, prev,
                             _ledger_hash(prev, row_id, index, enc, document_id, issued_at)))
                    return token, index, issued_at
                except sqlite3.IntegrityError:
                    continue
        raise ServiceError(503, "토큰 발급에 실패했습니다 (색인 충돌 반복).")

    def _ledger_row(self, index: str):
        with connect(self.vault_db) as con:
            return con.execute("SELECT * FROM ledger WHERE token_index=?", (index,)).fetchone()

    def _ledger_open(self, row) -> dict:
        """원장 행의 대상 정보를 복호화 (AAD 로 색인·문서·시각이 함께 인증된다)."""
        enc = bytes(row["enc_subject"])
        try:
            plain = self._aes.decrypt(enc[:12], enc[12:], _aad(row["token_index"], row["document_id"], row["issued_at"]))
        except InvalidTag:
            raise ServiceError(409, "암호문 인증에 실패했습니다 (기록 위·변조 의심).")
        return json.loads(plain.decode("utf-8"))

    def list_tokens(self) -> list:
        """발급 이력 (신원 정보 제외)."""
        with connect(self.vault_db) as con:
            rows = con.execute("SELECT id, token_index, document_id, issued_at FROM ledger ORDER BY id DESC").fetchall()
        return [{"id": r["id"], "token_ref": r["token_index"][:16], "document_id": r["document_id"],
                 "issued_at": r["issued_at"]} for r in rows]

    # ------------------------------------------------------------ /verify
    def verify_ledger(self) -> dict:
        """발급 원장 해시 체인 검증: 행을 고치거나 지우거나 끼워 넣으면 실패한다."""
        prev = GENESIS
        with connect(self.vault_db) as con:
            rows = con.execute("SELECT * FROM ledger ORDER BY id").fetchall()
        for expected_id, r in enumerate(rows, 1):
            if (r["id"] != expected_id or r["prev_hash"] != prev or r["row_hash"] != _ledger_hash(
                    prev, r["id"], r["token_index"], bytes(r["enc_subject"]), r["document_id"], r["issued_at"])):
                return {"ok": False, "entries": len(rows), "broken_at": r["id"]}
            prev = r["row_hash"]
        return {"ok": True, "entries": len(rows), "broken_at": None, "head": prev}

    def verify_audit(self) -> dict:
        prev = GENESIS
        with connect(self.app_db) as con:
            rows = con.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
        for r in rows:
            if r["prev_hash"] != prev or r["entry_hash"] != _sha256(prev, r["ts"], r["actor"], r["action"], r["detail"]):
                return {"ok": False, "entries": len(rows), "broken_at": r["id"]}
            prev = r["entry_hash"]
        return {"ok": True, "entries": len(rows), "broken_at": None, "head": prev}

    def verify(self) -> dict:
        ledger, audit = self.verify_ledger(), self.verify_audit()
        return {"ok": ledger["ok"] and audit["ok"], "ledger": ledger, "audit": audit}

    def list_audit(self, limit: int = 200) -> list:
        with connect(self.app_db) as con:
            rows = con.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]
