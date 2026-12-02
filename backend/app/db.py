"""SQLite 스키마.

기업 문서 시나리오 (data/)
app.db   : 문서, 역추적 기록, 운영 감사 로그(해시 체인)
vault.db : 발급 원장 — 토큰 HMAC 색인 + AES-GCM 으로 암호화한 사용자 ID. 각 행은 직전 행의
           SHA-256 해시와 연결돼 있어 한 행이라도 고치면 검증이 실패한다. (업무 DB 와 파일 분리)

중고거래 사진 도용 시나리오 (data/market/)
app.db   : 판매글, 사진(pHash·등록 전 검사 결과), 도용 신고 분석 기록, 감사 로그(해시 체인)
vault.db : 위와 같은 발급 원장. document_id 열에 사진 ID, 암호문에 판매자 ID·판매글 번호가 들어간다.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

APP_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    scenario TEXT NOT NULL,          -- 'document'(기업 문서) | 'c2c'(중고거래 사진)
    filename TEXT NOT NULL,
    kind TEXT NOT NULL,              -- 'pdf' | 'image'
    doc_type TEXT NOT NULL DEFAULT 'image',  -- PDF 유형: text | scan | slide (이미지는 image)
    sha256 TEXT NOT NULL,
    page_sizes TEXT NOT NULL,        -- JSON [[W,H], ...] (워터마크 삽입 해상도)
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,            -- identified | undecidable | unissued | tampered
    token_index TEXT,
    document_id TEXT,
    detail TEXT NOT NULL,            -- JSON
    image_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL,            -- JSON
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);
"""

MARKET_SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    id TEXT PRIMARY KEY,
    listing_no TEXT NOT NULL UNIQUE, -- 플랫폼 판매글 번호 (공개 정보)
    title TEXT NOT NULL,
    seller_ref TEXT NOT NULL,        -- HMAC-SHA256(판매자 ID): 판매자 원문은 발급 원장에만 암호화 보관
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS photos (
    id TEXT PRIMARY KEY,
    listing_id TEXT NOT NULL,
    seq INTEGER NOT NULL,            -- 판매글 안에서의 사진 순서 (1부터)
    filename TEXT NOT NULL,
    width INTEGER NOT NULL,          -- 워터마크 삽입 해상도 (긴 변 WM_MAX_SIDE 이하로 정규화)
    height INTEGER NOT NULL,
    sha256 TEXT NOT NULL,            -- 정규화한 원본
    marked_sha256 TEXT NOT NULL,     -- 게시용 워터마크 사본
    phash TEXT NOT NULL,             -- 64비트 지각 해시 (hex)
    token_ref TEXT NOT NULL,         -- 토큰 HMAC 색인 앞 16자 (표시용)
    precheck TEXT NOT NULL,          -- JSON: 등록 전 도용 검사 결과
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,            -- identified | undecidable | unissued | tampered (포렌식 판정)
    verdict TEXT NOT NULL,           -- stolen | own_photo | origin_found | similar_only | no_evidence | tampered
    token_index TEXT,
    photo_id TEXT,                   -- 워터마크 또는 시각 정합으로 찾은 원본 사진
    reported_listing_no TEXT,
    reported_seller_ref TEXT,
    detail TEXT NOT NULL,            -- JSON
    image_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL,            -- JSON
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);
"""

VAULT_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_index TEXT NOT NULL UNIQUE, -- HMAC-SHA256(토큰): 토큰 원문은 저장하지 않는다
    enc_subject BLOB NOT NULL,        -- AES-256-GCM(nonce 12B || 암호문+태그), AAD = 색인|문서|시각
    document_id TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    row_hash TEXT NOT NULL            -- SHA-256(prev_hash, 이 행의 모든 값)
);
"""


def init_db(path: Path, schema: str) -> None:
    with connect(path) as con:
        con.executescript(schema)


@contextmanager
def connect(path: Path):
    con = sqlite3.connect(str(path), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()
