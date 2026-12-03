"use strict";
const $ = (s) => document.querySelector(s);

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v); else el.setAttribute(k, v);
  }
  for (const kid of kids) el.append(kid instanceof Node ? kid : document.createTextNode(kid ?? ""));
  return el;
}

let toastTimer;
function toast(msg, isErr) {
  const t = $("#toast");
  t.textContent = msg; t.className = isErr ? "err" : "";
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add("hidden"), 4500);
}

const keyInput = $("#apiKey");
keyInput.value = sessionStorage.getItem("apiKey") || "";
keyInput.addEventListener("change", () => { sessionStorage.setItem("apiKey", keyInput.value); refresh(); });

async function api(path, opts = {}) {
  const res = await fetch(path, { ...opts, headers: { "X-API-Key": keyInput.value, ...(opts.headers || {}) } });
  if (!res.ok) {
    let msg = res.status + " 오류";
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (e) { /* 본문 없음 */ }
    throw new Error(msg);
  }
  return res;
}
const getJSON = (p) => api(p).then((r) => r.json());
const postJSON = (p, body) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

async function busy(form, fn) {
  const btn = form.querySelector("button[type=submit]");
  btn.disabled = true;
  try { await fn(); } catch (e) { toast(e.message, true); } finally { btn.disabled = false; }
}
const fmtTime = (s) => (s || "").replace("T", " ").replace("+00:00", "");
function fillTable(sel, rows) { const tb = $(sel + " tbody"); tb.replaceChildren(...rows); }

/* ---------- 탭 ---------- */
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
  for (const t of ["listings", "trace", "audit"]) $("#tab-" + t).classList.toggle("hidden", t !== b.dataset.tab);
  refresh();
}));

/* ---------- 판매글 등록 ---------- */
const thumbCache = new Map();  // 사진 ID -> object URL (API 키 헤더가 필요해 img src 로 직접 못 부른다)
async function thumb(photoId) {
  if (!thumbCache.has(photoId)) {
    thumbCache.set(photoId, api(`/api/photos/${photoId}/marked`).then((r) => r.blob()).then((b) => URL.createObjectURL(b)));
  }
  return thumbCache.get(photoId);
}
function findingText(f) {
  const where = `${f.listing_no} #${f.photo_seq}`;
  const who = f.same_seller ? "같은 판매자" : "다른 판매자";
  return f.type === "watermark" ? `워터마크 검출: ${where} (${who})` : `유사 사진: ${where}, pHash 거리 ${f.phash_distance} (${who})`;
}
function precheckPill(pc) {
  if (!pc || !pc.findings.length) return h("span", { class: "pill ok" }, "이상 없음");
  return h("span", { class: "pill " + (pc.suspected ? "bad" : "warn") },
    pc.suspected ? "도용 의심" : "본인 사진 재사용");
}
function photoCell(p) {
  const img = h("img", { class: "thumb", alt: `사진 ${p.seq}` });
  thumb(p.id).then((u) => { img.src = u; }).catch(() => {});
  const dl = h("a", { href: "#", onclick: async (ev) => {
    ev.preventDefault();
    const a = h("a", { href: await thumb(p.id), download: `${p.id}_wm.png` }); document.body.append(a); a.click(); a.remove();
  } }, "게시본 받기");
  const box = h("div", { class: "photo" }, img, h("div", null, h("code", null, p.token_ref)), precheckPill(p.precheck), dl);
  if (p.precheck && p.precheck.findings.length) box.append(h("div", { class: "muted" }, p.precheck.findings.map(findingText).join(" / ")));
  return box;
}
async function loadListings() {
  const list = await getJSON("/api/listings");
  $("#listingEmpty").classList.toggle("hidden", list.length > 0);
  fillTable("#listingTable", list.map((l) => h("tr", null,
    h("td", null, l.title, h("div", { class: "muted" }, l.listing_no)),
    h("td", null, h("code", null, l.seller_ref)),
    h("td", null, h("div", { class: "photos" }, ...l.photos.map(photoCell))),
    h("td", null, fmtTime(l.created_at)))));
}
$("#listingForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  busy(ev.target, async () => {
    const r = await (await api("/api/listings", { method: "POST", body: new FormData(ev.target) })).json();
    const flagged = r.photos.filter((p) => p.precheck.suspected);
    $("#registerResult").replaceChildren(h("p", { class: flagged.length ? "warnline" : "muted" },
      `${r.listing_no} 등록 · 사진 ${r.photos.length}장에 토큰 발급` + (flagged.length ? ` · 도용 의심 사진 ${flagged.length}장 (${flagged.map((p) => "#" + p.seq).join(", ")})` : "")));
    toast("판매글을 등록했습니다."); ev.target.reset(); await loadListings();
  });
});

/* ---------- 도용 신고 분석 ---------- */
let lastTrace = null;
$("#traceFile").addEventListener("change", (ev) => {
  const f = ev.target.files[0], pv = $("#tracePreview");
  if (!f) { pv.classList.add("hidden"); return; }
  pv.src = URL.createObjectURL(f); pv.classList.remove("hidden");
});

const VERDICT_CLASS = { stolen: "bad", tampered: "bad", own_photo: "ok", origin_found: "ok", similar_only: "warn", no_evidence: "" };
const STATUS_CLASS = { identified: "ok", undecidable: "warn", unissued: "warn", tampered: "bad" };
const PATH_LABEL = { blind: "블라인드 추출", reference: "원본 특징점 정합" };
const STEP = (v) => (v === null || v === undefined ? "—" : v ? "예" : "아니오");
function showResult(t) {
  lastTrace = t;
  const d = t.detail, st = d.steps || {};
  const rows = [["도용 판정", h("span", { class: "pill " + (VERDICT_CLASS[t.verdict] || "") }, t.verdict_label)],
    ["포렌식 판정", h("span", { class: "pill " + (STATUS_CLASS[t.status] || "") }, t.status_label)],
    ["① BCH 복호 성공", STEP(st.bch_decoded)], ["② 발급 토큰", STEP(st.issued)], ["③ 해시 체인 무결", STEP(st.chain_intact)]];
  if (t.original) {
    rows.push(["원본 판매글", `${t.original.title} (${t.original.listing_no}) · 사진 #${t.original.photo_seq}`]);
    if (t.original.precheck && t.original.precheck.suspected) {
      rows.push(["주의", h("span", { class: "warnline" }, "이 원본 사진은 등록 때 도용 의심으로 표시됐습니다: " + t.original.precheck.findings.map(findingText).join(" / "))]);
    }
  }
  if (t.token_ref) rows.push(["토큰 참조(HMAC 색인)", h("code", null, t.token_ref)], ["발급 시각", fmtTime(t.issued_at)]);
  if (t.reported.listing_no || t.reported.same_seller !== null) {
    rows.push(["신고 판매글", `${t.reported.listing_no || "(번호 없음)"}${t.reported.registered ? " · 등록된 판매글" : ""}`],
      ["원 판매자와 같은가", STEP(t.reported.same_seller)]);
  }
  if (t.visual) {
    rows.push(["시각 정합", `${t.visual.listing_no} #${t.visual.photo_seq} · 인라이어 ${t.visual.inliers} · 원본 면적 ${(t.visual.coverage * 100).toFixed(0)}% · 배율 ${t.visual.scale}${t.visual.flipped ? " · 좌우 반전" : ""}`]);
  }
  if (t.original && t.original.phash_distance !== null && t.original.phash_distance !== undefined) rows.push(["pHash 거리", `${t.original.phash_distance} / 64`]);
  rows.push(["추출 경로", `${PATH_LABEL[d.path] || d.path} (정합 시도 ${d.candidates_checked}장)`],
    ["다수결 반복 수", String(d.repetitions)], ["BCH 정정 비트", `${d.bch_corrected_bits} / ${d.bch_capacity}`],
    ["개별 판정 BER", st.bch_decoded ? (d.ber * 100).toFixed(1) + " %" : "-"],
    ["동기 점수", `${d.sync_score} (잠긴 영역 ${d.regions_locked})`], ["기하 가설", h("code", null, d.view || "-")]);
  const dl = h("dl");
  rows.forEach(([k, v]) => dl.append(h("dt", null, k), h("dd", null, v)));
  $("#resultBody").replaceChildren(dl); $("#revealBody").replaceChildren();
  $("#revealForm").classList.toggle("hidden", t.status !== "identified");
  $("#resultCard").classList.remove("hidden");
}
$("#traceForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  busy(ev.target, async () => {
    const fd = new FormData();
    fd.append("file", $("#traceFile").files[0]);
    fd.append("reported_listing_no", $("#reportedListing").value);
    fd.append("reported_seller_id", $("#reportedSeller").value);
    fd.append("deep", $("#deep").checked ? "true" : "false");
    showResult(await (await api("/api/trace", { method: "POST", body: fd })).json());
    await loadTraces();
  });
});
$("#revealForm").addEventListener("submit", (ev) => {
  ev.preventDefault();
  busy(ev.target, async () => {
    const r = await (await postJSON(`/api/traces/${lastTrace.trace_id}/reveal`, { reason: $("#reason").value })).json();
    const names = { seller_id: "원 판매자 ID", listing_no: "판매글 번호", photo_seq: "사진 순서" };
    const dl = h("dl");
    for (const [k, v] of Object.entries(r.subject)) dl.append(h("dt", null, names[k] || k), h("dd", null, String(v)));
    $("#revealBody").replaceChildren(h("h2", null, "열람된 원 판매자 정보"), dl);
    $("#reason").value = "";
  });
});
async function loadTraces() {
  const list = await getJSON("/api/traces");
  fillTable("#traceTable", list.map((t) => h("tr", null,
    h("td", null, fmtTime(t.created_at)),
    h("td", null, h("span", { class: "pill " + (VERDICT_CLASS[t.verdict] || "") }, t.verdict_label)),
    h("td", null, t.detail.original ? `${t.detail.original.listing_no} #${t.detail.original.photo_seq}` : "-"),
    h("td", null, t.reported_listing_no || "-"),
    h("td", null, PATH_LABEL[t.detail.path] || t.detail.path || "-"),
    h("td", null, h("code", null, t.token_ref || "-")))));
}

/* ---------- 감사 로그 ---------- */
async function loadAudit() {
  const list = await getJSON("/api/audit");
  fillTable("#auditTable", list.map((a) => h("tr", null, h("td", null, String(a.id)), h("td", null, fmtTime(a.ts)), h("td", null, a.actor),
    h("td", null, h("code", null, a.action)), h("td", { class: "mono" }, JSON.stringify(a.detail)))));
}
$("#verifyBtn").addEventListener("click", async () => {
  try {
    const v = await getJSON("/api/verify"), out = $("#verifyOut");
    out.textContent = v.ok ? `무결성 확인 (발급 원장 ${v.ledger.entries}건 · 감사 로그 ${v.audit.entries}건)`
      : `위·변조 의심: ${v.ledger.ok ? "" : "발급 원장 #" + v.ledger.broken_at + " "}${v.audit.ok ? "" : "감사 로그 #" + v.audit.broken_at}`;
    out.className = "pill " + (v.ok ? "ok" : "bad");
  } catch (e) { toast(e.message, true); }
});

/* ---------- 초기화 ---------- */
async function refresh() {
  if (!keyInput.value) { toast("오른쪽 위에 관리자 API 키를 입력하세요."); return; }
  const tab = document.querySelector("nav button.active").dataset.tab;
  try { await ({ listings: loadListings, trace: loadTraces, audit: loadAudit })[tab](); } catch (e) { toast(e.message, true); }
}
fetch("/api/health").then((r) => r.json()).then((j) => {
  const el = $("#health");
  el.textContent = `서버 정상 · ${j.code} (${j.token_bits}비트)`; el.className = "pill ok";
}).catch(() => { $("#health").textContent = "서버 연결 실패"; $("#health").className = "pill bad"; });
refresh();
