"""모의 공격 테스트 및 복원율 평가.

사용법 (프로젝트 루트에서):
    python eval/run_eval.py --n 20 --strengths 0.8 1.0 1.2     # 중고거래 사진 (64비트, BCH(127,64))
결과: eval/results/report_marketplace.md, results_marketplace.csv

실제 서비스와 같은 순서로 추출한다:
  블라인드 추출(그대로·좌우 반전·등록 크기 리사이즈) -> 실패하면 등록 원본과 특징점 정합 후 추출.

주의: app_screenshot·screen_shoot 은 앱 캡처·재촬영을 근사한 시뮬레이션이다. 실제 촬영 검증은
scripts/cli.py 로 게시본을 만들어 직접 캡처·촬영한 사진을 extract 해서 별도로 기록한다.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wm_core import ReferenceFeatures, WatermarkEngine, WMConfig  # noqa: E402
from wm_core import attacks as A  # noqa: E402
from wm_core import metrics as M  # noqa: E402
from wm_core import synth  # noqa: E402

PHOTO = (1080, 1080)

# 중고거래 사진 도용 시나리오 (이름, 공격 함수(img, i) -> image)
MARKET_ATTACKS = [
    ("원본 그대로", lambda im, i: im),
    ("JPEG 품질 60", lambda im, i: A.jpeg(im, 60)),
    ("크롭 25% + JPEG 70", lambda im, i: A.jpeg(A.crop(im, 0.25, i), 70)),
    ("리사이즈 60% + JPEG 80", lambda im, i: A.jpeg(A.resize(im, 0.6), 80)),
    ("좌우 반전 + JPEG 80", lambda im, i: A.jpeg(A.mirror(im), 80)),
    ("앱 필터(채도·색온도·감마) + JPEG 80", lambda im, i: A.jpeg(A.color_filter(im), 80)),
    ("글자·스티커 덧붙임 + JPEG 80", lambda im, i: A.jpeg(A.text_overlay(im, i), 80)),
    ("앱 화면 캡처", lambda im, i: A.app_screenshot(im, seed=i)),
    ("앱 화면 캡처 (사진 일부 50%만 보임)", lambda im, i: A.app_screenshot(im, seed=i, crop_frac=0.5)),
    ("반전 사진의 앱 화면 캡처", lambda im, i: A.app_screenshot(A.mirror(im), seed=i)),
    ("앱 화면을 다른 폰으로 재촬영 (보통)", lambda im, i: A.screen_shoot(A.app_screenshot(im, seed=i), seed=i, level=1.0)[0]),
]


def market_extract(eng: WatermarkEngine, img, ref: ReferenceFeatures):
    res = eng.extract(img, page_sizes=[PHOTO], flip=True, detect_pages=False)
    if res.ok:
        return res, "blind"
    res, _ = eng.extract_with_reference(img, ref)
    return res, "reference"


def main_marketplace(args) -> None:
    rows, invis, falsepos = [], [], []
    t0 = time.time()
    for s in args.strengths:
        eng = WatermarkEngine(b"evaluation-key-evaluation-key-00", WMConfig.marketplace())
        stats = {name: {"ok": 0, "wrong": 0, "ref": 0, "bers": []} for name, _ in MARKET_ATTACKS}
        ps, ss = [], []
        for i in range(args.n):
            token = os.urandom(eng.token_bytes)
            host = synth.product_photo(i)
            ref = ReferenceFeatures.of(host)
            marked = eng.embed(host, token, strength=s)
            ps.append(M.psnr(host, marked))
            ss.append(M.ssim(host, marked))
            for name, fn in MARKET_ATTACKS:
                res, path = market_extract(eng, fn(marked, i), ref)
                st = stats[name]
                good = res.ok and res.token == token
                st["ok"] += int(good)
                st["wrong"] += int(res.ok and res.token != token)
                if good:
                    st["ref"] += int(path == "reference")
                    st["bers"].append(res.ber)
        fp = 0
        for i in range(args.n):  # 워터마크 없는 사진(원본과 정합까지 해도)에서의 오검출
            host = synth.product_photo(7000 + i)
            fp += int(market_extract(eng, A.jpeg(host, 80), ReferenceFeatures.of(host))[0].ok)
            fp += int(market_extract(eng, A.app_screenshot(host, seed=i), ReferenceFeatures.of(host))[0].ok)
        falsepos.append((s, fp, 2 * args.n))
        invis.append((s, float(np.mean(ps)), float(np.mean(ss))))
        for name, _ in MARKET_ATTACKS:
            st = stats[name]
            rows.append({"strength": s, "attack": name, "n": args.n, "recovered": st["ok"], "via_reference": st["ref"],
                         "wrong_token": st["wrong"], "recovery_rate": round(st["ok"] / args.n, 3),
                         "mean_ber": round(float(np.mean(st["bers"])), 4) if st["bers"] else ""})
        print(f"strength {s}: done ({time.time() - t0:.0f}s)", flush=True)

    with open(args.out / "results_marketplace.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = ["# 모의 공격 평가 결과 — 중고거래 사진 도용 (marketplace 프로파일)", "",
          f"- 조건당 사진 수: {args.n} (합성 상품 사진 {PHOTO[0]}x{PHOTO[1]})",
          "- 사양: 사진별 64비트 토큰 → BCH(127,64) (10비트 정정), DWT LL 8×8 DCT 계수 쌍 대소 삽입, 208px 타일 반복 후 다수결",
          "- 추출 순서: 블라인드(그대로·좌우 반전·등록 크기 리사이즈) → 실패 시 등록 원본과 SIFT 특징점 정합 후 추출",
          "- 괄호: 평균 BER / 원본 정합 경로로 복원한 수",
          "- 앱 화면 캡처·재촬영은 **합성 시뮬레이션**이며, 합성 사진은 실제 상품 사진보다 특징점이 적어 정합에 불리함", "",
          "## 비가시성", "", "| 강도 배율 | 사진 PSNR(dB) | 사진 SSIM |", "|---|---|---|"]
    md += [f"| {s} | {a:.1f} | {b:.3f} |" for s, a, b in invis]
    md += ["", "## 토큰 복원율", "", "| 공격 | " + " | ".join(f"강도 {s}" for s in args.strengths) + " |",
           "|---|" + "---|" * len(args.strengths)]
    for name, _ in MARKET_ATTACKS:
        cells = [f"{r['recovered']}/{r['n']}" + (f" ({r['mean_ber'] * 100:.1f}% / 정합 {r['via_reference']})"
                                                 if r["mean_ber"] != "" else "")
                 for r in rows if r["attack"] == name]
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["", "## 오검출", "",
           f"- BCH 복호는 됐지만 삽입한 것과 다른 토큰이 나온 횟수(전체 조건 합): {sum(r['wrong_token'] for r in rows)}",
           "- 워터마크 없는 사진(JPEG, 앱 캡처 — 원본 정합까지 수행)에서 토큰이 검출된 횟수: "
           + ", ".join(f"강도 {s}: {fp}/{n}" for s, fp, n in falsepos), ""]
    (args.out / "report_marketplace.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="조건당 시험 사진 수")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.8, 1.0, 1.2], help="강도 배율 (1.0 = 기본)")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    main_marketplace(args)


if __name__ == "__main__":
    main()
