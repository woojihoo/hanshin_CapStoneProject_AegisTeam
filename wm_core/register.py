"""등록 원본과의 특징점 정합 (중고거래 사진용 기하 복원).

문서 촬영본은 페이지 네 변을 찾아 원근을 펴면 되지만, 도용된 사진은 앱 화면 캡처 안에 축소돼 있거나
일부만 잘려 있거나 다른 폰으로 화면을 다시 찍은 경우가 많아 경계가 없다. 플랫폼은 원본을 모두 갖고 있으므로
SIFT 특징점을 원본과 맞춰 호모그래피를 구하고, 의심 이미지를 원본 좌표·원본 크기로 되돌린다.
되돌린 이미지는 워터마크 엔진의 동기·다수결 단계에 그대로 넣는다.

SIFT 는 좌우 반전에 불변이 아니므로 반전본은 호출하는 쪽(engine.extract_with_reference)에서 따로 시도한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

DETECT_SIDE = 1024      # 원본 특징점 검출 해상도 (긴 변)
QUERY_SIDE = 3000       # 의심 이미지 특징점 검출 해상도 (재촬영본은 사진이 화면 일부만 차지하므로 크게)
RATIO = 0.8             # Lowe 비율 검사


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _detect(gray: np.ndarray, side: int, nfeatures: int):
    h, w = gray.shape
    s = min(1.0, side / max(h, w))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else gray
    kp, des = cv2.SIFT_create(nfeatures=nfeatures).detectAndCompute(small, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, des, s


@dataclass
class ReferenceFeatures:
    """원본(삽입 당시 크기)의 특징점. 등록 사진마다 한 번 계산해 재사용한다."""
    size: tuple                     # (W, H)
    pts: np.ndarray                 # 검출 해상도 좌표
    des: Optional[np.ndarray]
    scale: float                    # 검출 해상도 / 원본 해상도

    @classmethod
    def of(cls, image: np.ndarray) -> "ReferenceFeatures":
        g = _gray(image)
        pts, des, s = _detect(g, DETECT_SIDE, 3000)
        return cls(size=(g.shape[1], g.shape[0]), pts=pts, des=des, scale=s)


@dataclass
class Alignment:
    view: np.ndarray                # 원본 좌표로 되돌린 Gray(float32), 의심 이미지가 덮는 영역으로 잘라 냄
    inliers: int                    # RANSAC 인라이어 수 (시각적 일치 강도)
    matches: int                    # 비율 검사를 통과한 대응점 수
    coverage: float                 # 원본 면적 중 의심 이미지가 덮는 비율
    scale: float                    # 의심 이미지 -> 원본 배율 추정
    homography: np.ndarray = field(repr=False, default=None)
    flipped: bool = False


def align(query: np.ndarray, ref: ReferenceFeatures, min_inliers: int = 15) -> Optional[Alignment]:
    """의심 이미지(query)를 원본 좌표로 정합. 대응이 부족하거나 변환이 비정상이면 None."""
    if ref.des is None or len(ref.pts) < min_inliers:
        return None
    qg = _gray(query)
    qpts, qdes, qs = _detect(qg, QUERY_SIDE, 10000)
    if qdes is None or len(qpts) < min_inliers:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(qdes, ref.des, k=2)
    good = [m for m, *rest in knn if rest and m.distance < RATIO * rest[0].distance]
    if len(good) < min_inliers:
        return None
    src = qpts[[m.queryIdx for m in good]]
    dst = ref.pts[[m.trainIdx for m in good]]
    Hs, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=4000, confidence=0.999)
    if Hs is None or mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < min_inliers:
        return None

    # 전체 해상도 변환: query(full) -> query(small) -> ref(small) -> ref(full)
    Sq = np.diag([qs, qs, 1.0])
    Sr_inv = np.diag([1.0 / ref.scale, 1.0 / ref.scale, 1.0])
    H = Sr_inv @ Hs @ Sq
    A = H[:2, :2] / H[2, 2]
    det = float(np.linalg.det(A))
    if det <= 0:                     # 반전 변환은 받지 않는다 (반전본은 따로 시도)
        return None
    scale = float(np.sqrt(det))      # query 1px 이 원본 몇 px 인지
    if not 0.1 < scale < 10:
        return None

    src_img = qg.astype(np.float32)
    if scale < 0.8:                  # 크게 줄일 때는 먼저 영역 평균으로 줄여 앨리어싱을 막는다
        src_img = cv2.resize(src_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        H = H @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
    W, Hh = ref.size
    view = cv2.warpPerspective(src_img, H, (W, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpPerspective(np.ones(src_img.shape, np.uint8), H, (W, Hh), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    coverage = float(valid.mean())
    ys, xs = np.nonzero(valid)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    view = view[y0:y1, x0:x1]
    return Alignment(view=view, inliers=inliers, matches=len(good), coverage=coverage, scale=scale, homography=H)
