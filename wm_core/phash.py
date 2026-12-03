"""지각 해시(pHash) — 사진 단위 근접 중복 검색과 보조 증거.

워터마크는 강한 필터·재압축·작은 조각에서 지워질 수 있다. pHash 는 사진 전체의 저주파 모양만 보므로
워터마크가 사라져도 "등록된 어느 사진과 거의 같다"는 근거를 남기고, 역추적 때 특징점 정합을 시도할
후보 사진의 순서를 정하는 데 쓴다. (크롭·화면 캡처처럼 구도가 바뀐 사본은 pHash 가 크게 달라지므로
그런 경우는 register.align 의 특징점 정합이 판단한다.)

64비트: Gray 32x32 축소 -> 2D DCT -> 좌상단 8x8 저주파 -> 중앙값(DC 제외)보다 크면 1.
"""
from __future__ import annotations

import cv2
import numpy as np

DUPLICATE_DISTANCE = 10   # 해밍 거리 이하면 같은 사진(재압축·리사이즈·약한 보정)으로 본다


def phash(image: np.ndarray) -> int:
    g = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].reshape(-1)
    med = np.median(low[1:])
    bits = (low > med).astype(np.uint8)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def phash_hex(image: np.ndarray) -> str:
    return f"{phash(image):016x}"


def distance(a, b) -> int:
    a = int(a, 16) if isinstance(a, str) else int(a)
    b = int(b, 16) if isinstance(b, str) else int(b)
    return bin(a ^ b).count("1")


def phash_pair(image: np.ndarray) -> tuple:
    """(원본, 좌우 반전본) 해시. 반전해 올린 도용 사진도 같은 사진으로 찾기 위함."""
    return phash(image), phash(cv2.flip(image, 1))
