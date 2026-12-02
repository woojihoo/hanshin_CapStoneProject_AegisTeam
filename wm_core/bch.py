"""이진 BCH 부호 (협의 BCH, 체계적 부호화).

두 가지 부호를 제공한다.
  BCH63_24   GF(2^6), 원시다항식 x^6 + x + 1,   t = 7  -> 메시지 24비트, 부호어 63비트
             (논문 사양: 기업 문서 포렌식 마킹, 24비트 가명 토큰)
  BCH127_64  GF(2^7), 원시다항식 x^7 + x^3 + 1, t = 10 -> 메시지 64비트, 부호어 127비트
             (중고거래 사진: 사진 수백만 장을 구별해야 하므로 24비트로는 부족하다)

생성다항식은 alpha^1 ~ alpha^2t 의 최소다항식들의 최소공배수다.
복호: 신드롬 2t개 -> Berlekamp-Massey -> Chien 탐색. 정정 능력을 넘으면 BCHDecodeError.
외부 의존성 없이 비트 배열(0/1 리스트 또는 numpy 배열)로 동작한다.

모듈 수준 이름(M, N, K, T, GEN, encode, decode, token_to_bits, bits_to_token)은
이전과 같은 BCH(63,24) 인터페이스를 유지한다.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


class BCHDecodeError(Exception):
    """정정 능력을 넘는 오류."""


def _poly_mul_gf2(a: int, b: int) -> int:
    """GF(2)[x] 다항식 곱 (정수 비트 표현, bit i = x^i 계수)."""
    out = 0
    while b:
        if b & 1:
            out ^= a
        a <<= 1
        b >>= 1
    return out


def _bits_to_int(bits: Sequence[int]) -> int:
    """bits[0] 이 최고차항."""
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def _int_to_bits(v: int, n: int) -> np.ndarray:
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


class BCHCode:
    def __init__(self, m: int, prim: int, t: int, name: str = ""):
        self.m, self.t = m, t
        self.n = n = (1 << m) - 1
        self.exp = exp = [0] * (2 * n)
        self.log = log = [0] * (n + 1)
        x = 1
        for i in range(n):
            exp[i] = x
            log[x] = i
            x <<= 1
            if x & (1 << m):
                x ^= prim
        if len(set(exp[:n])) != n:
            raise ValueError("polynomial is not primitive")
        for i in range(n, 2 * n):
            exp[i] = exp[i - n]
        g, used = 1, set()
        for i in range(1, 2 * t + 1):
            mp = self._minimal_poly(i)
            if mp not in used:
                used.add(mp)
                g = _poly_mul_gf2(g, mp)
        self.gen = g
        self.k = n - (g.bit_length() - 1)
        self.name = name or f"BCH({n},{self.k})"

    # ---------------------------------------------------------------- GF(2^m)
    def _mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def _inv(self, a: int) -> int:
        return self.exp[(self.n - self.log[a]) % self.n]

    def _minimal_poly(self, i: int) -> int:
        """alpha^i 의 GF(2) 최소다항식."""
        coset, j = [], i % self.n
        while j not in coset:
            coset.append(j)
            j = (2 * j) % self.n
        poly = [1]  # GF(2^m) 계수, 저차항부터
        for c in coset:
            root = self.exp[c]
            nxt = [0] * (len(poly) + 1)
            for k, v in enumerate(poly):
                nxt[k + 1] ^= v
                nxt[k] ^= self._mul(v, root)
            poly = nxt
        assert all(v in (0, 1) for v in poly)
        return sum(v << k for k, v in enumerate(poly))

    # ---------------------------------------------------------------- encode / decode
    def encode(self, message_bits: Sequence[int]) -> np.ndarray:
        """k비트 -> n비트 체계적 부호어 (앞 k비트 = 메시지, 나머지 = 패리티)."""
        n, k = self.n, self.k
        if len(message_bits) != k:
            raise ValueError(f"message must be {k} bits")
        msg = _bits_to_int(message_bits) << (n - k)
        r, glen = msg, self.gen.bit_length()
        while r.bit_length() >= glen:
            r ^= self.gen << (r.bit_length() - glen)
        return _int_to_bits(msg | r, n)

    def _syndromes(self, bits: np.ndarray) -> list:
        """S_j = c(alpha^j), j = 1..2t. bits[i] 는 x^(n-1-i) 의 계수."""
        n, exp = self.n, self.exp
        pos = [n - 1 - i for i in np.flatnonzero(bits)]
        out = []
        for j in range(1, 2 * self.t + 1):
            s = 0
            for p in pos:
                s ^= exp[(p * j) % n]
            out.append(s)
        return out

    def decode(self, word: Sequence[int]) -> Tuple[np.ndarray, int]:
        """n비트 수신어 -> (k비트 메시지, 정정한 비트 수). 실패하면 BCHDecodeError."""
        n, k, t, mul = self.n, self.k, self.t, self._mul
        r = np.asarray(word, dtype=np.uint8).copy() & 1
        if r.shape != (n,):
            raise ValueError(f"word must be {n} bits")
        S = self._syndromes(r)
        if not any(S):
            return r[:k].copy(), 0

        # Berlekamp-Massey (오류 위치 다항식 sigma, 저차항부터)
        C, B, L, m, b = [1], [1], 0, 1, 1
        for i in range(2 * t):
            d = S[i]
            for j in range(1, L + 1):
                if j < len(C) and C[j]:
                    d ^= mul(C[j], S[i - j])
            if d == 0:
                m += 1
                continue
            Tm = C[:]
            coef = mul(d, self._inv(b))
            if len(C) < len(B) + m:
                C += [0] * (len(B) + m - len(C))
            for j, bv in enumerate(B):
                C[j + m] ^= mul(coef, bv)
            if 2 * L <= i:
                L, B, b, m = i + 1 - L, Tm, d, 1
            else:
                m += 1
        if L > t:
            raise BCHDecodeError("too many errors")

        # Chien 탐색: x^p 위치 오류 <=> sigma(alpha^-p) = 0
        errs = []
        for p in range(n):
            xinv = self.exp[(n - p) % n]
            acc, pw = 0, 1
            for c in C[: L + 1]:
                if c:
                    acc ^= mul(c, pw)
                pw = mul(pw, xinv)
            if acc == 0:
                errs.append(n - 1 - p)
        if len(errs) != L:
            raise BCHDecodeError("error locator has wrong number of roots")
        for i in errs:
            r[i] ^= 1
        if any(self._syndromes(r)):
            raise BCHDecodeError("residual syndrome")
        return r[:k].copy(), L

    # ---------------------------------------------------------------- tokens
    @property
    def token_bytes(self) -> int:
        return self.k // 8

    def token_to_bits(self, token: bytes) -> np.ndarray:
        if len(token) * 8 != self.k:
            raise ValueError(f"token must be {self.k // 8} bytes")
        return np.unpackbits(np.frombuffer(token, dtype=np.uint8))

    @staticmethod
    def bits_to_token(bits: Sequence[int]) -> bytes:
        return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


BCH63_24 = BCHCode(6, 0b1000011, 7)        # x^6 + x + 1
BCH127_64 = BCHCode(7, 0b10001001, 10)     # x^7 + x^3 + 1
assert (BCH63_24.n, BCH63_24.k) == (63, 24), "BCH(63,24) 생성다항식 차수 오류"
assert (BCH127_64.n, BCH127_64.k) == (127, 64), "BCH(127,64) 생성다항식 차수 오류"

CODES = {"bch63_24": BCH63_24, "bch127_64": BCH127_64}

# 이전 인터페이스 (BCH(63,24))
M, N, K, T = BCH63_24.m, BCH63_24.n, BCH63_24.k, BCH63_24.t
GEN = BCH63_24.gen
encode = BCH63_24.encode
decode = BCH63_24.decode
token_to_bits = BCH63_24.token_to_bits
bits_to_token = BCHCode.bits_to_token
