"""Reference model of Ztt for the tests: exact arithmetic with fractions,
written from the specification independently of riscv/ztt_*.cc."""

from decimal import Decimal, getcontext
from fractions import Fraction as Fr
from math import isqrt

NX, UF, OF, DZ, NV = 1, 2, 4, 8, 16
RNE, RTZ, RDN, RUP, RMM, ROD, DYN = 0, 1, 2, 3, 4, 5, 7
I_RNU, I_RNE, I_RDN, I_ROD, I_RMM, I_RTZ, I_RUP = range(7)


class TypeInfo:
    def __init__(self, code, name, fp, signed, w, E=0, M=0, bias=0, kind="", cnan=0):
        self.code, self.name, self.fp, self.signed, self.w = code, name, fp, signed, w
        self.E, self.M, self.bias, self.kind, self.cnan = E, M, bias, kind, cnan


TYPES = {}
for code, name, signed, w in [(0, "int2", 1, 2), (1, "uint2", 0, 2), (2, "int4", 1, 4), (3, "uint4", 0, 4),
                              (4, "int8", 1, 8), (5, "uint8", 0, 8), (6, "int16", 1, 16), (7, "uint16", 0, 16),
                              (8, "int32", 1, 32), (9, "uint32", 0, 32), (10, "int64", 1, 64), (11, "uint64", 0, 64)]:
    TYPES[code] = TypeInfo(code, name, False, bool(signed), w)
for args in [(0x10, "e2m1", 4, 2, 1, 1, "none", 0), (0x11, "e2m3", 8, 2, 3, 1, "none", 0),
             (0x12, "e3m2", 8, 3, 2, 3, "none", 0), (0x13, "e4m3", 8, 4, 3, 7, "e4m3", 0x7f),
             (0x14, "e5m2", 8, 5, 2, 15, "ieee", 0x7f), (0x15, "e8m0", 8, 8, 0, 127, "e8m0", 0xff),
             (0x18, "fp16", 16, 5, 10, 15, "ieee", 0x7e00), (0x19, "bf16", 16, 8, 7, 127, "ieee", 0x7fc0),
             (0x1b, "tf32", 32, 8, 10, 127, "ieee", 0x7fc00000), (0x1c, "fp32", 32, 8, 23, 127, "ieee", 0x7fc00000),
             (0x1d, "fp64", 64, 11, 52, 1023, "ieee", 0x7ff8000000000000)]:
    code, name, w, E, M, bias, kind, cnan = args
    TYPES[code] = TypeInfo(code, name, True, code != 0x15, w, E, M, bias, kind, cnan)
T = {t.name: t.code for t in TYPES.values()}


def ti(t):
    return TYPES[t]


def mask(w):
    return (1 << w) - 1


def int_type(w, signed):
    return T[("int" if signed else "uint") + str(w)]


# Values: ("z", neg) zero, ("n", Fraction) nonzero, ("i", neg) infinity,
# ("q",) quiet NaN, ("s",) signaling NaN.

def ival(t, bits):
    i = ti(t)
    bits &= mask(i.w)
    if i.signed and bits >> (i.w - 1):
        bits -= 1 << i.w
    return bits


def decode(t, bits):
    i = ti(t)
    if not i.fp:
        v = ival(t, bits)
        return ("z", False) if v == 0 else ("n", Fr(v))
    if i.kind == "e8m0":
        e = bits & 0xff
        return ("q",) if e == 0xff else ("n", Fr(2) ** (e - 127))
    E, M = i.E, i.M
    if t == T["tf32"]:
        bits &= 0xffffe000
        M = 23
    neg = bool((bits >> (E + M)) & 1)
    ef, mf = (bits >> M) & mask(E), bits & mask(M)
    if i.kind == "ieee" and ef == mask(E):
        if mf == 0:
            return ("i", neg)
        if t == T["e5m2"] or (mf >> (M - 1)) & 1:
            return ("q",)
        return ("s",)
    if i.kind == "e4m3" and ef == mask(E) and mf == mask(M):
        return ("q",)
    if ef == 0 and mf == 0:
        return ("z", neg)
    if ef == 0:
        q = Fr(mf) * Fr(2) ** (1 - i.bias - M)
    else:
        q = Fr(mf | (1 << M)) * Fr(2) ** (ef - i.bias - M)
    return ("n", -q if neg else q)


def flog2(q):
    n, d = q.numerator, q.denominator
    L = n.bit_length() - d.bit_length()
    if (n << -L if L < 0 else n) < (d if L < 0 else d << L):
        L -= 1
    return L


def round_int(x, rm, neg):
    """Rounds x >= 0 to an integer with an FP rounding mode; neg is the sign of
    the real value. Returns (integer, inexact)."""
    f = x.numerator // x.denominator
    r = x - f
    if r == 0:
        return f, False
    half = Fr(1, 2)
    if rm == ROD:
        return f | 1, True
    up = {RNE: r > half or (r == half and f % 2 == 1), RTZ: False, RDN: neg, RUP: not neg, RMM: r >= half}[rm]
    return f + up, True


def fmt_params(t):
    i = ti(t)
    emin = 1 - i.bias
    if i.kind == "ieee":
        emax, maxmf = mask(i.E) - 1 - i.bias, mask(i.M)
    elif i.kind == "e4m3":
        emax, maxmf = mask(i.E) - i.bias, mask(i.M) - 1
    else:
        emax, maxmf = mask(i.E) - i.bias, mask(i.M)
    return emin, emax, maxmf


def pack(t, neg, ef, mf):
    i = ti(t)
    return (int(neg) << (i.E + i.M)) | (ef << i.M) | mf


def max_bits(t, neg):
    if t == T["e8m0"]:
        return 0xfe
    emin, emax, maxmf = fmt_params(t)
    return pack(t, neg, emax + ti(t).bias, maxmf)


def encode_e8m0(v, rm, sat):
    if v[0] in "qsz" or (v[0] == "n" and v[1] < 0) or (v[0] == "i" and v[1]):
        return 0xff, NV
    if v[0] == "i":
        return (0xfe if sat else 0xff), 0
    q = v[1]
    L = flog2(q)
    fl = 0
    r = L
    if q != Fr(2) ** L:
        frac = q / Fr(2) ** L - 1          # in (0, 1)
        down_even = (L + 127) % 2 == 0
        if rm == RNE:
            r = L + 1 if frac > Fr(1, 2) else L if frac < Fr(1, 2) else (L if down_even else L + 1)
        elif rm == RMM:
            r = L + 1 if frac >= Fr(1, 2) else L
        elif rm in (RTZ, RDN):
            r = L
        elif rm == RUP:
            r = L + 1
        else:
            r = L + 1 if down_even else L
        fl |= NX
    if r > 127:
        to_inf = rm in (RNE, RMM, RUP)
        return (0xff if to_inf and not sat else 0xfe), fl | OF | NX
    if r < -127:
        return 0, fl | UF | NX
    return r + 127, fl


def encode(t, v, rm, sat):
    """Rounds a value to an FP datatype; returns (bits, flags)."""
    if t == T["e8m0"]:
        return encode_e8m0(v, rm, sat)
    i = ti(t)
    always = i.kind == "none"
    if v[0] in "qs":
        if always:
            return max_bits(t, False), NV
        return i.cnan, (NV if v[0] == "s" else 0)
    if v[0] == "z":
        return pack(t, v[1], 0, 0), 0
    if v[0] == "i":
        if sat or always:
            return max_bits(t, v[1]), 0
        return (pack(t, v[1], mask(i.E), 0) if i.kind == "ieee" else i.cnan), 0
    q = v[1]
    neg, a = q < 0, abs(q)
    M = i.M
    emin, emax, maxmf = fmt_params(t)
    L = flog2(a)
    tiny = False
    if L < emin:
        nu, _ = round_int(a / Fr(2) ** (L - M), rm, neg)
        tiny = (L + (1 if nu >> (M + 1) else 0)) < emin
    e = max(L, emin) - M
    n, inexact = round_int(a / Fr(2) ** e, rm, neg)
    if n >> (M + 1):
        n >>= 1
        e += 1
    fl = (NX | (UF if tiny else 0)) if inexact else 0
    if n == 0:
        return pack(t, neg, 0, 0), fl
    if n < (1 << M):
        return pack(t, neg, 0, n), fl
    rexp, mf = e + M, n - (1 << M)
    if rexp > emax or (rexp == emax and mf > maxmf):
        fl |= OF | NX
        to_inf = rm in (RNE, RMM) or (rm == RDN and neg) or (rm == RUP and not neg)
        if not to_inf or sat or always:
            return max_bits(t, neg), fl
        return (pack(t, neg, mask(i.E), 0) if i.kind == "ieee" else i.cnan), fl
    return pack(t, neg, rexp + i.bias, mf), fl


def int_range(t):
    i = ti(t)
    return (-(1 << (i.w - 1)), (1 << (i.w - 1)) - 1) if i.signed else (0, mask(i.w))


def int_fit(t, v, sat):
    lo, hi = int_range(t)
    if sat:
        v = min(max(v, lo), hi)
    return v & mask(ti(t).w)


def to_int(t, v, rm):
    lo, hi = int_range(t)
    m = mask(ti(t).w)
    if v[0] in "qs":
        return hi & m, NV
    if v[0] == "i":
        return (lo if v[1] else hi) & m, NV
    if v[0] == "z":
        return 0, 0
    q = v[1]
    n, inexact = round_int(abs(q), rm, q < 0)
    n = -n if q < 0 else n
    if n > hi or n < lo:
        return (hi if n > hi else lo) & m, NV
    return n & m, (NX if inexact else 0)


def round_shift(v, sh, irm):
    if sh == 0:
        return v
    q = v >> sh
    rem = v - (q << sh)
    if rem == 0:
        return q
    half = 1 << (sh - 1)
    return {I_RNU: q + (rem >= half), I_RNE: q + (rem > half or (rem == half and q & 1)),
            I_RDN: q, I_ROD: q | 1, I_RMM: q + (rem > half or (rem == half and v >= 0)),
            I_RTZ: q + (v < 0), I_RUP: q + 1}[irm]


def convert(td, t1, bits, rm, sat):
    if not ti(t1).fp and not ti(td).fp:
        return int_fit(td, ival(t1, bits), sat), 0
    v = decode(t1, bits)
    if not ti(td).fp:
        return to_int(td, v, rm)
    return encode(td, v, rm, sat)


# ---- exact IEEE arithmetic on values

def num(v):
    return Fr(0) if v[0] == "z" else v[1]


def is_neg(v):
    return v[1] if v[0] in "zi" else (v[1] < 0)


def v_add(x, y, rm):
    if x[0] in "qs" or y[0] in "qs":
        return ("q",), (NV if "s" in (x[0], y[0]) else 0)
    if x[0] == "i" or y[0] == "i":
        if x[0] == "i" and y[0] == "i" and x[1] != y[1]:
            return ("q",), NV
        return (x if x[0] == "i" else y), 0
    s = num(x) + num(y)
    if s == 0:
        if x[0] == "z" and y[0] == "z" and x[1] == y[1]:
            return ("z", x[1]), 0
        return ("z", rm == RDN), 0
    return ("n", s), 0


def v_neg(v):
    if v[0] in "zi":
        return (v[0], not v[1])
    if v[0] == "n":
        return ("n", -v[1])
    return v


def v_mul(x, y):
    if x[0] in "qs" or y[0] in "qs":
        return ("q",), (NV if "s" in (x[0], y[0]) else 0)
    neg = is_neg(x) != is_neg(y)
    if x[0] == "i" or y[0] == "i":
        if x[0] == "z" or y[0] == "z":
            return ("q",), NV
        return ("i", neg), 0
    if x[0] == "z" or y[0] == "z":
        return ("z", neg), 0
    return ("n", x[1] * y[1]), 0


def v_cmp(x, y):
    a, b = num(x) if x[0] != "i" else None, num(y) if y[0] != "i" else None
    if x[0] == "i" or y[0] == "i":
        ka = (1 if not x[1] else -1) if x[0] == "i" else 0
        kb = (1 if not y[1] else -1) if y[0] == "i" else 0
        if ka != kb:
            return -1 if ka < kb else 1
        if ka != 0:
            return 0
    return -1 if a < b else (1 if a > b else 0)


def sqrt_frac(q, bits=400):
    """sqrt(q) for q > 0 as a fraction, with a sticky half-ulp if inexact."""
    n, d = q.numerator, q.denominator
    sn, sd = isqrt(n), isqrt(d)
    if sn * sn == n and sd * sd == d:
        return Fr(sn, sd)
    s = isqrt((n << (2 * bits)) // d)
    return Fr(2 * s + 1, 1 << (bits + 1))


def exp2_value(x):
    if x[0] in "qs":
        return ("q",), (NV if x[0] == "s" else 0)
    if x[0] == "i":
        return (("z", False) if x[1] else ("i", False)), 0
    q = num(x)
    if abs(q) >= 4096:          # overflows or underflows fp16/bf16/fp32 alike
        return ("n", Fr(2) ** (4096 if q > 0 else -4096)), 0
    if q.denominator == 1:
        return ("n", Fr(2) ** int(q)), 0
    getcontext().prec = 120
    r = Decimal(2) ** (Decimal(q.numerator) / Decimal(q.denominator))
    return ("n", Fr(r)), 0


# ---- register state

class Opnd:
    def __init__(self, acc, reg, w, g=1, idx=0):
        self.acc, self.reg, self.w, self.g, self.idx = acc, reg, w, g, idx


class Machine:
    def __init__(self, N, RLEN, R=8):
        self.N, self.RLEN, self.R = N, RLEN, R
        self.mreg = [bytearray(N * RLEN // 8) for _ in range(32)]
        self.acc = [bytearray(4 * N * N) for _ in range(8)]

    def _loc(self, o, r, c):
        N, RLEN = self.N, self.RLEN
        if o.acc:
            a, cc = o.reg, o.idx * (RLEN // 16) + c
            if o.w == 64:
                if cc >= N // 2:
                    a, cc = a + 1, cc - N // 2
                return self.acc[a], (r * N + 2 * cc) * 32, 64
            return self.acc[a], (r * N + cc) * 32, 32
        reg, col = o.reg, c
        if o.g == 0:
            col = o.idx * (RLEN // 16) + c
        else:
            per = RLEN // o.w
            reg, col = reg + c // per, c % per
        return self.mreg[reg], r * RLEN + col * o.w, o.w

    def get(self, o, r, c):
        buf, bit, w = self._loc(o, r, c)
        v = int.from_bytes(buf, "little") >> bit & mask(w)
        return v & mask(o.w)

    def set(self, o, r, c, v):
        buf, bit, w = self._loc(o, r, c)
        v &= mask(o.w)            # narrow accumulator values zero the rest
        x = int.from_bytes(buf, "little")
        x = (x & ~(mask(w) << bit)) | (v << bit)
        buf[:] = x.to_bytes(len(buf), "little")
