"""Encoders and model semantics of the Ztt instructions (ci-tests/ztt)."""

from ztt_model import *

ZLOP, ZLMAJ = 0x2, 0x0          # keep in step with riscv/ztt_encoding.h


class Illegal(Exception):
    pass


def req(c):
    if not c:
        raise Illegal()


def e64(fmt, op, md=0, rs1=0, rs2=0, f2=0, td=0, rm=0, sat=0, t1=0, t2=0, f6=0):
    return (0x1f | ZLOP << 5 | md << 7 | fmt << 12 | rs1 << 15 | rs2 << 20 | op << 25 | 3 << 32 |
            ZLMAJ << 34 | f2 << 37 | td << 39 | rm << 44 | sat << 47 | t1 << 48 | t2 << 53 | f6 << 58)


def e32(f7, md, rs1, rs2):
    return 0x77 | md << 7 | 4 << 12 | rs1 << 15 | rs2 << 20 | f7 << 25


FN = dict(madd=0, msub=1, mmul=2, msmul=3, mmin=4, mmax=5, mneg=6, mabs=7, mfma=8, mmul2exp=10,
          mexp2=16, mrec=17, mrsqrt=18, mcmpeq=24, mcmpne=25, mcmple=26, mcmpgt=27, mcmplt=28, mcmpge=29,
          mand=32, mandnot=33, mor=34, mornot=35, mxor=36, mbsel=37, mrol=38)
UNARY = {"mneg", "mabs", "mexp2", "mrec", "mrsqrt"}
CMP = {"mcmpeq", "mcmpne", "mcmple", "mcmpgt", "mcmplt", "mcmpge"}
BIT = {"mand", "mandnot", "mor", "mornot", "mxor", "mbsel"}


class Ctx:
    """Machine state plus the hart state an instruction reads."""

    def __init__(self, N, RLEN, caps, xlen=64):
        self.m = Machine(N, RLEN, 8 if "zttc" in caps else 4)
        self.N, self.RLEN, self.caps, self.xlen = N, RLEN, caps, xlen
        self.R = self.m.R
        self.x = [0] * 32
        self.frm = 0
        self.flags = 0

    def rounding(self, all_int, int_dest, rm):
        if all_int:
            req(rm != 7)
            return rm
        if rm == 7:
            rm = self.frm
            req(rm < 5)
        req(rm != 6)
        if int_dest:
            req(rm != ROD)
        return rm

    def fp_ok(self, *ts):
        for t in ts:
            if t in TYPES and ti(t).fp:
                req("f" in self.caps)
                if t == T["fp64"]:
                    req("d" in self.caps)


# ---------------------------------------------------------------- matrix multiply

FP8 = {T["e2m3"], T["e3m2"], T["e4m3"], T["e5m2"]}


def mmacc_ok(t1, t2, td, caps):
    if t1 not in TYPES or t2 not in TYPES or td not in TYPES or ti(t1).w != ti(t2).w:
        return False
    i1, id_ = ti(t1), ti(td)
    if not i1.fp and not ti(t2).fp and not id_.fp:
        return (i1.w <= 16 and id_.w == 32) or (i1.w == 16 and id_.w == 64 and "ztti16i64mm" in caps)
    if not (i1.fp and ti(t2).fp and id_.fp):
        return False
    s32 = {T["tf32"], T["fp32"]}
    if td == T["fp32"]:
        return ((t1 == t2 == T["e2m1"]) or (t1 in FP8 and t2 in FP8) or
                ({t1, t2} <= {T["fp16"], T["bf16"]}) or (t1 in s32 and t2 in s32))
    if td == T["fp64"]:
        if t1 == t2 == T["fp64"]:
            return "zttfp64mm" in caps
        return t1 in s32 and t2 in s32 and "zttfp32fp64mm" in caps
    return False


def mm(c, kind, md, ms1, ms2, td, t1, t2, rm, sat, kc, bs=0, ss=0, r1=0, r2=0):
    m, N, RLEN, caps = c.m, c.N, c.RLEN, c.caps
    if kind == "mmacc":
        req(mmacc_ok(t1, t2, td, caps))
    elif kind == "mmaccn":
        req("zttn" in caps)
        req(td == T["fp32"] and ({t1, t2} <= {T["fp16"], T["bf16"]} or {t1, t2} <= {T["tf32"], T["fp32"]}))
    else:
        req(td == T["fp32"] and ((t1 in FP8 and t2 in FP8 and ("zttxnofp8fp32mm" if bs else "zttxofp8fp32mm") in caps) or
                                 (t1 == t2 == T["e2m1"] and ("zttxnofp4fp32mm" if bs else "zttxofp4fp32mm") in caps)))
    c.fp_ok(td, t1, t2)
    w1, w2 = ti(t1).w, ti(t2).w
    if kind == "mmaccn":
        G1, G2, K = max(1, w1 // 16), max(1, w2 // 16), N
    else:
        req(kc <= 5)
        s1, s2 = (1 << kc) * w1, (1 << kc) * w2
        req(16 <= s1 <= 64 and 16 <= s2 <= 64)
        if kc:
            req(w1 <= 16 and w2 <= 16)
        G1, G2, K = s1 // 16, s2 // 16, (1 << kc) * (RLEN // 16)
    if G1 > 1 or G2 > 1:
        req("zttg" in caps)
    req(ms1 % G1 == 0 and ms2 % G2 == 0 and md < c.R)
    if ti(td).w == 64:
        req(md % 2 == 0)
    if not ti(td).fp:
        req(rm == 0 and sat == 0)
        rmd = 0
    else:
        rmd = c.rounding(False, False, rm)
    nb = (K + 31) // 32
    if kind == "mmaccs":
        req(r1 * nb + nb - 1 <= N - 1 and r2 * nb + nb - 1 <= N - 1)
    A, B, C = Opnd(False, ms1, w1, G1), Opnd(False, ms2, w2, G2), Opnd(True, md, ti(td).w)
    bget = (lambda j, k: m.get(B, k, j)) if kind == "mmaccn" else (lambda j, k: m.get(B, j, k))
    res = {}
    if not ti(td).fp:
        for i in range(N):
            for j in range(N):
                s = ival(td, m.get(C, i, j)) + sum(ival(t1, m.get(A, i, k)) * ival(t2, bget(j, k)) for k in range(K))
                res[i, j] = int_fit(td, s, False)
    else:
        W = 1 if max(w1, w2) >= 16 else 16 // max(w1, w2)
        bsz = 16 if bs else 32
        SA, SB = Opnd(False, 2 if ss else 0, 8), Opnd(False, 3 if ss else 1, 8)
        fl = 0
        for i in range(N):
            for j in range(N):
                cb = m.get(C, i, j)
                cv = decode(td, cb)
                scale = None
                for k0 in range(0, K, W):
                    S, f = v_mul(decode(t1, m.get(A, i, k0)), decode(t2, bget(j, k0)))
                    fl |= f
                    for t in range(1, W):
                        p, f = v_mul(decode(t1, m.get(A, i, k0 + t)), decode(t2, bget(j, k0 + t)))
                        S, f2 = v_add(S, p, rmd)
                        fl |= f | f2
                    if kind == "mmaccs":
                        if k0 % bsz == 0:
                            hi = N if (bs and k0 % 32 >= 16) else 0
                            ea = m.get(SA, r1 * nb + k0 // 32, i + hi)
                            eb = m.get(SB, r2 * nb + k0 // 32, j + hi)
                            if ea == 0xff or eb == 0xff:
                                cb = ti(td).cnan
                                break
                            sb, f = encode(T["fp32"], ("n", Fr(2) ** (ea + eb - 254)), rmd, sat)
                            fl |= f
                            scale = decode(T["fp32"], sb)
                        S, f = v_mul(S, scale)
                        fl |= f
                        if sat and S[0] == "i":
                            S = decode(T["fp32"], max_bits(T["fp32"], S[1]))
                    sv, f = v_add(cv, S, rmd)
                    cb, f2 = encode(td, sv, rmd, sat)
                    fl |= f | f2
                    cv = decode(td, cb)
                res[i, j] = cb
        c.flags |= fl
    for (i, j), v in res.items():
        m.set(C, i, j, v)


def enc_mm(kind, md, ms1, ms2, td, t1, t2, rm, sat, kc=0, bs=0, ss=0, r1=0, r2=0):
    if kind == "mmacc":
        return e64(1, 0, md, ms1, ms2, 0, td, rm, sat, t1, t2, kc)
    if kind == "mmaccn":
        return e64(1, 1, md, ms1, ms2, 0, td, rm, sat, t1, t2, 0)
    return e64(1, 2 | bs, md, ms1, ms2, r1, td, rm, sat, t1, t2, kc | r2 << 3 | ss << 5)


TC = [("int8", "int8", "int32"), ("uint8", "int8", "int32"), ("int8", "uint8", "int32"), ("uint8", "uint8", "uint32"),
      ("int16", "int16", "int32"), ("int4", "int4", "int32"), ("uint4", "int4", "int32"), ("int2", "int2", "int32"),
      ("bf16", "bf16", "fp32"), ("fp16", "fp16", "fp32"), ("fp32", "fp32", "fp32"), ("tf32", "tf32", "fp32"),
      ("e4m3", "e4m3", "fp32"), ("e4m3", "e5m2", "fp32"), ("e2m1", "e2m1", "fp32")]


def mm_short(c, n, acc, lg, ms1, ms2, tc):
    req(tc != 15 and lg != 3)
    if n:
        req(8 <= tc <= 11)
    t1, t2, td = (T[x] for x in TC[tc])
    G, w = 1 << lg, ti(t1).w
    rm = 7 if ti(td).fp else 0
    if n:
        req(G == max(1, w // 16))
        return mm(c, "mmaccn", acc, ms1, ms2, td, t1, t2, rm, 0, 0)
    req(G * 16 >= w)
    kc = (G * 16 // w).bit_length() - 1
    return mm(c, "mmacc", acc, ms1, ms2, td, t1, t2, rm, 0, kc)


def enc_mm_short(n, acc, lg, ms1, ms2, tc):
    return e32(0x40 | n << 4 | tc, acc | lg << 3, ms1, ms2)


# ---------------------------------------------------------------- conversions

def mcvt_ok(t1, td, caps):
    if t1 not in TYPES or td not in TYPES or td == T["tf32"]:
        return False
    e8p = {T[x] for x in ("fp32", "int32", "uint32", "int64", "uint64", "fp64")}
    if (t1 == T["e8m0"] and td not in e8p) or (td == T["e8m0"] and t1 not in e8p):
        return False
    if t1 == T["fp64"] and ti(td).fp and ti(td).w < 32:
        return False
    if (ti(t1).w == 64 or ti(td).w == 64) and not ({"zttfp64mm", "zttfp32fp64mm", "ztti16i64mm"} & caps):
        return False
    return True


def mcvt(c, op, md, ms1, td, t1, rm, sat, kc, s1, sd):
    m, N, RLEN = c.m, c.N, c.RLEN
    d_m, s_m = op in (0, 1), op in (0, 2)
    req(mcvt_ok(t1, td, c.caps))
    c.fp_ok(t1, td)
    req(kc <= 5)
    if not (d_m and s_m):
        req(kc == 0)
    both_acc = not d_m and not s_m

    def operand(is_m, reg, t, idx):
        w = ti(t).w
        if is_m:
            g8 = (1 << kc) * w // 2
            if g8 < 8:
                req(kc == 0 and idx < 16 // w)
                return Opnd(False, reg, w, 0, idx)
            G = g8 // 8
            req(G <= 4)
            if w > 16:
                req(kc == 0)
            if G > 1:
                req("zttg" in c.caps)
            req(reg % G == 0 and idx == 0)
            return Opnd(False, reg, w, G)
        req(reg < c.R)
        if w == 64:
            req(reg % 2 == 0)
        req(idx == 0 if both_acc else idx < 16 * N // RLEN)
        return Opnd(True, reg, w, 1, idx)

    dst, src = operand(d_m, md, td, sd), operand(s_m, ms1, t1, s1)
    if ti(t1).fp and not ti(td).fp:
        req(sat)
    if td in (T["e2m1"], T["e2m3"], T["e3m2"]):
        req(sat)
    rmd = c.rounding(not ti(t1).fp and not ti(td).fp, not ti(td).fp, rm)
    C = (1 << kc) * (RLEN // 16) if (d_m or s_m) else N
    res = {}
    for r in range(N):
        for k in range(C):
            v, f = convert(td, t1, m.get(src, r, k), rmd, sat)
            c.flags |= f
            res[r, k] = v
    for (r, k), v in res.items():
        m.set(dst, r, k, v)


def enc_mcvt(op, md, ms1, td, t1, rm, sat, kc, s1, sd):
    return e64(2, op, md, ms1, 0, 0, td, rm, sat, t1, s1, kc | sd << 3)


# ---------------------------------------------------------------- elementwise

def ew_elem(fn, td, t1, t2, x, y, d, rm, sat, mod):
    w = ti(td).w
    mk = mask(w)
    if fn in BIT or fn == "mrol":
        if fn == "mrol":
            sh = (y & mk) % w
            x &= mk
            return ((x << sh) | (x >> (w - sh))) & mk if sh else x, 0
        return {"mand": x & y, "mandnot": x & ~y, "mor": x | y, "mornot": x | ~y, "mxor": x ^ y,
                "mbsel": (x & y) | (~x & d)}[fn] & mk, 0
    if fn in CMP:
        fl = 0
        if not ti(t1).fp:
            a, b = ival(t1, x), ival(t1, y)
            r = (a > b) - (a < b)
        else:
            a, b = decode(t1, x), decode(t1, y)
            if a[0] in "qs" or b[0] in "qs":
                if fn not in ("mcmpeq", "mcmpne") or "s" in (a[0], b[0]):
                    fl = NV
                return (mk if fn == "mcmpne" else 0), fl
            r = v_cmp(a, b)
        t = {"mcmpeq": r == 0, "mcmpne": r != 0, "mcmple": r <= 0, "mcmpgt": r > 0, "mcmplt": r < 0, "mcmpge": r >= 0}[fn]
        return (mk if t else 0), fl
    if not ti(td).fp:
        a = ival(td, x)
        if fn in ("madd", "msub", "mmul", "mmin", "mmax", "msmul"):
            b = ival(t2, y)
        if fn == "madd":
            return int_fit(td, a + b, sat), 0
        if fn == "msub":
            return int_fit(td, a - b, sat), 0
        if fn == "mmul":
            return int_fit(td, a * b, sat), 0
        if fn == "mmin":
            return min(a, b) & mk, 0
        if fn == "mmax":
            return max(a, b) & mk, 0
        if fn == "mneg":
            return int_fit(td, -a, sat), 0
        if fn == "mabs":
            return int_fit(td, abs(a), sat), 0
        if fn == "msmul":
            return int_fit(td, round_shift(a * b, w - 1, rm), True), 0
        if fn == "mmul2exp":
            e = ival(t2, y)
            if mod:
                e %= w
            if e >= 0:
                return int_fit(td, a << e, sat), 0
            return int_fit(td, round_shift(a, -e, rm), sat), 0
        raise AssertionError(fn)
    xa = decode(td, x)
    if fn in ("madd", "msub", "mmul"):
        yb = decode(t2, y)
        if fn == "madd":
            v, f = v_add(xa, yb, rm)
        elif fn == "msub":
            v, f = v_add(xa, v_neg(yb), rm)
        else:
            v, f = v_mul(xa, yb)
        b, f2 = encode(td, v, rm, sat)
        return b, f | f2
    if fn == "mfma":
        p, f = v_mul(decode(td, d), xa)
        v, f2 = v_add(p, decode(t2, y), rm)
        b, f3 = encode(td, v, rm, sat)
        return b, f | f2 | f3
    if fn in ("mmin", "mmax"):
        yb = decode(td, y)
        fl = NV if "s" in (xa[0], yb[0]) else 0
        if xa[0] in "qs" and yb[0] in "qs":
            return ti(td).cnan, fl
        if xa[0] in "qs":
            return encode(td, yb, RNE, False)[0], fl
        if yb[0] in "qs":
            return encode(td, xa, RNE, False)[0], fl
        r = v_cmp(xa, yb)
        if r == 0 and xa[0] == "z" and yb[0] == "z" and xa[1] != yb[1]:
            r = -1 if xa[1] else 1
        take_a = r >= 0 if fn == "mmax" else r <= 0
        return encode(td, xa if take_a else yb, RNE, False)[0], fl
    if fn in ("mneg", "mabs"):
        sb = ti(td).E + ti(td).M
        v = x & mask(sb + 1)
        return (v ^ (1 << sb)) if fn == "mneg" else (v & ~(1 << sb)), 0
    if fn == "mmul2exp":
        e = ival(t2, y)
        if xa[0] == "n":
            e = max(-(1 << 20), min(1 << 20, e))
            xa = ("n", xa[1] * Fr(2) ** e)
        return encode(td, xa, rm, sat)
    if fn == "mexp2":
        v, f = exp2_value(xa)
        b, f2 = encode(td, v, RNE, sat)
        return b, f | f2
    if fn == "mrec":
        if xa[0] in "qs":
            v, f = ("q",), (NV if xa[0] == "s" else 0)
        elif xa[0] == "z":
            v, f = ("i", xa[1]), DZ
        elif xa[0] == "i":
            v, f = ("z", xa[1]), 0
        else:
            v, f = ("n", 1 / xa[1]), 0
        b, f2 = encode(td, v, RNE, sat)
        return b, f | f2
    if fn == "mrsqrt":
        if xa[0] in "qs":
            v, f = ("q",), (NV if xa[0] == "s" else 0)
        elif xa[0] == "z":
            v, f = ("i", xa[1]), DZ
        elif is_neg(xa):
            v, f = ("q",), NV
        elif xa[0] == "i":
            v, f = ("z", False), 0
        else:
            v, f = ("n", sqrt_frac(1 / xa[1])), 0
        b, f2 = encode(td, v, RNE, sat)
        return b, f | f2
    raise AssertionError(fn)


def ew(c, fn, a, md, ms1, f20, td, t1, t2, rm, sat, form, s2=0, f2=0, mod=0):
    m, N, RLEN, caps = c.m, c.N, c.RLEN, c.caps

    def arith(t):
        if t not in TYPES or t in (T["e8m0"], T["tf32"]):
            return False
        return not a or t in (T["int32"], T["uint32"], T["fp32"])

    if fn in ("madd", "msub", "mmul", "mmin", "mmax"):
        req(td == t1 and arith(td))
        req(t2 == td or (fn == "madd" and form == 4 and converts_exactly(t2, td)))
    elif fn == "mmul2exp":
        req(td == t1 and arith(td) and t2 == int_type(ti(td).w, True) and (not mod or not ti(td).fp))
    elif fn in ("mneg", "mabs"):
        req(td == t1 and arith(td) and not (not ti(td).fp and not ti(td).signed))
    elif fn == "msmul":
        req(td == t1 and t2 == td and td in TYPES and not ti(td).fp and ti(td).signed and (not a or td == T["int32"]))
    elif fn == "mfma":
        req(td == t1 and t2 == td and arith(td) and ti(td).fp)
    elif fn in ("mexp2", "mrec", "mrsqrt"):
        req(td == t1 and td in (T["fp16"], T["bf16"], T["fp32"]))
    elif fn in CMP:
        req(t1 == t2 and arith(t1) and td == int_type(ti(t1).w, False))
    else:
        req(td == t1 and t2 == td and td in TYPES and not ti(td).fp and not ti(td).signed)
    c.fp_ok(td, t1)
    forms = {"madd": {0, 4, 6, 7} if a else {0, 1, 2}, "mmul": {0, 1, 2, 6, 7} if a else {0, 1, 2},
             "msmul": {1, 2, 6, 7} if a else {0, 1, 2}, "mmul2exp": {1, 2, 6, 7} if a else {0, 1, 2},
             "mmin": {1, 2} if a else {0, 1, 2}, "mmax": {1, 2} if a else {0, 1, 2}}
    if fn in forms:
        ok = form in forms[fn]
    elif fn in ("msub", "mfma", "mrol") or fn in CMP:
        ok = not a and form <= 2
    else:
        ok = not a and form == 0
    req(ok)
    if fn in UNARY:             # rs2, f2, t2, and s2 are fixed zero in the encoding
        req(f20 == 0 and f2 == 0 and t2 == 0 and s2 == 0)
    if a:
        req("zttc" in caps and md < c.R and ms1 < c.R)
    w, w2 = ti(td).w, ti(t2).w if t2 in TYPES else 0
    if form != 2:
        req(f2 == 0)
    if not (a and form == 4 and w2 < 16):
        req(s2 == 0)
    kind, o2, scalar = None, None, 0
    if fn not in UNARY:
        if form == 0:
            kind, o2 = "reg", (Opnd(True, f20, 32) if a else Opnd(False, f20, w2))
            if a:
                req(f20 < c.R)
        elif form == 1:
            req(w2 <= c.xlen)
            kind, scalar = "scalar", c.x[f20] & mask(w2)
        elif form == 2:
            req(not ti(t2).fp)
            imm = (f2 << 5) | f20
            if imm & 0x40:
                imm -= 0x80
            kind, scalar = "scalar", imm & mask(w2)
        elif form == 4:
            kind = "reg"
            if w2 < 16:
                req(s2 < 16 // w2)
                o2 = Opnd(False, f20, w2, 0, s2)
            elif w2 == 16:
                o2 = Opnd(False, f20, w2, 1)
            else:
                req("zttg" in caps and f20 % 2 == 0)
                o2 = Opnd(False, f20, w2, 2)
        else:
            req("zttg" in caps and f20 % 2 == 0)
            kind, o2 = ("row" if form == 6 else "col"), Opnd(False, f20, 32, 2)
    sat_rsv = fn in ("mmin", "mmax", "mrol") or fn in CMP or fn in BIT or (fn in ("mneg", "mabs") and ti(td).fp)
    if sat_rsv:
        req(not sat)
    else:
        if fn == "msmul":
            req(sat)
        if td in (T["e2m1"], T["e2m3"], T["e3m2"]):
            req(sat)
    rm_rsv = sat_rsv or fn in ("mneg", "mabs", "mexp2", "mrec", "mrsqrt") or \
        (not ti(td).fp and fn in ("madd", "msub", "mmul"))
    if rm_rsv:
        req(rm == 0)
        rmd = RNE
    else:
        rmd = c.rounding(not ti(td).fp and not ti(t1).fp and not ti(t2).fp, not ti(td).fp, rm)
    C = N if a else RLEN // w
    od = Opnd(True, md, 32) if a else Opnd(False, md, w)
    o1 = Opnd(True, ms1, 32) if a else Opnd(False, ms1, ti(t1).w)
    res = {}
    for r in range(N):
        for k in range(C):
            x = m.get(o1, r, k)
            y = {"reg": lambda: m.get(o2, r, k), "scalar": lambda: scalar, "row": lambda: m.get(o2, 0, k),
                 "col": lambda: m.get(o2, r, 0), None: lambda: 0}[kind]()
            d = m.get(od, r, k) if fn in ("mfma", "mbsel") else 0
            v, f = ew_elem(fn, td, t1, t2, x, y, d, rmd, sat, mod)
            c.flags |= f
            res[r, k] = v
    for (r, k), v in res.items():
        m.set(od, r, k, v)


def converts_exactly(t, td):
    if t not in TYPES:
        return False
    i = ti(t)
    if td == T["fp32"]:
        return t in {T[x] for x in ("fp32", "fp16", "bf16", "e2m1", "e2m3", "e3m2", "e4m3", "e5m2")} or \
            (not i.fp and i.w <= 16)
    if td == T["int32"]:
        return t == T["int32"] or (not i.fp and i.w <= 16)
    if td == T["uint32"]:
        return t == T["uint32"] or (not i.fp and not i.signed and i.w <= 16)
    return False


def enc_ew(fn, a, md, ms1, f20, td, t1, t2, rm, sat, form, s2=0, f2=0, mod=0):
    code = FN[fn] | (1 if fn == "mmul2exp" and mod else 0)
    return e64(4, code << 1 | a, md, ms1, f20, f2, td, rm, sat, t1, t2, form | s2 << 3)


# ---------------------------------------------------------------- loads and stores

class Mem:
    def __init__(self, base, size):
        self.base, self.buf = base, bytearray(size)


def ls(c, mem, md, store, trans, accum, partial, es, lg, rs1, rs2):
    """Returns 'misaligned' for an address-misaligned exception."""
    m, N, RLEN = c.m, c.N, c.RLEN
    req(es != 7)
    wm = 6 if es == 6 else 2 << es
    wr = 8 if es == 6 else wm
    if accum:
        req(es not in (0, 6))
        if wm == 64:
            req({"zttfp64mm", "zttfp32fp64mm", "ztti16i64mm"} & c.caps and md % 2 == 0)
        req(md < c.R and lg == 0)
        o, C = Opnd(True, md, wm), N
    else:
        req(lg != 3)
        G = 1 << lg
        if G > 1:
            req("zttg" in c.caps and md % G == 0)
        req(not (trans and es == 6))
        o, C = Opnd(False, md, wr, G), G * RLEN // wr
    base, d = c.x[rs1], c.x[rs2]
    ld, rows, cols = d, N, C
    if partial:
        if c.xlen == 64:
            ld, nr, nc = d & 0xffffffff, (d >> 32) & 0xffff, (d >> 48) & 0xffff
        else:
            ld, nr, nc = d & 0xffff, (d >> 16) & 0xff, (d >> 24) & 0xff
        if nr and nr < rows:
            rows = nr
        if nc and nc < cols:
            cols = nc
    if (wm >= 8 and base % (wm // 8)) or (wm < 8 and (ld * wm) % 8):
        return "misaligned"
    if store and partial and wm < 8:
        mm_ = 4 if wm == 6 else 8 // wm
        if trans:
            rows = min((rows + mm_ - 1) // mm_ * mm_, N)
        else:
            cols = min((cols + mm_ - 1) // mm_ * mm_, C)
    memint = int.from_bytes(mem.buf, "little")

    def bitpos(r, k):
        dd, kk = (k, r) if trans else (r, k)
        return (base - mem.base) * 8 + (dd * ld + kk) * wm

    if store:
        for r in range(rows):
            for k in range(cols):
                b = bitpos(r, k)
                memint = (memint & ~(mask(wm) << b)) | ((m.get(o, r, k) & mask(wm)) << b)
        mem.buf[:] = memint.to_bytes(len(mem.buf), "little")
        return None
    vals = {}
    for r in range(rows):
        for k in range(cols):
            vals[r, k] = memint >> bitpos(r, k) & mask(wm)
    for r in range(N):
        for k in range(C):
            m.set(o, r, k, vals.get((r, k), 0))
    return None


def enc_ls(md, rs1, rs2, store, trans, accum, partial, es, lg):
    # lg in bits 40:39 and es in bits 43:41 overlay td (43:39)
    return e64(3, store | trans << 1 | accum << 2 | partial << 3, md, rs1, rs2, 0, lg | es << 2)


SHAPES = [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (4, 1), (5, 2)]


def enc_ls_short(md, rs1, rs2, store, trans, accum, es, lg):
    if accum:
        return e32(0x20 | store << 3 | trans << 2 | (es - 2), md, rs1, rs2)
    return e32(store << 4 | trans << 3 | SHAPES.index((es, lg)), md, rs1, rs2)
