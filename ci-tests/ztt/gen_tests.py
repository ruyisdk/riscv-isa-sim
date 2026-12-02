#!/usr/bin/env python3
"""Generates a bare-metal Ztt test whose expected register images, memory,
and fflags come from the reference model (ztt_model.py, ztt_ops.py).

usage: gen_tests.py CONFIG OUT.S [SEED [COUNT]]
"""

import random
import sys

from ztt_ops import *

ALL = {"ztte", "zttc", "zttg", "zttn", "f", "d", "zttfp64mm", "zttfp32fp64mm", "ztti16i64mm",
       "zttxofp8fp32mm", "zttxofp4fp32mm", "zttxnofp8fp32mm", "zttxnofp4fp32mm"}
CONFIGS = {
    "full4": (4, 64, ALL),
    "full8": (8, 128, ALL),
    "ztte": (8, 64, {"ztte", "f", "d"}),
    "zttc": (4, 64, {"ztte", "zttc", "f", "d"}),
    "rv32": (4, 64, ALL),
}
XLEN = {"rv32": 32}
ISA = {
    "full4": "rv64gc_ztt_zttfp64mm_zttfp32fp64mm_ztti16i64mm_zttxnofp8fp32mm_zttxnofp4fp32mm",
    "full8": "rv64gc_ztt_zttfp64mm_zttfp32fp64mm_ztti16i64mm_zttxnofp8fp32mm_zttxnofp4fp32mm",
    "ztte": "rv64gc_ztte",
    "zttc": "rv64gc_zttc",
    "rv32": "rv32gc_ztt_zttfp64mm_zttfp32fp64mm_ztti16i64mm_zttxnofp8fp32mm_zttxnofp4fp32mm",
}
MEMSZ = 4096
TP = 5          # t0: harness address register
OPREGS = list(range(10, 18)) + list(range(18, 25))


def gen_elem(t, r):
    i = ti(t)
    if not i.fp or r.random() < 0.25:
        return r.getrandbits(i.w)
    if t == T["e8m0"]:
        return min(254, max(0, 127 + r.randint(-6, 6)))
    E, M = i.E, i.M
    if t == T["tf32"]:
        M = 23
    top = mask(E) - (0 if i.kind == "none" else 1)
    ef = min(top, max(1, i.bias + r.randint(-4, 4)))
    v = (r.getrandbits(1) << (E + M)) | (ef << M) | r.getrandbits(M)
    if i.w == 8 and E + M < 7:
        v |= r.getrandbits(2) << 6       # ignored container bits
    return v


class Case:
    def __init__(self, name):
        self.name = name
        self.init = []          # (acc, reg, bytes)
        self.x = {}
        self.frm = 0
        self.insn = None        # (bits, length)
        self.trap = None
        self.dump = []          # (acc, reg)
        self.exp = b""
        self.mem = None         # (initial, expected)
        self.xcheck = None      # (reg, value)
        self.ts_off = self.fs_off = False


class Gen:
    def __init__(self, cfg, seed):
        self.N, self.RLEN, self.caps = CONFIGS[cfg]
        self.xlen = XLEN.get(cfg, 64)
        self.r = random.Random(seed)
        self.cases = []

    def ctx(self):
        return Ctx(self.N, self.RLEN, self.caps, self.xlen)

    def fill(self, c, case, acc, reg, t, nregs=1):
        """Fills nregs registers starting at reg with elements of t."""
        for k in range(nregs):
            rg = reg + k
            if acc:
                if rg >= 8:
                    continue
                o, cols = Opnd(True, rg, 32), self.N
                for row in range(self.N):
                    for col in range(cols):
                        w = ti(t).w
                        v = gen_elem(t, self.r) if w <= 32 else self.r.getrandbits(32)
                        c.m.set(o, row, col, v if w >= 32 else (v | (self.r.getrandbits(32 - w) << w)))
                case.init.append((True, rg, bytes(c.m.acc[rg])))
            else:
                if rg >= 32:
                    continue
                w = ti(t).w
                o = Opnd(False, rg, w)
                for row in range(self.N):
                    for col in range(self.RLEN // w):
                        c.m.set(o, row, col, gen_elem(t, self.r))
                case.init.append((False, rg, bytes(c.m.mreg[rg])))

    def fill_acc64(self, c, case, reg, t):
        o = Opnd(True, reg, 64)
        for row in range(self.N):
            for col in range(self.N):
                c.m.set(o, row, col, gen_elem(t, self.r))
        for rg in (reg, reg + 1):
            if rg < 8:
                case.init.append((True, rg, bytes(c.m.acc[rg])))

    def finish(self, c, case, run):
        # Accumulator registers numbered R or more do not exist.
        case.init = [i for i in case.init if not (i[0] and i[1] >= c.R)]
        case.dump = [d for d in case.dump if not (d[0] and d[1] >= c.R)]
        # Every register compared afterwards starts from a known image.
        have = {(i[0], i[1]) for i in case.init}
        for a_, rg in case.dump:
            if (a_, rg) not in have:
                case.init.append((a_, rg, bytes(c.m.acc[rg] if a_ else c.m.mreg[rg])))
        try:
            res = run()
            if res == "misaligned":
                case.trap = "misaligned"
        except Illegal:
            case.trap = 2
            c.flags = 0
        exp = b"".join(bytes(c.m.acc[rg] if a else c.m.mreg[rg]) for a, rg in case.dump)
        case.exp = exp + c.flags.to_bytes(8, "little")
        if case.xcheck:
            case.exp += (case.xcheck[1] & mask(self.xlen)).to_bytes(8, "little")
        self.cases.append(case)

    def pick(self, seq):
        return self.r.choice(seq)

    def xreg(self, c, case, val):
        reg = self.pick([x for x in OPREGS if x not in case.x])
        case.x[reg] = val & mask(self.xlen)
        c.x[reg] = val & mask(self.xlen)
        return reg

    def rm_choice(self):
        r = self.r.random()
        return 7 if r < 0.4 else (self.r.randint(0, 4) if r < 0.9 else self.r.choice([5, 6]))

    def frm_choice(self):
        return self.r.randint(0, 4) if self.r.random() < 0.95 else self.r.randint(5, 7)

    # ---------------------------------------------------------- builders

    def b_whole(self):
        store, accum = self.r.getrandbits(1), self.r.getrandbits(1)
        case, c = Case("whole"), self.ctx()
        md = self.r.randrange(8 if accum else 32)
        self.fill(c, case, accum, md, T["uint8"])
        mem = Mem(0, MEMSZ)
        mem.buf[:] = bytes(self.r.getrandbits(8) for _ in range(MEMSZ))
        off = self.r.randrange(0, MEMSZ - 4 * self.N * self.N)
        rs1 = self.xreg(c, case, 0)
        case.x[rs1] = ("MEM", off)
        init_mem = bytes(mem.buf)
        n = 4 * self.N * self.N if accum else self.N * self.RLEN // 8
        sel = 4 | store | accum << 1
        case.insn = (e32(0x30, md, rs1, sel), 4)
        case.dump = [(accum, md)]

        def run():
            req(md < c.R or not accum)
            img = c.m.acc[md] if accum else c.m.mreg[md]
            if store:
                mem.buf[off:off + n] = img[:n]
            else:
                img[:n] = mem.buf[off:off + n]
        self.finish(c, case, run)
        case.mem = (init_mem, bytes(mem.buf))

    def b_mfill(self):
        case, c = Case("mfill"), self.ctx()
        md, ew = self.r.randrange(32), self.r.randrange(4)
        self.fill(c, case, False, md, T["uint8"])
        val = self.r.getrandbits(64)
        rs1 = self.xreg(c, case, val)
        case.insn = (e32(0x30, md, rs1, 8 | ew), 4)
        case.dump = [(False, md)]

        def run():
            w = 8 << ew
            req(not (w == 64 and self.xlen == 32))
            o = Opnd(False, md, w)
            for row in range(self.N):
                for col in range(self.RLEN // w):
                    c.m.set(o, row, col, c.x[rs1] & mask(w))
        self.finish(c, case, run)

    def b_mid(self):
        case, c = Case("mid"), self.ctx()
        col, ew, lg = self.r.getrandbits(1), self.r.randrange(4), self.r.choice([0, 0, 1, 2, 3])
        md = self.r.randrange(32) & ~((1 << lg) - 1 if self.r.random() < 0.9 and lg < 3 else 0)
        G = 1 << lg
        self.fill(c, case, False, md, T["uint8"], min(G, 4))
        case.insn = (e32(0x31, md, 0, col << 4 | ew << 2 | lg), 4)
        case.dump = [(False, md + k) for k in range(min(G, 4)) if md + k < 32]

        def run():
            req(lg != 3)
            if G > 1:
                req("zttg" in self.caps and md % G == 0)
            w = 8 << ew
            o = Opnd(False, md, w, G)
            for row in range(self.N):
                for k in range(G * self.RLEN // w):
                    c.m.set(o, row, k, (k if col else row) & mask(w))
        self.finish(c, case, run)

    def b_mmv(self):
        to_x = self.r.getrandbits(1)
        case, c = Case("mmv.x.m" if to_x else "mmv.m.x"), self.ctx()
        ms, ew = self.r.randrange(32), self.r.randrange(4)
        w = 8 << ew
        self.fill(c, case, False, ms, T["uint8"])
        total = self.N * self.RLEN // w
        k = self.r.randrange(total) if self.r.random() < 0.85 else total + self.r.randrange(3)
        rs2 = self.xreg(c, case, k)
        o = Opnd(False, ms, w)
        C = self.RLEN // w
        if to_x:
            rd = self.xreg(c, case, self.r.getrandbits(64))
            case.insn = (e32(0x34 | ew, rd, ms, rs2), 4)
            case.xcheck = (rd, c.x[rd])     # unchanged when the instruction traps
            case.dump = []

            def run():
                req(not (w == 64 and self.xlen == 32))
                v = 0
                if k < total:
                    v = c.m.get(o, k // C, k % C)
                    if v >> (w - 1):
                        v -= 1 << w
                case.xcheck = (rd, v)
            self.finish(c, case, run)
        else:
            val = self.r.getrandbits(64)
            rs1 = self.xreg(c, case, val)
            case.insn = (e32(0x38 | ew, ms, rs1, rs2), 4)
            case.dump = [(False, ms)]

            def run():
                req(not (w == 64 and self.xlen == 32))
                if k < total:
                    c.m.set(o, k // C, k % C, c.x[rs1] & mask(w))
            self.finish(c, case, run)

    def b_mzero(self):
        case, c = Case("mzero"), self.ctx()
        md = self.r.randrange(8)
        self.fill(c, case, True, md, T["uint32"])
        case.insn = (e32(0x30, md, 0, 0), 4)
        case.dump = [(True, md)]

        def run():
            req(md < c.R)
            c.m.acc[md][:] = bytes(len(c.m.acc[md]))
        self.finish(c, case, run)

    def b_ls(self, short=False):
        r = self.r
        case, c = Case("ls.short" if short else "ls"), self.ctx()
        store, trans, accum = r.getrandbits(1), r.getrandbits(1), r.getrandbits(1)
        partial = 0 if short else r.getrandbits(1)
        if short:
            if accum:
                es, lg = r.randrange(2, 6), 0
            else:
                es, lg = r.choice(SHAPES)
        else:
            es = r.randrange(0, 7) if r.random() < 0.97 else 7
            lg = 0 if accum else r.choice([0, 0, 1, 2, 3] if r.random() < 0.95 else [3])
        wm = 6 if es == 6 else 2 << es
        wr = 8 if es == 6 else min(wm, 64)
        G = 1 << min(lg, 2)
        md = r.randrange(8 if accum else 32)
        if not accum and r.random() < 0.9:
            md &= ~(G - 1)
        if accum and wm == 64 and r.random() < 0.9:
            md &= ~1
        if accum:
            if wm == 64:
                self.fill_acc64(c, case, md & ~1, T["uint64"]) if md % 2 == 0 else self.fill(c, case, True, md, T["uint32"])
            else:
                self.fill(c, case, True, md, T["uint32"])
            C = self.N
        else:
            self.fill(c, case, False, md, T["uint8"], G)
            C = G * self.RLEN // wr
        rows_m = C if trans else self.N
        cols_m = self.N if trans else C
        ld = cols_m + r.choice([0, 0, 1, 2, 4, 8])
        if wm < 8:
            ld = (ld + 7) // 8 * 8 if r.random() < 0.95 else ld | 1
        if not store and r.random() < 0.1:
            ld = 0
        span = (rows_m * ld + cols_m) * wm // 8 + 16
        if span > MEMSZ:
            return
        off = r.randrange(0, MEMSZ - span)
        align = max(1, wm // 8)
        if r.random() < 0.95:
            off &= ~(align - 1)
        mem = Mem(0, MEMSZ)
        mem.buf[:] = bytes(r.getrandbits(8) for _ in range(MEMSZ))
        init_mem = bytes(mem.buf)
        rs1 = self.xreg(c, case, 0)
        case.x[rs1] = ("MEM", off)
        c.x[rs1] = off
        d = ld
        if partial:
            nr = r.choice([0, r.randrange(1, self.N + 2)])
            nc = r.choice([0, r.randrange(1, C + 2)])
            if self.xlen == 64:
                d = (ld & 0xffffffff) | nr << 32 | nc << 48
            else:
                d = (ld & 0xffff) | nr << 16 | nc << 24
        rs2 = self.xreg(c, case, d)
        if short:
            case.insn = (enc_ls_short(md, rs1, rs2, store, trans, accum, es, lg), 4)
        else:
            case.insn = (enc_ls(md, rs1, rs2, store, trans, accum, partial, es, lg), 8)
        if accum:
            case.dump = [(True, md)] + ([(True, md + 1)] if wm == 64 and md + 1 < 8 else [])
        else:
            case.dump = [(False, md + k) for k in range(G) if md + k < 32]
        case.dump = [d_ for d_ in case.dump if d_[1] < 32]
        self.finish(c, case, lambda: ls(c, mem, md, store, trans, accum, partial, es, lg, rs1, rs2))
        case.mem = (init_mem, bytes(mem.buf) if case.trap is None else init_mem)
        if case.trap == "misaligned":
            case.trap = 6 if store else 4

    def mm_triples(self):
        tri = [(a, b, "int32") for a in ("int2", "uint2") for b in ("int2", "uint2")] + \
              [(a, b, d) for w in (4, 8, 16) for a in ("int%d" % w, "uint%d" % w) for b in ("int%d" % w, "uint%d" % w)
               for d in ("int32", "uint32")] + \
              [("e2m1", "e2m1", "fp32")] + [(a, b, "fp32") for a in ("e2m3", "e3m2", "e4m3", "e5m2")
                                              for b in ("e2m3", "e3m2", "e4m3", "e5m2")] + \
              [(a, b, "fp32") for a in ("fp16", "bf16") for b in ("fp16", "bf16")] + \
              [(a, b, "fp32") for a in ("tf32", "fp32") for b in ("tf32", "fp32")] + \
              [("fp64", "fp64", "fp64")] + [(a, b, "fp64") for a in ("tf32", "fp32") for b in ("tf32", "fp32")] + \
              [(a, b, d) for a in ("int16", "uint16") for b in ("int16", "uint16") for d in ("int64", "uint64")]
        return tri

    def b_mmacc(self):
        r = self.r
        case, c = Case("mmacc"), self.ctx()
        t1, t2, td = (T[x] for x in self.pick(self.mm_triples()))
        if r.random() < 0.03:
            t1 = r.randrange(32)
        w = max(ti(t1).w if t1 in TYPES else 16, ti(t2).w)
        kcs = [k for k in range(6) if 16 <= (1 << k) * w <= 64 and (k == 0 or w <= 16)] or [0]
        kc = self.pick(kcs) if r.random() < 0.95 else r.randrange(8)
        G1 = max(1, ((1 << kc) * (ti(t1).w if t1 in TYPES else 16)) // 16)
        G2 = max(1, ((1 << kc) * ti(t2).w) // 16)
        ms1 = r.randrange(32) & ~(min(G1, 4) - 1 if r.random() < 0.95 else 0)
        ms2 = r.randrange(32) & ~(min(G2, 4) - 1 if r.random() < 0.95 else 0)
        md = r.randrange(8) & (~1 if ti(td).w == 64 and r.random() < 0.95 else ~0)
        self.fill(c, case, False, ms1, t1 if t1 in TYPES else T["uint8"], min(G1, 4))
        self.fill(c, case, False, ms2, t2, min(G2, 4))
        if ti(td).w == 64:
            self.fill_acc64(c, case, md & ~1, td)
        else:
            self.fill(c, case, True, md, td)
        fp = ti(td).fp
        rm = self.rm_choice() if fp else (0 if r.random() < 0.95 else 1)
        sat = r.getrandbits(1) if fp else (0 if r.random() < 0.95 else 1)
        case.frm = c.frm = self.frm_choice()
        case.insn = (enc_mm("mmacc", md, ms1, ms2, td, t1, t2, rm, sat, kc), 8)
        case.dump = [(True, md)] + ([(True, (md & ~1) + 1)] if ti(td).w == 64 else [])
        self.finish(c, case, lambda: mm(c, "mmacc", md, ms1, ms2, td, t1, t2, rm, sat, kc))

    def b_mmacc_short(self):
        r = self.r
        n = r.random() < 0.3
        case, c = Case("mmaccn.short" if n else "mmacc.short"), self.ctx()
        tc = r.randrange(8, 12) if n else r.randrange(16)
        lg = r.choice([0, 1, 2, 0, 1, 3])
        t1, t2, td = (T[x] for x in TC[tc if tc < 15 else 0])
        G = 1 << min(lg, 2)
        acc = r.randrange(8)
        ms1, ms2 = r.randrange(32) & ~(G - 1), r.randrange(32) & ~(G - 1)
        self.fill(c, case, False, ms1, t1, G)
        self.fill(c, case, False, ms2, t2, G)
        self.fill(c, case, True, acc, td)
        case.frm = c.frm = self.frm_choice()
        case.insn = (enc_mm_short(n, acc, lg, ms1, ms2, tc), 4)
        case.dump = [(True, acc)]
        self.finish(c, case, lambda: mm_short(c, n, acc, lg, ms1, ms2, tc))

    def b_mmaccn(self):
        r = self.r
        case, c = Case("mmaccn"), self.ctx()
        t1, t2 = self.pick([("fp16", "fp16"), ("bf16", "fp16"), ("bf16", "bf16"), ("fp32", "tf32"), ("fp32", "fp32"), ("tf32", "tf32")])
        t1, t2, td = T[t1], T[t2], T["fp32"]
        G = max(1, ti(t1).w // 16)
        ms1, ms2, md = r.randrange(32) & ~(G - 1), r.randrange(32) & ~(G - 1), r.randrange(8)
        self.fill(c, case, False, ms1, t1, G)
        self.fill(c, case, False, ms2, t2, G)
        self.fill(c, case, True, md, td)
        rm, sat = self.rm_choice(), r.getrandbits(1)
        case.frm = c.frm = self.frm_choice()
        case.insn = (enc_mm("mmaccn", md, ms1, ms2, td, t1, t2, rm, sat), 8)
        case.dump = [(True, md)]
        self.finish(c, case, lambda: mm(c, "mmaccn", md, ms1, ms2, td, t1, t2, rm, sat, 0))

    def b_mmaccs(self):
        r = self.r
        case, c = Case("mmaccs"), self.ctx()
        if r.random() < 0.5:
            t1 = t2 = T["e2m1"]
        else:
            t1, t2 = T[self.pick(["e2m3", "e3m2", "e4m3", "e5m2"])], T[self.pick(["e2m3", "e3m2", "e4m3", "e5m2"])]
        td, w = T["fp32"], ti(t1).w
        kcs = [k for k in range(6) if 16 <= (1 << k) * w <= 64]
        kc = self.pick(kcs)
        G = (1 << kc) * w // 16
        bs, ss = r.getrandbits(1), r.getrandbits(1)
        K = (1 << kc) * self.RLEN // 16
        nb = (K + 31) // 32
        rmax = max(0, (self.N - nb) // nb)
        r1 = r.randrange(0, min(3, rmax) + 1) if r.random() < 0.9 else r.randrange(4)
        r2 = r.randrange(0, min(3, rmax) + 1) if r.random() < 0.9 else r.randrange(4)
        ms1 = r.randrange(4, 32) & ~(G - 1)
        ms2 = r.randrange(4, 32) & ~(G - 1)
        md = r.randrange(8)
        self.fill(c, case, False, ms1, t1, G)
        self.fill(c, case, False, ms2, t2, G)
        for sreg in ((2, 3) if ss else (0, 1)):
            self.fill(c, case, False, sreg, T["e8m0"])
            if r.random() < 0.1:        # an occasional NaN scale
                o = Opnd(False, sreg, 8)
                c.m.set(o, r.randrange(self.N), r.randrange(self.RLEN // 8), 0xff)
                case.init[-1] = (False, sreg, bytes(c.m.mreg[sreg]))
        self.fill(c, case, True, md, td)
        rm, sat = self.rm_choice(), r.getrandbits(1)
        case.frm = c.frm = self.frm_choice()
        case.insn = (enc_mm("mmaccs", md, ms1, ms2, td, t1, t2, rm, sat, kc, bs, ss, r1, r2), 8)
        case.dump = [(True, md)]
        self.finish(c, case, lambda: mm(c, "mmaccs", md, ms1, ms2, td, t1, t2, rm, sat, kc, bs, ss, r1, r2))

    def b_mcvt(self):
        r = self.r
        case, c = Case("mcvt"), self.ctx()
        op = r.randrange(4)
        names = [t.name for t in TYPES.values()]
        t1, td = T[self.pick(names)], T[self.pick(names)]
        if r.random() < 0.03:
            td = r.randrange(32)
        d_m, s_m = op in (0, 1), op in (0, 2)
        kc = 0
        if d_m and s_m:
            wmax = max(ti(t1).w, ti(td).w if td in TYPES else 16)
            kc = self.pick([k for k in range(6) if (1 << k) * wmax <= 64 and (k == 0 or wmax <= 16)] or [0])
        parts = 16 * self.N // self.RLEN

        def idx_for(is_m, t):
            w = ti(t).w if t in TYPES else 16
            if is_m:
                return r.randrange(16 // w) if (kc == 0 and w < 16) else 0
            return 0 if not (d_m or s_m) else r.randrange(parts)
        s1, sd = idx_for(s_m, t1), idx_for(d_m, td)
        if r.random() < 0.03:
            s1 = r.randrange(8)

        def reg_for(is_m, t):
            w = ti(t).w if t in TYPES else 16
            if is_m:
                G = max(1, (1 << kc) * w // 16)
                return r.randrange(32) & ~(min(G, 4) - 1), min(G, 4)
            reg = r.randrange(8)
            return (reg & ~1 if w == 64 else reg), 1
        ms1, g1 = reg_for(s_m, t1)
        md, gd = reg_for(d_m, td)
        for is_m, reg, g, t in ((s_m, ms1, g1, t1), (d_m, md, gd, td)):
            tt = t if t in TYPES else T["uint8"]
            if is_m:
                self.fill(c, case, False, reg, tt, g)
            elif ti(tt).w == 64:
                self.fill_acc64(c, case, reg, tt)
            else:
                self.fill(c, case, True, reg, tt)
        rm = self.rm_choice()
        sat = r.getrandbits(1)
        case.frm = c.frm = self.frm_choice()
        case.insn = (enc_mcvt(op, md, ms1, td, t1, rm, sat, kc, s1, sd), 8)
        if d_m:
            case.dump = [(False, md + k) for k in range(gd) if md + k < 32]
        else:
            case.dump = [(True, md)] + ([(True, md + 1)] if td in TYPES and ti(td).w == 64 and md + 1 < 8 else [])
        self.finish(c, case, lambda: mcvt(c, op, md, ms1, td, t1, rm, sat, kc, s1, sd))

    def b_ew(self, acc=False):
        r = self.r
        case, c = Case("ew.acc" if acc else "ew"), self.ctx()
        if acc:
            fn = self.pick(["madd", "mmul", "msmul", "mmul2exp", "mmax", "mmin"])
            td = T[self.pick(["int32", "uint32", "fp32"] if fn not in ("msmul",) else ["int32"])]
            forms = {"madd": [0, 4, 6, 7], "mmul": [0, 1, 2, 6, 7], "msmul": [1, 2, 6, 7],
                     "mmul2exp": [1, 2, 6, 7], "mmax": [1, 2], "mmin": [1, 2]}[fn]
        else:
            fn = self.pick(list(FN))
            if fn in BIT or fn == "mrol":
                td = T[self.pick(["uint2", "uint4", "uint8", "uint16", "uint32", "uint64"])]
            elif fn == "msmul":
                td = T[self.pick(["int2", "int4", "int8", "int16", "int32", "int64"])]
            elif fn in ("mexp2", "mrec", "mrsqrt"):
                td = T[self.pick(["fp16", "bf16", "fp32"])]
            elif fn == "mfma":
                td = T[self.pick(["e2m1", "e2m3", "e3m2", "e4m3", "e5m2", "fp16", "bf16", "fp32", "fp64"])]
            else:
                td = T[self.pick([t.name for t in TYPES.values() if t.name not in ("e8m0", "tf32")])]
            forms = [0] if (fn in UNARY or fn in BIT) else [0, 1, 2]
        form = self.pick(forms) if r.random() < 0.95 else r.randrange(8)
        t1 = td
        if fn in CMP:
            td = int_type(ti(t1).w, False)
        t2 = t1
        if fn == "mmul2exp":
            t2 = int_type(ti(t1).w, True)
        if acc and fn == "madd" and form == 4:
            t2 = T[self.pick([t.name for t in TYPES.values() if converts_exactly(t.code, t1)])]
        if acc and form in (6, 7):
            t2 = T["int32"] if fn == "mmul2exp" else t1
        if fn in UNARY:
            t2 = 0
        if r.random() < 0.02:
            t2 = r.randrange(32)
        md, ms1 = (r.randrange(8), r.randrange(8)) if acc else (r.randrange(32), r.randrange(32))
        if acc:
            self.fill(c, case, True, ms1, t1)
            if md != ms1:
                self.fill(c, case, True, md, t1)
        else:
            self.fill(c, case, False, ms1, t1)
            if md != ms1:
                self.fill(c, case, False, md, td)
        f20, f2, s2 = 0, 0, 0
        sat = r.getrandbits(1) if r.random() < 0.5 else (1 if fn == "msmul" or td in (T["e2m1"], T["e2m3"], T["e3m2"]) else 0)
        if fn in UNARY:
            pass
        elif form == 0:
            f20 = r.randrange(8) if acc else r.randrange(32)
            if f20 not in (md, ms1):
                self.fill(c, case, acc, f20, t2 if t2 in TYPES else T["uint8"])
        elif form == 1:
            w2 = ti(t2).w if t2 in TYPES else 8
            f20 = self.xreg(c, case, gen_elem(t2, r) if t2 in TYPES and r.random() < 0.8 else r.getrandbits(64))
            if fn == "mmul2exp" and r.random() < 0.7:
                c.x[f20] = case.x[f20] = r.randint(-(ti(t1).w + 3), ti(t1).w + 3) & mask(64)
        elif form == 2:
            imm = r.randrange(128)
            f20, f2 = imm & 31, imm >> 5
        elif form == 4:
            w2 = ti(t2).w if t2 in TYPES else 16
            G = 2 if w2 == 32 else 1
            f20 = r.randrange(32) & ~(G - 1)
            if w2 < 16:
                s2 = r.randrange(16 // w2)
            self.fill(c, case, False, f20, t2, G)
        elif form in (6, 7):
            f20 = r.randrange(32) & ~1
            self.fill(c, case, False, f20, t2 if t2 in TYPES else T["int32"], 2)
        if fn == "mmul2exp" and form == 0 and not acc and f20 not in (md, ms1):
            o = Opnd(False, f20, ti(t2).w)
            for row in range(self.N):
                for col in range(self.RLEN // ti(t2).w):
                    c.m.set(o, row, col, r.randint(-(ti(t1).w + 3), ti(t1).w + 3) & mask(ti(t2).w))
            case.init = [i for i in case.init if not (not i[0] and i[1] == f20)] + [(False, f20, bytes(c.m.mreg[f20]))]
        mod = r.getrandbits(1) if fn == "mmul2exp" and not ti(t1).fp else 0
        fp = ti(td).fp or (ti(t1).fp if fn in CMP else False)
        rm = self.rm_choice() if fp and fn not in ("mmin", "mmax", "mneg", "mabs", "mexp2", "mrec", "mrsqrt") and fn not in CMP \
            else (r.randrange(7) if fn in ("msmul", "mmul2exp") else (0 if r.random() < 0.95 else 1))
        case.frm = c.frm = self.frm_choice()
        case.insn = (enc_ew(fn, int(acc), md, ms1, f20, td, t1, t2, rm, sat, form, s2, f2, mod), 8)
        case.dump = [(acc, md)]
        self.finish(c, case, lambda: ew(c, fn, int(acc), md, ms1, f20, td, t1, t2, rm, sat, form, s2, f2, mod))

    def b_status(self):
        """TS or FS Off makes Ztt instructions illegal."""
        case, c = Case("status"), self.ctx()
        if self.r.getrandbits(1):
            case.ts_off = True
            md = self.r.randrange(8)
            self.fill(c, case, True, md, T["uint32"])
            case.insn = (e32(0x30, md, 0, 0), 4)    # mzero
            case.dump = [(True, md)]
        else:
            case.fs_off = True
            md = self.r.randrange(8)
            self.fill(c, case, True, md, T["fp32"])
            case.insn = (enc_ew("madd", 1, md, md, md, T["fp32"], T["fp32"], T["fp32"], 0, 0, 0), 8)
            case.dump = [(True, md)]
        self.finish(c, case, lambda: req(False))

    def build(self, count):
        b = [(self.b_whole, 3), (self.b_mfill, 2), (self.b_mid, 2), (self.b_mmv, 3), (self.b_mzero, 1),
             (self.b_ls, 14), (lambda: self.b_ls(True), 4), (self.b_mmacc, 14), (self.b_mmacc_short, 5),
             (self.b_mmaccn, 4), (self.b_mmaccs, 6), (self.b_mcvt, 14), (self.b_ew, 20),
             (lambda: self.b_ew(True), 10), (self.b_status, 1)]
        fns = [f for f, w in b for _ in range(w)]
        while len(self.cases) < count:
            self.r.choice(fns)()


# ---------------------------------------------------------------- assembly

def emit(gen, out):
    L = []
    a = L.append
    a("# Generated by ci-tests/ztt/gen_tests.py; do not edit.")
    a("  .section .text.init, \"ax\"")
    a("  .globl _start")
    a("_start:")
    a("  la t0, trap_handler")
    a("  csrw mtvec, t0")
    a("  li t0, 0x2002000            # FS = Initial, TS = Initial")
    a("  csrs mstatus, t0")
    a("  li s11, 0")
    a("  li s8, 0")
    for i, cs in enumerate(gen.cases):
        a("# case %d: %s" % (i, cs.name))
        a("  li s8, %d" % i)
        for k, (acc, reg, img) in enumerate(cs.init):
            a("  la t0, init_%d_%d" % (i, k))
            a("  .4byte 0x%08x" % e32(0x30, reg, TP, 6 if acc else 4))
        if cs.mem:
            a("  la a0, membuf")
            a("  la a1, meminit_%d" % i)
            a("  li a2, %d" % MEMSZ)
            a("  call copy")
        a("  csrwi frm, %d" % cs.frm)
        a("  csrwi fflags, 0")
        for reg, val in sorted(cs.x.items()):
            if isinstance(val, tuple):
                a("  la x%d, membuf + %d" % (reg, val[1]))
            else:
                a("  li x%d, 0x%x" % (reg, val))
        if cs.ts_off:
            a("  li t0, 0x6000000")
            a("  csrc mstatus, t0")
        if cs.fs_off:
            a("  li t0, 0x6000")
            a("  csrc mstatus, t0")
        if cs.trap is not None:
            a("  li s9, %d" % cs.trap)
            a("  li s11, %d" % cs.insn[1])
            a("  li s10, 0")
        bits, n = cs.insn
        a("  .4byte 0x%08x" % (bits & 0xffffffff))
        if n == 8:
            a("  .4byte 0x%08x" % (bits >> 32))
        if cs.ts_off or cs.fs_off:
            a("  li t0, 0x2002000")
            a("  csrs mstatus, t0")
        if cs.trap is not None:
            a("  li t0, 1")
            a("  beq s10, t0, 1f")
            a("  j fail_notrap")
            a("1:")
        a("  la t0, result")
        off = 0
        for acc, reg in cs.dump:
            a("  .4byte 0x%08x" % e32(0x30, reg, TP, 7 if acc else 5))
            size = 4 * gen.N * gen.N if acc else gen.N * gen.RLEN // 8
            a("  addi t0, t0, %d" % size)
            off += size
        a("  frflags t1")
        a("  sw t1, 0(t0)")
        a("  sw zero, 4(t0)")
        if cs.xcheck:
            if gen.xlen == 64:
                a("  sd x%d, 8(t0)" % cs.xcheck[0])
            else:
                a("  sw x%d, 8(t0)" % cs.xcheck[0])
                a("  sw zero, 12(t0)")
        a("  la a0, result")
        a("  la a1, expect_%d" % i)
        a("  li a2, %d" % len(cs.exp))
        a("  call check")
        if cs.mem:
            a("  la a0, membuf")
            a("  la a1, memexp_%d" % i)
            a("  li a2, %d" % MEMSZ)
            a("  call check")
    a("  li a0, %d" % len(gen.cases))
    a("  j pass")
    a(open(__file__.replace("gen_tests.py", "harness.S")).read())
    a("  .data")
    a("  .balign 64")
    a("membuf: .zero %d" % MEMSZ)
    a("result: .zero %d" % (4 * 8 * gen.N * gen.N + 64 * gen.N * gen.RLEN // 8 + 64))

    def data(label, bs):
        a("  .balign 8")
        a("%s:" % label)
        for k in range(0, len(bs), 16):
            a("  .byte " + ",".join("0x%02x" % x for x in bs[k:k + 16]))
    for i, cs in enumerate(gen.cases):
        for k, (acc, reg, img) in enumerate(cs.init):
            data("init_%d_%d" % (i, k), img)
        data("expect_%d" % i, cs.exp)
        if cs.mem:
            data("meminit_%d" % i, cs.mem[0])
            data("memexp_%d" % i, cs.mem[1])
    out.write("\n".join(L) + "\n")


def main():
    if sys.argv[1] == "--xlen":
        print(XLEN.get(sys.argv[2], 64))
        return
    if sys.argv[1] == "--spike-args":
        N, RLEN, _ = CONFIGS[sys.argv[2]]
        print("--isa=%s --ztt-n=%d --ztt-rlen=%d" % (ISA[sys.argv[2]], N, RLEN))
        return
    cfg, path = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    g = Gen(cfg, seed)
    g.build(count)
    with open(path, "w") as f:
        emit(g, f)
    names = {}
    for cs in g.cases:
        names[cs.name] = names.get(cs.name, 0) + 1
    traps = sum(1 for cs in g.cases if cs.trap is not None)
    print("%s: %d cases (%d trapping): %s" % (cfg, len(g.cases), traps,
                                              ", ".join("%s %d" % kv for kv in sorted(names.items()))))


if __name__ == "__main__":
    main()
