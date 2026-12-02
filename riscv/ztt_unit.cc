// See LICENSE for license details.

#include "ztt_unit.h"
#include "ztt_fp.h"
#include "ztt_encoding.h"
#include "processor.h"
#include "mmu.h"
#include "trap.h"
#include <algorithm>
#include <map>

static inline uint64_t wmask(unsigned w) { return w >= 64 ? ~0ULL : (1ULL << w) - 1; }

static inline uint64_t rd_le(const uint8_t* q, unsigned n)
{
  uint64_t v = 0;
  for (unsigned i = 0; i < n; i++)
    v |= uint64_t(q[i]) << (8 * i);
  return v;
}

static inline void wr_le(uint8_t* q, unsigned n, uint64_t v)
{
  for (unsigned i = 0; i < n; i++)
    q[i] = uint8_t(v >> (8 * i));
}

// ------------------------------------------------------------------ state

void ztt_unit_t::configure(processor_t* proc, unsigned n, unsigned rlen, bool zttc)
{
  p = proc;
  N = n;
  RLEN = rlen;
  R = zttc ? 8 : 4;
  mreg.assign(size_t(32) * mreg_bytes(), 0);
  acc.assign(size_t(8) * acc_bytes(), 0);
}

void ztt_unit_t::reset()
{
  std::fill(mreg.begin(), mreg.end(), 0);
  std::fill(acc.begin(), acc.end(), 0);
}

ztt_caps_t ztt_unit_t::caps() const
{
  ztt_caps_t c;
  c.f = p->extension_enabled('F');
  c.d = p->extension_enabled('D');
  c.zttc = p->extension_enabled(EXT_ZTTC);
  c.zttg = p->extension_enabled(EXT_ZTTG);
  c.zttn = p->extension_enabled(EXT_ZTTN);
  c.fp64mm = p->extension_enabled(EXT_ZTTFP64MM);
  c.fp32fp64mm = p->extension_enabled(EXT_ZTTFP32FP64MM);
  c.i16i64mm = p->extension_enabled(EXT_ZTTI16I64MM);
  c.xofp8 = p->extension_enabled(EXT_ZTTXOFP8FP32MM);
  c.xofp4 = p->extension_enabled(EXT_ZTTXOFP4FP32MM);
  c.xnofp8 = p->extension_enabled(EXT_ZTTXNOFP8FP32MM);
  c.xnofp4 = p->extension_enabled(EXT_ZTTXNOFP4FP32MM);
  return c;
}

uint64_t ztt_unit_t::get(const opnd_t& o, unsigned r, unsigned c) const
{
  if (o.is_acc) {
    unsigned a = o.reg, cc = o.idx * (RLEN / 16) + c;
    if (o.w == 64) {
      if (cc >= N / 2) {
        a++;
        cc -= N / 2;
      }
      return rd_le(&acc[size_t(a) * acc_bytes() + (size_t(r) * N + 2 * cc) * 4], 8);
    }
    return rd_le(&acc[size_t(a) * acc_bytes() + (size_t(r) * N + cc) * 4], 4) & wmask(o.w);
  }
  unsigned reg = o.reg, col = c;
  if (o.g == 0) {
    col = o.idx * (RLEN / 16) + c;
  } else {
    unsigned per = RLEN / o.w;
    reg += c / per;
    col = c % per;
  }
  size_t bit = size_t(col) * o.w;
  const uint8_t* row = &mreg[size_t(reg) * mreg_bytes() + size_t(r) * (RLEN / 8)];
  if (o.w < 8)
    return (row[bit / 8] >> (bit % 8)) & wmask(o.w);
  return rd_le(row + bit / 8, o.w / 8);
}

void ztt_unit_t::set(const opnd_t& o, unsigned r, unsigned c, uint64_t v)
{
  if (o.is_acc) {
    unsigned a = o.reg, cc = o.idx * (RLEN / 16) + c;
    if (o.w == 64) {
      if (cc >= N / 2) {
        a++;
        cc -= N / 2;
      }
      wr_le(&acc[size_t(a) * acc_bytes() + (size_t(r) * N + 2 * cc) * 4], 8, v);
      return;
    }
    // A narrower value occupies the low bits; the others are written as zero.
    wr_le(&acc[size_t(a) * acc_bytes() + (size_t(r) * N + cc) * 4], 4, v & wmask(o.w));
    return;
  }
  unsigned reg = o.reg, col = c;
  if (o.g == 0) {
    col = o.idx * (RLEN / 16) + c;
  } else {
    unsigned per = RLEN / o.w;
    reg += c / per;
    col = c % per;
  }
  size_t bit = size_t(col) * o.w;
  uint8_t* row = &mreg[size_t(reg) * mreg_bytes() + size_t(r) * (RLEN / 8)];
  if (o.w < 8) {
    uint8_t m = uint8_t(wmask(o.w) << (bit % 8));
    row[bit / 8] = uint8_t((row[bit / 8] & ~m) | ((v << (bit % 8)) & m));
    return;
  }
  wr_le(row + bit / 8, o.w / 8, v);
}

// ------------------------------------------------------------------ checks

struct ztt_unit_t::ctx_t {
  ztt_unit_t& u;
  processor_t* p;
  state_t* s;
  uint64_t bits;
  unsigned xlen;
  bool fp_named = false;
  uint8_t flags = 0;

  ctx_t(ztt_unit_t& unit, insn_t insn)
    : u(unit), p(unit.p), s(unit.p->get_state()), bits(insn.bits()), xlen(unit.p->get_xlen()) {}

  // Zl instructions report their first XLEN bits as the tval.
  [[noreturn]] void illegal() const
  {
    throw trap_illegal_instruction(xlen == 32 ? bits & 0xffffffffULL : bits);
  }
  void req(bool cond) const { if (!cond) illegal(); }
  unsigned f(unsigned lo, unsigned len) const { return unsigned((bits >> lo) & ((1ULL << len) - 1)); }
  reg_t xmask() const { return xlen == 32 ? 0xffffffffULL : ~0ULL; }
  reg_t x(unsigned n) const
  {
    req(!(p->extension_enabled('E') && n >= 16));
    return s->XPR[n] & xmask();
  }
  void need_ts() const
  {
    req(p->extension_enabled(EXT_ZTTE) && s->sstatus->enabled(SSTATUS_TS));
  }
  // An instruction that names a floating-point datatype needs F (D for FP64)
  // and FS, and accrues fflags.
  void need_fp(unsigned t)
  {
    if (!ztt_is_fp(t))
      return;
    req(p->extension_enabled('F') && s->sstatus->enabled(SSTATUS_FS));
    if (t == ZTT_FP64)
      req(p->extension_enabled('D'));
    fp_named = true;
  }
  // rm: integer encodings when all datatypes are integers, else FP encodings.
  unsigned rounding(bool all_int, bool int_dest, unsigned rm) const
  {
    if (all_int) {
      req(rm != 7);
      return rm;
    }
    if (rm == 7) {
      rm = unsigned(s->frm->read());
      req(rm < 5);
    }
    req(rm != 6);
    if (int_dest)
      req(rm != ZTT_ROD);
    return rm;
  }
  void finish(bool dirty)
  {
    if (dirty)
      s->sstatus->dirty(SSTATUS_TS);
    if (fp_named && flags)
      s->fflags->write(s->fflags->read() | flags);
  }
};

// ------------------------------------------------------------------ simple instructions

void ztt_unit_t::exec_mzero(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  unsigned md = c.f(7, 5);
  c.req(md < R);
  std::fill_n(acc_image(md), acc_bytes(), 0);
  c.finish(true);
}

void ztt_unit_t::exec_mdiscard(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  const reg_t initial = SSTATUS_TS & (SSTATUS_TS >> 1);
  c.s->mstatus->write((c.s->mstatus->read() & ~reg_t(MSTATUS_TS)) | initial);
  if (c.s->v)
    c.s->vsstatus->write((c.s->vsstatus->read() & ~reg_t(SSTATUS_TS)) | initial);
}

void ztt_unit_t::exec_whole(insn_t insn, bool store, bool accum)
{
  ctx_t c(*this, insn);
  c.need_ts();
  unsigned md = c.f(7, 5);
  if (accum)
    c.req(md < R);
  reg_t base = c.x(c.f(15, 5));
  unsigned n = accum ? acc_bytes() : mreg_bytes();
  uint8_t* img = accum ? acc_image(md) : mreg_image(md);
  mmu_t* mmu = p->get_mmu();
  if (store) {
    for (unsigned i = 0; i < n; i++)
      mmu->store<uint8_t>((base + i) & c.xmask(), img[i]);
    c.finish(false);
    return;
  }
  std::vector<uint8_t> buf(n);
  for (unsigned i = 0; i < n; i++)
    buf[i] = mmu->load<uint8_t>((base + i) & c.xmask());
  std::copy(buf.begin(), buf.end(), img);
  c.finish(true);
}

void ztt_unit_t::exec_mfill(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  unsigned w = 8u << c.f(20, 2);
  c.req(!(w == 64 && c.xlen == 32));
  uint64_t v = c.x(c.f(15, 5)) & wmask(w);
  opnd_t o;
  o.reg = c.f(7, 5);
  o.w = w;
  for (unsigned r = 0; r < N; r++)
    for (unsigned col = 0; col < RLEN / w; col++)
      set(o, r, col, v);
  c.finish(true);
}

void ztt_unit_t::exec_mid(insn_t insn, bool col)
{
  ctx_t c(*this, insn);
  c.need_ts();
  unsigned w = 8u << c.f(22, 2), lg = c.f(20, 2), md = c.f(7, 5);
  c.req(lg != 3);
  unsigned G = 1u << lg;
  if (G > 1)
    c.req(p->extension_enabled(EXT_ZTTG) && md % G == 0);
  opnd_t o;
  o.reg = md;
  o.w = w;
  o.g = G;
  for (unsigned r = 0; r < N; r++)
    for (unsigned k = 0; k < G * RLEN / w; k++)
      set(o, r, k, uint64_t(col ? k : r) & wmask(w));
  c.finish(true);
}

reg_t ztt_unit_t::exec_mmv_x_m(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  unsigned w = 8u << c.f(25, 2);
  c.req(!(w == 64 && c.xlen == 32));
  opnd_t o;
  o.reg = c.f(15, 5);
  o.w = w;
  reg_t k = c.x(c.f(20, 5));
  uint64_t C = RLEN / w;
  if (k >= uint64_t(N) * C)
    return 0;
  uint64_t v = get(o, unsigned(k / C), unsigned(k % C));
  return w == 64 ? v : uint64_t(int64_t(v << (64 - w)) >> (64 - w));
}

void ztt_unit_t::exec_mmv_m_x(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  unsigned w = 8u << c.f(25, 2);
  c.req(!(w == 64 && c.xlen == 32));
  opnd_t o;
  o.reg = c.f(7, 5);
  o.w = w;
  uint64_t v = c.x(c.f(15, 5)) & wmask(w);
  reg_t k = c.x(c.f(20, 5));
  uint64_t C = RLEN / w;
  if (k < uint64_t(N) * C)
    set(o, unsigned(k / C), unsigned(k % C), v);
  c.finish(true);
}

// ------------------------------------------------------------------ loads and stores

void ztt_unit_t::exec_ls(insn_t insn)
{
  ctx_t c(*this, insn);
  unsigned op = c.f(25, 4);
  ls_core(c, c.f(7, 5), op & 1, (op >> 1) & 1, (op >> 2) & 1, (op >> 3) & 1, c.f(41, 3), c.f(39, 2));
}

void ztt_unit_t::exec_ls_short(insn_t insn)
{
  ctx_t c(*this, insn);
  unsigned f7 = c.f(25, 7);
  if ((f7 >> 5) == 0) {
    // funct7 = 00 s t shape (ztt-enc32-shape-table)
    static const unsigned es_of[8] = {2, 2, 2, 3, 3, 3, 4, 5};
    static const unsigned lg_of[8] = {0, 1, 2, 0, 1, 2, 1, 2};
    unsigned shape = f7 & 7;
    ls_core(c, c.f(7, 5), (f7 >> 4) & 1, (f7 >> 3) & 1, false, false, es_of[shape], lg_of[shape]);
  } else {
    // funct7 = 010 s t ew
    ls_core(c, c.f(7, 5), (f7 >> 3) & 1, (f7 >> 2) & 1, true, false, (f7 & 3) + 2, 0);
  }
}

void ztt_unit_t::ls_core(ctx_t& c, unsigned md, bool store, bool trans, bool accum,
                         bool partial, unsigned es, unsigned lg)
{
  c.need_ts();
  c.req(es != 7);
  const unsigned wm = es == 6 ? 6 : (2u << es);   // bits of an element in memory
  const unsigned wr = es == 6 ? 8 : wm;           // bits of an element in the register
  opnd_t o;
  unsigned C;
  if (accum) {
    c.req(es != 0 && es != 6);
    if (wm == 64)
      c.req(caps().acc64() && md % 2 == 0);
    c.req(md < R && lg == 0);
    o.is_acc = true;
    o.reg = md;
    o.w = wm;
    C = N;
  } else {
    c.req(lg != 3);
    unsigned G = 1u << lg;
    if (G > 1)
      c.req(p->extension_enabled(EXT_ZTTG) && md % G == 0);
    c.req(!(trans && es == 6));   // the transposing forms are reserved for p6
    o.reg = md;
    o.w = wr;
    o.g = G;
    C = G * RLEN / wr;
  }

  reg_t base = c.x(c.f(15, 5));
  reg_t d = c.x(c.f(20, 5));
  uint64_t ld = d;
  unsigned rows = N, cols = C;
  if (partial) {
    uint64_t nr, nc;
    if (c.xlen == 64) {
      ld = d & 0xffffffffULL;
      nr = (d >> 32) & 0xffff;
      nc = (d >> 48) & 0xffff;
    } else {
      ld = d & 0xffff;
      nr = (d >> 16) & 0xff;
      nc = (d >> 24) & 0xff;
    }
    if (nr != 0 && nr < rows)
      rows = unsigned(nr);
    if (nc != 0 && nc < cols)
      cols = unsigned(nc);
  }

  // Alignment (ztt-memory-alignment), decided before any access.
  bool misaligned = wm >= 8 ? (base % (wm / 8)) != 0 : ((ld * wm) & 7) != 0;
  if (misaligned) {
    if (store)
      throw trap_store_address_misaligned(c.s->v, base, 0, 0);
    throw trap_load_address_misaligned(c.s->v, base, 0, 0);
  }

  // A partial store of elements narrower than 8 bits writes whole bytes.
  if (store && partial && wm < 8) {
    unsigned m = wm == 6 ? 4 : 8 / wm;
    if (trans)
      rows = std::min((rows + m - 1) / m * m, N);
    else
      cols = std::min((cols + m - 1) / m * m, C);
  }

  const uint64_t row_bytes = uint64_t((ztt_u128(ld) * wm) / 8);
  auto locate = [&](unsigned r, unsigned k, reg_t& addr, unsigned& bit) {
    uint64_t dd = trans ? k : r, kk = trans ? r : k;
    if (wm >= 8) {
      addr = base + (dd * ld + kk) * (wm / 8);
      bit = 0;
    } else {
      addr = base + dd * row_bytes + (kk * wm) / 8;
      bit = unsigned((kk * wm) % 8);
    }
    addr &= c.xmask();
  };

  mmu_t* mmu = p->get_mmu();
  if (store) {
    std::map<reg_t, uint8_t> bytes;
    for (unsigned r = 0; r < rows; r++) {
      for (unsigned k = 0; k < cols; k++) {
        reg_t addr;
        unsigned bit;
        locate(r, k, addr, bit);
        uint64_t v = get(o, r, k);
        switch (wm) {
          case 8:  mmu->store<uint8_t>(addr, uint8_t(v)); break;
          case 16: mmu->store<uint16_t>(addr, uint16_t(v)); break;
          case 32: mmu->store<uint32_t>(addr, uint32_t(v)); break;
          case 64: mmu->store<uint64_t>(addr, v); break;
          default:
            v &= wmask(wm);
            bytes[addr] |= uint8_t(v << bit);
            if (bit + wm > 8)
              bytes[(addr + 1) & c.xmask()] |= uint8_t(v >> (8 - bit));
            break;
        }
      }
    }
    for (auto& b : bytes)
      mmu->store<uint8_t>(b.first, b.second);
    c.finish(false);
    return;
  }

  // Every element is read before any is written: a load that raises an
  // exception leaves the destination unchanged.
  std::vector<uint64_t> vals(size_t(N) * C, 0);
  for (unsigned r = 0; r < rows; r++) {
    for (unsigned k = 0; k < cols; k++) {
      reg_t addr;
      unsigned bit;
      locate(r, k, addr, bit);
      uint64_t v;
      switch (wm) {
        case 8:  v = mmu->load<uint8_t>(addr); break;
        case 16: v = mmu->load<uint16_t>(addr); break;
        case 32: v = mmu->load<uint32_t>(addr); break;
        case 64: v = mmu->load<uint64_t>(addr); break;
        default:
          v = mmu->load<uint8_t>(addr) >> bit;
          if (bit + wm > 8)
            v |= uint64_t(mmu->load<uint8_t>((addr + 1) & c.xmask())) << (8 - bit);
          v &= wmask(wm);
          break;
      }
      vals[size_t(r) * C + k] = v;
    }
  }
  for (unsigned r = 0; r < N; r++)
    for (unsigned k = 0; k < C; k++)
      set(o, r, k, vals[size_t(r) * C + k]);
  c.finish(true);
}

// ------------------------------------------------------------------ matrix multiply

enum { MM_MMACC = 0, MM_MMACCN = 1, MM_MMACCS = 2 };

void ztt_unit_t::exec_mmacc(insn_t insn)
{
  ctx_t c(*this, insn);
  mm_core(c, c.f(7, 5), c.f(15, 5), c.f(20, 5), c.f(39, 5), c.f(48, 5), c.f(53, 5),
          c.f(44, 3), c.f(47, 1), c.f(58, 3), MM_MMACC, 0);
}

void ztt_unit_t::exec_mmaccn(insn_t insn)
{
  ctx_t c(*this, insn);
  mm_core(c, c.f(7, 5), c.f(15, 5), c.f(20, 5), c.f(39, 5), c.f(48, 5), c.f(53, 5),
          c.f(44, 3), c.f(47, 1), 0, MM_MMACCN, 0);
}

void ztt_unit_t::exec_mmaccs(insn_t insn)
{
  ctx_t c(*this, insn);
  // mx: bs, ss, r1, r2 (ztt-ops-mmaccs)
  unsigned mx = c.f(25, 1) | (c.f(63, 1) << 1) | (c.f(37, 2) << 2) | (c.f(61, 2) << 4);
  mm_core(c, c.f(7, 5), c.f(15, 5), c.f(20, 5), c.f(39, 5), c.f(48, 5), c.f(53, 5),
          c.f(44, 3), c.f(47, 1), c.f(58, 3), MM_MMACCS, mx);
}

void ztt_unit_t::exec_mmacc_short(insn_t insn, bool n)
{
  ctx_t c(*this, insn);
  // ztt-enc32-mm-table
  static const unsigned tc_t1[16] = {ZTT_INT8, ZTT_UINT8, ZTT_INT8, ZTT_UINT8, ZTT_INT16, ZTT_INT4, ZTT_UINT4, ZTT_INT2,
                                     ZTT_BF16, ZTT_FP16, ZTT_FP32, ZTT_TF32, ZTT_E4M3, ZTT_E4M3, ZTT_E2M1, 0};
  static const unsigned tc_t2[16] = {ZTT_INT8, ZTT_INT8, ZTT_UINT8, ZTT_UINT8, ZTT_INT16, ZTT_INT4, ZTT_INT4, ZTT_INT2,
                                     ZTT_BF16, ZTT_FP16, ZTT_FP32, ZTT_TF32, ZTT_E4M3, ZTT_E5M2, ZTT_E2M1, 0};
  static const unsigned tc_td[16] = {ZTT_INT32, ZTT_INT32, ZTT_INT32, ZTT_UINT32, ZTT_INT32, ZTT_INT32, ZTT_INT32, ZTT_INT32,
                                     ZTT_FP32, ZTT_FP32, ZTT_FP32, ZTT_FP32, ZTT_FP32, ZTT_FP32, ZTT_FP32, 0};
  c.need_ts();
  unsigned tc = c.f(25, 4), lg = c.f(10, 2);
  c.req(tc != 15 && lg != 3);
  if (n)
    c.req(tc >= 8 && tc <= 11);
  unsigned t1 = tc_t1[tc], t2 = tc_t2[tc], td = tc_td[tc];
  unsigned G = 1u << lg, w = ztt_width(t1);
  unsigned rm = ztt_is_fp(td) ? 7 : 0;
  if (n) {
    c.req(G == std::max(1u, w / 16));
    mm_core(c, c.f(7, 3), c.f(15, 5), c.f(20, 5), td, t1, t2, rm, false, 0, MM_MMACCN, 0);
    return;
  }
  // Both sources in groups of G: K = G * RLEN / w = 2^kc * RLEN / 16.
  c.req(G * 16 >= w);
  unsigned ratio = G * 16 / w, kc = 0;
  while ((1u << kc) < ratio)
    kc++;
  mm_core(c, c.f(7, 3), c.f(15, 5), c.f(20, 5), td, t1, t2, rm, false, kc, MM_MMACC, 0);
}

void ztt_unit_t::mm_core(ctx_t& c, unsigned md, unsigned ms1, unsigned ms2,
                         unsigned td, unsigned t1, unsigned t2, unsigned rm, bool sat,
                         unsigned kc, int kind, unsigned mx)
{
  c.need_ts();
  const ztt_caps_t cp = caps();
  const bool bs = mx & 1, ss = (mx >> 1) & 1;
  const unsigned r1 = (mx >> 2) & 3, r2 = (mx >> 4) & 3;
  bool ok = kind == MM_MMACC ? ztt_mmacc_supported(t1, t2, td, cp)
          : kind == MM_MMACCN ? cp.zttn && ztt_mmaccn_supported(t1, t2, td)
          : ztt_mmaccs_supported(t1, t2, td, bs, cp);
  c.req(ok);
  c.need_fp(td);
  c.need_fp(t1);
  c.need_fp(t2);

  const unsigned w1 = ztt_width(t1), w2 = ztt_width(t2);
  unsigned G1, G2, K;
  if (kind == MM_MMACCN) {
    G1 = std::max(1u, w1 / 16);
    G2 = std::max(1u, w2 / 16);
    K = N;
  } else {
    c.req(kc <= 5);
    unsigned s1 = (1u << kc) * w1, s2 = (1u << kc) * w2;
    // G < 1 would be a slot, which a matrix multiply does not take.
    c.req(s1 >= 16 && s1 <= 64 && s2 >= 16 && s2 <= 64);
    if (kc != 0)
      c.req(w1 <= 16 && w2 <= 16);
    G1 = s1 / 16;
    G2 = s2 / 16;
    K = (1u << kc) * (RLEN / 16);
  }
  if (G1 > 1 || G2 > 1)
    c.req(cp.zttg);
  c.req(ms1 % G1 == 0 && ms2 % G2 == 0);
  c.req(md < R);
  if (ztt_width(td) == 64)
    c.req(md % 2 == 0);
  unsigned rmd = 0;
  if (ztt_is_int(td))
    c.req(rm == 0 && !sat);
  else
    rmd = c.rounding(false, false, rm);
  const unsigned nblk32 = (K + 31) / 32;
  if (kind == MM_MMACCS)
    c.req(r1 * nblk32 + nblk32 - 1 <= N - 1 && r2 * nblk32 + nblk32 - 1 <= N - 1);

  opnd_t A, B, Cm;
  A.reg = ms1; A.w = w1; A.g = G1;
  B.reg = ms2; B.w = w2; B.g = G2;
  Cm.is_acc = true; Cm.reg = md; Cm.w = ztt_width(td);

  std::vector<uint64_t> res(size_t(N) * N);
  // B is read as b(j, k): by rows for mmacc, by columns for mmaccn.
  auto b_at = [&](unsigned j, unsigned k) { return kind == MM_MMACCN ? get(B, k, j) : get(B, j, k); };

  if (ztt_is_int(td)) {
    std::vector<ztt_i128> av(size_t(N) * K), bv(size_t(N) * K);
    for (unsigned i = 0; i < N; i++)
      for (unsigned k = 0; k < K; k++) {
        av[size_t(i) * K + k] = ztt_int_value(t1, get(A, i, k));
        bv[size_t(i) * K + k] = ztt_int_value(t2, b_at(i, k));
      }
    for (unsigned i = 0; i < N; i++)
      for (unsigned j = 0; j < N; j++) {
        ztt_i128 s = ztt_int_value(td, get(Cm, i, j));
        for (unsigned k = 0; k < K; k++)
          s += av[size_t(i) * K + k] * bv[size_t(j) * K + k];
        res[size_t(i) * N + j] = ztt_int_fit(td, s, false);   // modulo 2^n
      }
  } else {
    // (P, psm, rnd) = (1, 0, xct): each sub-dot-product of W products is
    // exact, and C <- round_rm(C + S) once per sub-dot-product.
    const unsigned wmax = std::max(w1, w2);
    const unsigned W = wmax >= 16 ? 1 : 16 / wmax;
    std::vector<float128_t> av(size_t(N) * K), bv(size_t(N) * K);
    for (unsigned i = 0; i < N; i++)
      for (unsigned k = 0; k < K; k++) {
        av[size_t(i) * K + k] = ztt_f128_from_bits(t1, get(A, i, k));
        bv[size_t(i) * K + k] = ztt_f128_from_bits(t2, b_at(i, k));
      }
    const unsigned bsz = bs ? 16 : 32;
    opnd_t SA, SB;   // scale registers, of E8M0 elements
    SA.reg = ss ? 2 : 0; SA.w = 8;
    SB.reg = SA.reg + 1; SB.w = 8;
    auto scale_at = [&](const opnd_t& sr, unsigned rsel, unsigned row, unsigned k) {
      unsigned srow = rsel * nblk32 + k / 32;
      unsigned scol = row + ((bs && (k % 32) >= 16) ? N : 0);
      return unsigned(get(sr, srow, scol));
    };
    const uint64_t cnan = ztt_tinfo(td).canon_nan;
    for (unsigned i = 0; i < N; i++)
      for (unsigned j = 0; j < N; j++) {
        uint64_t cb = get(Cm, i, j);
        float128_t cf = ztt_f128_from_bits(td, cb);
        float128_t scale{};
        for (unsigned k0 = 0; k0 < K; k0 += W) {
          float128_t S = ztt_f128_mul(av[size_t(i) * K + k0], bv[size_t(j) * K + k0], c.flags);
          for (unsigned t = 1; t < W && k0 + t < K; t++)
            S = ztt_f128_add(S, ztt_f128_mul(av[size_t(i) * K + k0 + t], bv[size_t(j) * K + k0 + t], c.flags), rmd, c.flags);
          if (kind == MM_MMACCS) {
            if (k0 % bsz == 0) {
              unsigned ea = scale_at(SA, r1, i, k0), eb = scale_at(SB, r2, j, k0);
              if (ea == 0xff || eb == 0xff) {
                // A NaN scale: C is the canonical NaN, and the products of this
                // and the later blocks raise no flags.
                cb = cnan;
                break;
              }
              ztt_xval sv;
              sv.cls = ztt_xval::NUM;
              sv.sig = 1;
              sv.exp = int32_t(ea) + int32_t(eb) - 254;
              uint64_t sbits = ztt_encode(ZTT_FP32, sv, rmd, sat, c.flags);
              scale = ztt_f128_from_bits(ZTT_FP32, sbits);
            }
            S = ztt_f128_mul(S, scale, c.flags);   // exact: rnd = xct
            if (sat && ztt_f128_isinf(S))
              S = ztt_to_f128(ztt_max_finite(ZTT_FP32, S.v[1] >> 63));
          }
          float128_t sum = ztt_f128_add(cf, S, rmd, c.flags);
          cb = ztt_round_f128(td, sum, rmd, sat, c.flags);
          cf = ztt_f128_from_bits(td, cb);
        }
        res[size_t(i) * N + j] = cb;
      }
  }
  for (unsigned i = 0; i < N; i++)
    for (unsigned j = 0; j < N; j++)
      set(Cm, i, j, res[size_t(i) * N + j]);
  c.finish(true);
}

// ------------------------------------------------------------------ conversions

void ztt_unit_t::exec_mcvt(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  const ztt_caps_t cp = caps();
  unsigned op = c.f(25, 2);
  bool d_m = op == 0 || op == 1, s_m = op == 0 || op == 2;
  unsigned md = c.f(7, 5), ms1 = c.f(15, 5), td = c.f(39, 5), rm = c.f(44, 3), sat = c.f(47, 1);
  unsigned t1 = c.f(48, 5), s1 = c.f(53, 3), kc = c.f(58, 3), sd = c.f(61, 3);
  c.req(ztt_mcvt_supported(t1, td, cp));
  c.need_fp(t1);
  c.need_fp(td);
  c.req(kc <= 5);
  if (!(d_m && s_m))
    c.req(kc == 0);
  const bool both_acc = !d_m && !s_m;

  auto operand = [&](bool is_m, unsigned reg, unsigned t, unsigned idx) {
    opnd_t o;
    o.reg = reg;
    o.w = ztt_width(t);
    if (is_m) {
      unsigned g8 = ztt_g8(kc, o.w);
      if (g8 < 8) {             // a slot
        c.req(kc == 0 && idx < 16 / o.w);
        o.g = 0;
        o.idx = idx;
      } else {
        unsigned G = g8 / 8;
        c.req(G <= 4);
        if (o.w > 16)
          c.req(kc == 0);
        if (G > 1)
          c.req(cp.zttg);
        c.req(reg % G == 0 && idx == 0);
        o.g = G;
      }
    } else {
      o.is_acc = true;
      c.req(reg < R);
      if (o.w == 64)
        c.req(reg % 2 == 0);
      // A part index beyond the register is UNSPECIFIED; it traps here.
      c.req(both_acc ? idx == 0 : idx < 16 * N / RLEN);
      o.idx = idx;
    }
    return o;
  };
  opnd_t dst = operand(d_m, md, td, sd);
  opnd_t src = operand(s_m, ms1, t1, s1);

  if (ztt_is_fp(t1) && ztt_is_int(td))
    c.req(sat);
  if (td == ZTT_E2M1 || td == ZTT_E2M3 || td == ZTT_E3M2)
    c.req(sat);
  unsigned rmd = c.rounding(ztt_is_int(t1) && ztt_is_int(td), ztt_is_int(td), rm);

  unsigned C = (d_m || s_m) ? (1u << kc) * (RLEN / 16) : N;
  std::vector<uint64_t> res(size_t(N) * C);
  for (unsigned r = 0; r < N; r++)
    for (unsigned k = 0; k < C; k++)
      res[size_t(r) * C + k] = ztt_convert(td, t1, get(src, r, k), rmd, sat, c.flags);
  for (unsigned r = 0; r < N; r++)
    for (unsigned k = 0; k < C; k++)
      set(dst, r, k, res[size_t(r) * C + k]);
  c.finish(true);
}

// ------------------------------------------------------------------ elementwise

static unsigned bitlen128(ztt_u128 x)
{
  unsigned n = 0;
  while (x) {
    n++;
    x >>= 1;
  }
  return n;
}

// Compares two values that are not NaN: -1, 0, or 1, with -0 equal to +0.
static int xcmp(const ztt_xval& a, const ztt_xval& b)
{
  auto sgn = [](const ztt_xval& v) { return v.cls == ztt_xval::ZERO ? 0 : (v.sign ? -1 : 1); };
  int sa = sgn(a), sb = sgn(b);
  if (sa != sb)
    return sa < sb ? -1 : 1;
  if (sa == 0)
    return 0;
  int mag;
  if (a.cls == ztt_xval::INF || b.cls == ztt_xval::INF) {
    mag = (a.cls == ztt_xval::INF) - (b.cls == ztt_xval::INF);
  } else {
    int64_t la = int64_t(a.exp) + bitlen128(a.sig), lb = int64_t(b.exp) + bitlen128(b.sig);
    if (la != lb) {
      mag = la < lb ? -1 : 1;
    } else {
      int32_t e = std::min(a.exp, b.exp);
      ztt_u128 xa = a.sig << (a.exp - e), xb = b.sig << (b.exp - e);
      mag = xa < xb ? -1 : xa > xb ? 1 : 0;
    }
  }
  return sa * mag;
}

static uint64_t exact_bits(unsigned t, const ztt_xval& v)
{
  uint8_t ignored = 0;
  return ztt_encode(t, v, ZTT_RNE, false, ignored);
}

static uint64_t ew_element(unsigned fn, unsigned td, unsigned t1, unsigned t2,
                           uint64_t x, uint64_t y, uint64_t d,
                           unsigned rm, bool sat, bool mod, uint8_t& fl)
{
  const unsigned w = ztt_width(td);
  const uint64_t m = wmask(w);
  switch (fn) {
    case ZTT_FN_MAND:    return x & y & m;
    case ZTT_FN_MANDNOT: return x & ~y & m;
    case ZTT_FN_MOR:     return (x | y) & m;
    case ZTT_FN_MORNOT:  return (x | ~y) & m;
    case ZTT_FN_MXOR:    return (x ^ y) & m;
    case ZTT_FN_MBSEL:   return ((x & y) | (~x & d)) & m;
    case ZTT_FN_MROL: {
      unsigned sh = unsigned((y & m) % w);
      x &= m;
      return sh == 0 ? x : ((x << sh) | (x >> (w - sh))) & m;
    }
    case ZTT_FN_MCMPEQ: case ZTT_FN_MCMPNE: case ZTT_FN_MCMPLE:
    case ZTT_FN_MCMPGT: case ZTT_FN_MCMPLT: case ZTT_FN_MCMPGE: {
      int r;
      if (ztt_is_int(t1)) {
        ztt_i128 a = ztt_int_value(t1, x), b = ztt_int_value(t1, y);
        r = a < b ? -1 : a > b ? 1 : 0;
      } else {
        ztt_xval a = ztt_decode(t1, x), b = ztt_decode(t1, y);
        if (a.is_nan() || b.is_nan()) {
          bool quiet_cmp = fn == ZTT_FN_MCMPEQ || fn == ZTT_FN_MCMPNE;
          if (!quiet_cmp || a.cls == ztt_xval::SNAN || b.cls == ztt_xval::SNAN)
            fl |= ZTT_FLAG_NV;
          return fn == ZTT_FN_MCMPNE ? m : 0;
        }
        r = xcmp(a, b);
      }
      bool t = false;
      switch (fn) {
        case ZTT_FN_MCMPEQ: t = r == 0; break;
        case ZTT_FN_MCMPNE: t = r != 0; break;
        case ZTT_FN_MCMPLE: t = r <= 0; break;
        case ZTT_FN_MCMPGT: t = r > 0; break;
        case ZTT_FN_MCMPLT: t = r < 0; break;
        case ZTT_FN_MCMPGE: t = r >= 0; break;
      }
      return t ? m : 0;
    }
    default:
      break;
  }

  if (ztt_is_int(td)) {
    ztt_i128 a = ztt_int_value(td, x);
    const ztt_i128 big = ztt_i128(1) << 100;
    switch (fn) {
      case ZTT_FN_MADD: return ztt_int_fit(td, a + ztt_int_value(t2, y), sat);
      case ZTT_FN_MSUB: return ztt_int_fit(td, a - ztt_int_value(t2, y), sat);
      case ZTT_FN_MMUL:
        if (w == 64 && ztt_is_uint(td)) {
          ztt_u128 pr = ztt_u128(x) * ztt_u128(y);
          return sat ? (pr > m ? m : uint64_t(pr)) : uint64_t(pr);
        }
        return ztt_int_fit(td, a * ztt_int_value(t2, y), sat);
      case ZTT_FN_MMIN: return uint64_t(std::min(a, ztt_int_value(t2, y))) & m;
      case ZTT_FN_MMAX: return uint64_t(std::max(a, ztt_int_value(t2, y))) & m;
      case ZTT_FN_MNEG: return ztt_int_fit(td, -a, sat);
      case ZTT_FN_MABS: return ztt_int_fit(td, a < 0 ? -a : a, sat);
      case ZTT_FN_MSMUL:
        return ztt_int_fit(td, ztt_round_shift(a * ztt_int_value(t2, y), w - 1, rm), true);
      case ZTT_FN_MMUL2EXP: {
        ztt_i128 e = ztt_int_value(t2, y);
        if (mod)
          e = ((e % w) + w) % w;
        if (e >= 0) {
          if (!sat)
            return e >= w ? 0 : (uint64_t(a) << unsigned(e)) & m;
          if (a == 0)
            return 0;
          unsigned L = bitlen128(a < 0 ? ztt_u128(-a) : ztt_u128(a));
          if (e + L > 66)
            return ztt_int_fit(td, a < 0 ? -big : big, true);
          return ztt_int_fit(td, a << unsigned(e), true);
        }
        unsigned sh = -e > 1000 ? 1000u : unsigned(-e);
        return ztt_int_fit(td, ztt_round_shift(a, sh, rm), sat);
      }
      default:
        assert(false);
        return 0;
    }
  }

  // Floating-point datatypes.
  ztt_xval xa = ztt_decode(td, x);
  float128_t one = ztt_to_f128(ztt_from_int(1));
  switch (fn) {
    case ZTT_FN_MADD:
    case ZTT_FN_MSUB:
    case ZTT_FN_MMUL: {
      float128_t fa = ztt_to_f128(xa), fb = ztt_to_f128(ztt_decode(t2, y));
      float128_t r = fn == ZTT_FN_MADD ? ztt_f128_add(fa, fb, rm, fl)
                   : fn == ZTT_FN_MSUB ? ztt_f128_sub(fa, fb, rm, fl)
                   : ztt_f128_mul(fa, fb, fl);
      return ztt_round_f128(td, r, rm, sat, fl);
    }
    case ZTT_FN_MFMA: {
      // d * a is exact in binary128, so the sum is rounded once.
      float128_t fd = ztt_f128_from_bits(td, d), fa = ztt_to_f128(xa), fb = ztt_f128_from_bits(t2, y);
      return ztt_round_f128(td, ztt_f128_add(ztt_f128_mul(fd, fa, fl), fb, rm, fl), rm, sat, fl);
    }
    case ZTT_FN_MMIN:
    case ZTT_FN_MMAX: {
      // maximumNumber and minimumNumber of IEEE 754-2019.
      ztt_xval xb = ztt_decode(td, y);
      if (xa.cls == ztt_xval::SNAN || xb.cls == ztt_xval::SNAN)
        fl |= ZTT_FLAG_NV;
      if (xa.is_nan() && xb.is_nan())
        return ztt_tinfo(td).canon_nan;
      if (xa.is_nan())
        return exact_bits(td, xb);
      if (xb.is_nan())
        return exact_bits(td, xa);
      int r = xcmp(xa, xb);
      if (r == 0 && xa.cls == ztt_xval::ZERO && xa.sign != xb.sign)
        r = xa.sign ? -1 : 1;   // -0 < +0
      bool take_a = fn == ZTT_FN_MMAX ? r >= 0 : r <= 0;
      return exact_bits(td, take_a ? xa : xb);
    }
    case ZTT_FN_MNEG:
    case ZTT_FN_MABS: {
      const ztt_type_info_t& ti = ztt_tinfo(td);
      unsigned sb = ti.ebits + ti.mbits;
      uint64_t v = x & wmask(sb + 1);
      return fn == ZTT_FN_MNEG ? v ^ (1ULL << sb) : v & ~(1ULL << sb);
    }
    case ZTT_FN_MMUL2EXP: {
      ztt_i128 e = ztt_int_value(t2, y);
      if (xa.cls == ztt_xval::NUM) {
        const ztt_i128 lim = 1 << 20;
        xa.exp += int32_t(std::max(-lim, std::min(lim, e)));
      }
      return ztt_encode(td, xa, rm, sat, fl);
    }
    case ZTT_FN_MEXP2:
      return ztt_encode(td, ztt_exp2(xa, fl), ZTT_RNE, sat, fl);
    case ZTT_FN_MREC:
      return ztt_round_f128(td, ztt_f128_div(one, ztt_to_f128(xa), fl), ZTT_RNE, sat, fl);
    case ZTT_FN_MRSQRT: {
      float128_t s = ztt_f128_sqrt(ztt_to_f128(xa), fl);
      return ztt_round_f128(td, ztt_f128_div(one, s, fl), ZTT_RNE, sat, fl);
    }
    default:
      assert(false);
      return 0;
  }
}

void ztt_unit_t::exec_ew(insn_t insn)
{
  ctx_t c(*this, insn);
  c.need_ts();
  const ztt_caps_t cp = caps();
  unsigned md = c.f(7, 5), ms1 = c.f(15, 5), f20 = c.f(20, 5), a = c.f(25, 1), fn = c.f(26, 6);
  unsigned f2 = c.f(37, 2), td = c.f(39, 5), rm = c.f(44, 3), sat = c.f(47, 1);
  unsigned t1 = c.f(48, 5), t2 = c.f(53, 5), form = c.f(58, 3), s2 = c.f(61, 3);
  bool mod = false;
  if (fn == ZTT_FN_MMUL2EXP + 1) {
    fn = ZTT_FN_MMUL2EXP;
    mod = true;
  }

  const bool is_cmp = fn >= ZTT_FN_MCMPEQ && fn <= ZTT_FN_MCMPGE;
  const bool is_bit = fn >= ZTT_FN_MAND && fn <= ZTT_FN_MBSEL;
  const bool is_unary = fn == ZTT_FN_MNEG || fn == ZTT_FN_MABS || fn == ZTT_FN_MEXP2 ||
                        fn == ZTT_FN_MREC || fn == ZTT_FN_MRSQRT;
  auto arith_type = [&](unsigned t) {
    if (!ztt_valid(t) || t == ZTT_E8M0 || t == ZTT_TF32)
      return false;
    return !a || t == ZTT_INT32 || t == ZTT_UINT32 || t == ZTT_FP32;
  };

  // Datatypes (ztt-legality-table).
  switch (fn) {
    case ZTT_FN_MADD: case ZTT_FN_MSUB: case ZTT_FN_MMUL: case ZTT_FN_MMIN: case ZTT_FN_MMAX:
      c.req(td == t1 && arith_type(td));
      c.req(t2 == td || (fn == ZTT_FN_MADD && form == 4 && ztt_converts_exactly(t2, td)));
      break;
    case ZTT_FN_MMUL2EXP:
      c.req(td == t1 && arith_type(td));
      c.req(t2 == ztt_int_type(ztt_width(td), true));
      c.req(!mod || ztt_is_int(td));
      break;
    case ZTT_FN_MNEG: case ZTT_FN_MABS:
      c.req(td == t1 && arith_type(td) && !ztt_is_uint(td));
      break;
    case ZTT_FN_MSMUL:
      c.req(td == t1 && t2 == td && ztt_is_sint(td) && (!a || td == ZTT_INT32));
      break;
    case ZTT_FN_MFMA:
      c.req(td == t1 && t2 == td && arith_type(td) && ztt_is_fp(td));
      break;
    case ZTT_FN_MEXP2: case ZTT_FN_MREC: case ZTT_FN_MRSQRT:
      c.req(td == t1 && (td == ZTT_FP16 || td == ZTT_BF16 || td == ZTT_FP32));
      break;
    case ZTT_FN_MROL:
      c.req(td == t1 && t2 == td && ztt_is_uint(td));
      break;
    default:
      if (is_cmp)
        c.req(t1 == t2 && arith_type(t1) && td == ztt_int_type(ztt_width(t1), false));
      else if (is_bit)
        c.req(td == t1 && t2 == td && ztt_is_uint(td));
      else
        c.illegal();
      break;
  }
  c.need_fp(td);
  c.need_fp(t1);

  // Second-source forms (ztt-enc64-form-table, ztt-acc-ops-table).
  bool fok;
  switch (fn) {
    case ZTT_FN_MADD:     fok = a ? (form == 0 || form == 4 || form == 6 || form == 7) : form <= 2; break;
    case ZTT_FN_MMUL:     fok = a ? (form <= 2 || form >= 6) : form <= 2; break;
    case ZTT_FN_MSMUL:
    case ZTT_FN_MMUL2EXP: fok = a ? (form == 1 || form == 2 || form >= 6) : form <= 2; break;
    case ZTT_FN_MMIN:
    case ZTT_FN_MMAX:     fok = a ? (form == 1 || form == 2) : form <= 2; break;
    case ZTT_FN_MSUB:
    case ZTT_FN_MFMA:
    case ZTT_FN_MROL:     fok = !a && form <= 2; break;
    default:
      fok = !a && (is_cmp ? form <= 2 : form == 0);   // compares; unary and bitwise
      break;
  }
  c.req(fok);
  if (a)
    c.req(cp.zttc && md < R && ms1 < R);

  enum { S_NONE, S_REG, S_SCALAR, S_ROW, S_COL } kind = S_NONE;
  const unsigned w = ztt_width(td), w2 = ztt_width(t2);
  opnd_t o2;
  uint64_t scalar = 0;
  if (form != 2)
    c.req(f2 == 0);
  if (!(a && form == 4 && w2 < 16))
    c.req(s2 == 0);
  if (!is_unary) {
    switch (form) {
      case 0:
        kind = S_REG;
        o2.reg = f20;
        if (a) {
          c.req(f20 < R);
          o2.is_acc = true;
          o2.w = 32;
        } else {
          o2.w = w2;
        }
        break;
      case 1:
        kind = S_SCALAR;
        c.req(w2 <= c.xlen);
        scalar = c.x(f20) & wmask(w2);
        break;
      case 2: {
        kind = S_SCALAR;
        c.req(!ztt_is_fp(t2));   // an immediate is reserved for an FP scalar
        uint64_t imm = (uint64_t(f2) << 5) | f20;
        if (imm & 0x40)
          imm |= ~0x7fULL;
        scalar = imm & wmask(w2);
        break;
      }
      case 4:   // a tile in matrix registers
        kind = S_REG;
        o2.reg = f20;
        o2.w = w2;
        if (w2 < 16) {
          c.req(s2 < 16 / w2);
          o2.g = 0;
          o2.idx = s2;
        } else if (w2 == 32) {
          c.req(cp.zttg && f20 % 2 == 0);
          o2.g = 2;
        }
        break;
      default:  // 6, 7: row and column broadcasts, of a 32-bit datatype
        kind = form == 6 ? S_ROW : S_COL;
        c.req(cp.zttg && f20 % 2 == 0);
        o2.reg = f20;
        o2.w = 32;
        o2.g = 2;
        break;
    }
  }

  // sat and rm (ztt-saturation, ztt-rounding).
  const bool sat_rsv = fn == ZTT_FN_MMIN || fn == ZTT_FN_MMAX || is_cmp || is_bit || fn == ZTT_FN_MROL ||
                       ((fn == ZTT_FN_MNEG || fn == ZTT_FN_MABS) && ztt_is_fp(td));
  if (sat_rsv) {
    c.req(!sat);
  } else {
    if (fn == ZTT_FN_MSMUL)
      c.req(sat);
    if (td == ZTT_E2M1 || td == ZTT_E2M3 || td == ZTT_E3M2)
      c.req(sat);
  }
  const bool rm_rsv = sat_rsv || fn == ZTT_FN_MNEG || fn == ZTT_FN_MABS || fn == ZTT_FN_MEXP2 ||
                      fn == ZTT_FN_MREC || fn == ZTT_FN_MRSQRT ||
                      (ztt_is_int(td) && (fn == ZTT_FN_MADD || fn == ZTT_FN_MSUB || fn == ZTT_FN_MMUL));
  unsigned rmd = ZTT_RNE;
  if (rm_rsv)
    c.req(rm == 0);
  else
    rmd = c.rounding(ztt_is_int(td) && ztt_is_int(t1) && ztt_is_int(t2), ztt_is_int(td), rm);

  const unsigned C = a ? N : RLEN / w;
  opnd_t od, o1;
  od.reg = md;
  o1.reg = ms1;
  if (a) {
    od.is_acc = o1.is_acc = true;
    od.w = o1.w = 32;
  } else {
    od.w = w;
    o1.w = ztt_width(t1);
  }
  const bool reads_d = fn == ZTT_FN_MFMA || fn == ZTT_FN_MBSEL;
  std::vector<uint64_t> res(size_t(N) * C);
  for (unsigned r = 0; r < N; r++) {
    for (unsigned k = 0; k < C; k++) {
      uint64_t xv = get(o1, r, k), yv = 0;
      switch (kind) {
        case S_REG:    yv = get(o2, r, k); break;
        case S_SCALAR: yv = scalar; break;
        case S_ROW:    yv = get(o2, 0, k); break;
        case S_COL:    yv = get(o2, r, 0); break;
        default: break;
      }
      uint64_t dv = reads_d ? get(od, r, k) : 0;
      res[size_t(r) * C + k] = ew_element(fn, td, t1, t2, xv, yv, dv, rmd, sat, mod, c.flags);
    }
  }
  for (unsigned r = 0; r < N; r++)
    for (unsigned k = 0; k < C; k++)
      set(od, r, k, res[size_t(r) * C + k]);
  c.finish(true);
}
