// See LICENSE for license details.

#include "../softfloat/platform.h"
#include "ztt_fp.h"
#include "ztt_types.h"
#include "softfloat.h"
#include <algorithm>
#include <cassert>

static inline unsigned bitlen(ztt_u128 x)
{
  uint64_t hi = uint64_t(x >> 64), lo = uint64_t(x);
  if (hi)
    return 128 - __builtin_clzll(hi);
  return lo ? 64 - __builtin_clzll(lo) : 0;
}

static inline ztt_u128 low_mask(unsigned n)
{
  return n >= 128 ? ~ztt_u128(0) : (ztt_u128(1) << n) - 1;
}

// ---------------------------------------------------------------- decoding

ztt_i128 ztt_int_value(unsigned type, uint64_t bits)
{
  unsigned w = ztt_width(type);
  uint64_t m = w >= 64 ? ~0ULL : (1ULL << w) - 1;
  bits &= m;
  if (ztt_is_sint(type) && w < 64 && ((bits >> (w - 1)) & 1))
    return ztt_i128(bits) - (ztt_i128(1) << w);
  if (ztt_is_sint(type) && w == 64)
    return ztt_i128(int64_t(bits));
  return ztt_i128(bits);
}

ztt_xval ztt_from_int(ztt_i128 v)
{
  ztt_xval x;
  if (v == 0)
    return x;
  x.cls = ztt_xval::NUM;
  x.sign = v < 0;
  x.sig = v < 0 ? ztt_u128(-v) : ztt_u128(v);
  x.exp = 0;
  return x;
}

ztt_xval ztt_decode(unsigned type, uint64_t bits)
{
  const ztt_type_info_t& ti = ztt_tinfo(type);
  if (!ti.is_fp)
    return ztt_from_int(ztt_int_value(type, bits));

  ztt_xval x;
  if (ti.kind == ZTT_FK_E8M0) {
    unsigned e = bits & 0xff;
    if (e == 0xff) {
      x.cls = ztt_xval::QNAN;
    } else {
      x.cls = ztt_xval::NUM;
      x.sig = 1;
      x.exp = int32_t(e) - 127;
    }
    return x;
  }

  unsigned E = ti.ebits, M = ti.mbits;
  if (type == ZTT_TF32) {           // read as FP32 with the 13 low mantissa bits zero
    bits &= 0xffffe000ULL;
    M = 23;
  }
  uint64_t emask = (1ULL << E) - 1, mmask = (1ULL << M) - 1;
  x.sign = (bits >> (E + M)) & 1;
  uint64_t ef = (bits >> M) & emask, mf = bits & mmask;

  if (ti.kind == ZTT_FK_IEEE && ef == emask) {
    if (mf == 0) {
      x.cls = ztt_xval::INF;
    } else if (type == ZTT_E5M2) {
      x.cls = ztt_xval::QNAN;
    } else {
      x.cls = ((mf >> (M - 1)) & 1) ? ztt_xval::QNAN : ztt_xval::SNAN;
    }
    return x;
  }
  if (ti.kind == ZTT_FK_E4M3 && ef == emask && mf == mmask) {
    x.cls = ztt_xval::QNAN;
    return x;
  }
  if (ef == 0 && mf == 0) {
    x.cls = ztt_xval::ZERO;
    return x;
  }
  x.cls = ztt_xval::NUM;
  if (ef == 0) {
    x.sig = mf;
    x.exp = 1 - ti.bias - int32_t(M);
  } else {
    x.sig = mf | (1ULL << M);
    x.exp = int32_t(ef) - ti.bias - int32_t(M);
  }
  return x;
}

// ---------------------------------------------------------------- rounding

// Rounds sig * 2^exp to a multiple of 2^qe; returns the multiple.
static ztt_u128 round_to_quantum(ztt_u128 sig, int64_t exp, int64_t qe, bool sign,
                                 unsigned frm, bool& inexact)
{
  int64_t sh = qe - exp;
  inexact = false;
  if (sh <= 0) {
    assert(-sh < 128);
    return sig << (-sh);
  }
  ztt_u128 n, rem;
  int cmp;   // rem compared with half an ulp
  if (sh > 128) {
    n = 0;
    rem = sig;
    cmp = -1;
  } else {
    n = sh == 128 ? 0 : sig >> sh;
    rem = sig & low_mask(unsigned(sh));
    ztt_u128 half = ztt_u128(1) << (sh - 1);
    cmp = rem > half ? 1 : rem == half ? 0 : -1;
  }
  if (rem == 0)
    return n;
  inexact = true;
  bool inc = false;
  switch (frm) {
    case ZTT_RNE: inc = cmp > 0 || (cmp == 0 && (n & 1)); break;
    case ZTT_RTZ: inc = false; break;
    case ZTT_RDN: inc = sign; break;
    case ZTT_RUP: inc = !sign; break;
    case ZTT_RMM: inc = cmp >= 0; break;
    case ZTT_ROD: n |= 1; break;
    default: assert(false);
  }
  return n + (inc ? 1 : 0);
}

static uint64_t encode_e8m0(const ztt_xval& v, unsigned frm, bool sat, uint8_t& flags)
{
  if (v.is_nan() || v.cls == ztt_xval::ZERO || v.sign) {
    flags |= ZTT_FLAG_NV;
    return 0xff;
  }
  if (v.cls == ztt_xval::INF)
    return sat ? 0xfe : 0xff;

  unsigned L = bitlen(v.sig);
  int64_t lead = int64_t(v.exp) + L - 1;
  ztt_u128 top = ztt_u128(1) << (L - 1);
  bool exact = v.sig == top;
  int64_t r = lead;
  if (!exact) {
    // Between 2^lead and 2^(lead+1); the midpoint is 1.5 * 2^lead.
    ztt_u128 frac = v.sig - top, half = top >> 1;
    int cmp = frac > half ? 1 : frac == half ? 0 : -1;
    int64_t down = lead, up = lead + 1;
    bool down_even = ((down + 127) & 1) == 0;
    switch (frm) {
      case ZTT_RNE: r = cmp > 0 ? up : cmp < 0 ? down : (down_even ? down : up); break;
      case ZTT_RMM: r = cmp >= 0 ? up : down; break;
      case ZTT_RTZ:
      case ZTT_RDN: r = down; break;
      case ZTT_RUP: r = up; break;
      case ZTT_ROD: r = down_even ? up : down; break;
      default: assert(false);
    }
    flags |= ZTT_FLAG_NX;
  }
  if (r > 127) {
    flags |= ZTT_FLAG_OF | ZTT_FLAG_NX;
    bool to_inf = frm == ZTT_RNE || frm == ZTT_RMM || frm == ZTT_RUP;
    return (to_inf && !sat) ? 0xff : 0xfe;
  }
  if (r < -127) {
    flags |= ZTT_FLAG_UF | ZTT_FLAG_NX;
    return 0x00;
  }
  return uint64_t(r + 127);
}

struct fp_fmt_t {
  unsigned E, M;
  int bias;
  ztt_fp_kind kind;
  uint64_t canon_nan;
  int emin, emax;
  uint64_t max_mf;
};

static fp_fmt_t fmt_of(unsigned type)
{
  const ztt_type_info_t& ti = ztt_tinfo(type);
  fp_fmt_t f;
  f.E = ti.ebits;
  f.M = ti.mbits;
  f.bias = ti.bias;
  f.kind = ti.kind;
  f.canon_nan = ti.canon_nan;
  f.emin = 1 - f.bias;
  uint64_t all = (1ULL << f.M) - 1;
  switch (f.kind) {
    case ZTT_FK_IEEE: f.emax = int((1 << f.E) - 2) - f.bias; f.max_mf = all; break;
    case ZTT_FK_E4M3: f.emax = int((1 << f.E) - 1) - f.bias; f.max_mf = all - 1; break;
    default:          f.emax = int((1 << f.E) - 1) - f.bias; f.max_mf = all; break;
  }
  return f;
}

static inline uint64_t pack(const fp_fmt_t& f, bool sign, uint64_t ef, uint64_t mf)
{
  return (uint64_t(sign) << (f.E + f.M)) | (ef << f.M) | mf;
}

static inline uint64_t max_bits(const fp_fmt_t& f, bool sign)
{
  return pack(f, sign, uint64_t(f.emax + f.bias), f.max_mf);
}

ztt_xval ztt_max_finite(unsigned type, bool sign)
{
  if (type == ZTT_E8M0)
    return ztt_decode(type, 0xfe);
  fp_fmt_t f = fmt_of(type);
  return ztt_decode(type, max_bits(f, sign));
}

uint64_t ztt_encode(unsigned type, const ztt_xval& v, unsigned frm, bool sat, uint8_t& flags)
{
  assert(ztt_is_fp(type) && type != ZTT_TF32);
  if (type == ZTT_E8M0)
    return encode_e8m0(v, frm, sat, flags);

  fp_fmt_t f = fmt_of(type);
  bool always_sat = f.kind == ZTT_FK_NONE;

  switch (v.cls) {
    case ztt_xval::QNAN:
    case ztt_xval::SNAN:
      if (always_sat) {
        flags |= ZTT_FLAG_NV;
        return max_bits(f, false);
      }
      if (v.cls == ztt_xval::SNAN)
        flags |= ZTT_FLAG_NV;
      return f.canon_nan;
    case ztt_xval::ZERO:
      return pack(f, v.sign, 0, 0);
    case ztt_xval::INF:
      if (sat || always_sat)
        return max_bits(f, v.sign);
      if (f.kind == ZTT_FK_IEEE)
        return pack(f, v.sign, (1ULL << f.E) - 1, 0);
      return f.canon_nan;
    case ztt_xval::NUM:
      break;
  }

  const int64_t M = f.M;
  unsigned L = bitlen(v.sig);
  int64_t lead = int64_t(v.exp) + L - 1;

  // Tininess after rounding: round with an unbounded exponent range.
  bool tiny = false;
  if (lead < f.emin) {
    bool ix;
    ztt_u128 nu = round_to_quantum(v.sig, v.exp, lead - M, v.sign, frm, ix);
    int64_t lead_u = nu >> (M + 1) ? lead + 1 : lead;
    tiny = lead_u < f.emin;
  }

  int64_t qe = std::max<int64_t>(lead, f.emin) - M;
  bool inexact;
  ztt_u128 n = round_to_quantum(v.sig, v.exp, qe, v.sign, frm, inexact);
  if (n >> (M + 1)) {   // carried into a new binade
    n >>= 1;
    qe++;
  }

  if (inexact) {
    flags |= ZTT_FLAG_NX;
    if (tiny)
      flags |= ZTT_FLAG_UF;
  }
  if (n == 0)
    return pack(f, v.sign, 0, 0);

  uint64_t nn = uint64_t(n);
  if (nn < (1ULL << M))   // subnormal
    return pack(f, v.sign, 0, nn);

  int64_t rexp = qe + M;
  uint64_t mf = nn - (1ULL << M);
  if (rexp > f.emax || (rexp == f.emax && mf > f.max_mf)) {
    flags |= ZTT_FLAG_OF | ZTT_FLAG_NX;
    bool to_inf = frm == ZTT_RNE || frm == ZTT_RMM ||
                  (frm == ZTT_RDN && v.sign) || (frm == ZTT_RUP && !v.sign);
    if (!to_inf || sat || always_sat)
      return max_bits(f, v.sign);
    if (f.kind == ZTT_FK_IEEE)
      return pack(f, v.sign, (1ULL << f.E) - 1, 0);
    return f.canon_nan;
  }
  return pack(f, v.sign, uint64_t(rexp + f.bias), mf);
}

uint64_t ztt_to_int(unsigned type, const ztt_xval& v, unsigned frm, uint8_t& flags)
{
  unsigned w = ztt_width(type);
  bool sgn = ztt_is_sint(type);
  ztt_i128 maxv = sgn ? (ztt_i128(1) << (w - 1)) - 1 : (ztt_i128(1) << w) - 1;
  ztt_i128 minv = sgn ? -(ztt_i128(1) << (w - 1)) : 0;
  uint64_t m = w >= 64 ? ~0ULL : (1ULL << w) - 1;

  switch (v.cls) {
    case ztt_xval::QNAN:
    case ztt_xval::SNAN:
      flags |= ZTT_FLAG_NV;
      return uint64_t(maxv) & m;
    case ztt_xval::INF:
      flags |= ZTT_FLAG_NV;
      return uint64_t(v.sign ? minv : maxv) & m;
    case ztt_xval::ZERO:
      return 0;
    case ztt_xval::NUM:
      break;
  }
  int64_t lead = int64_t(v.exp) + bitlen(v.sig) - 1;
  if (lead >= 66) {
    flags |= ZTT_FLAG_NV;
    return uint64_t(v.sign ? minv : maxv) & m;
  }
  bool inexact;
  ztt_u128 n = round_to_quantum(v.sig, v.exp, 0, v.sign, frm, inexact);
  ztt_i128 val = v.sign ? -ztt_i128(n) : ztt_i128(n);
  if (val > maxv || val < minv) {
    flags |= ZTT_FLAG_NV;
    return uint64_t(val > maxv ? maxv : minv) & m;
  }
  if (inexact)
    flags |= ZTT_FLAG_NX;
  return uint64_t(val) & m;
}

uint64_t ztt_int_fit(unsigned type, ztt_i128 v, bool sat)
{
  unsigned w = ztt_width(type);
  uint64_t m = w >= 64 ? ~0ULL : (1ULL << w) - 1;
  if (sat) {
    bool sgn = ztt_is_sint(type);
    ztt_i128 maxv = sgn ? (ztt_i128(1) << (w - 1)) - 1 : (ztt_i128(1) << w) - 1;
    ztt_i128 minv = sgn ? -(ztt_i128(1) << (w - 1)) : 0;
    v = std::min(std::max(v, minv), maxv);
  }
  return uint64_t(v) & m;
}

ztt_i128 ztt_round_shift(ztt_i128 v, unsigned sh, unsigned irm)
{
  if (sh == 0)
    return v;
  sh = std::min(sh, 126u);    // |v| < 2^65: any larger shift rounds alike
  ztt_i128 q = v >> sh;       // floor
  ztt_u128 rem = ztt_u128(v) & low_mask(sh);
  if (rem == 0)
    return q;
  ztt_u128 half = ztt_u128(1) << (sh - 1);
  int cmp = rem > half ? 1 : rem == half ? 0 : -1;
  switch (irm) {
    case ZTT_I_RNU: return q + (cmp >= 0 ? 1 : 0);
    case ZTT_I_RNE: return q + ((cmp > 0 || (cmp == 0 && (q & 1))) ? 1 : 0);
    case ZTT_I_RDN: return q;
    case ZTT_I_ROD: return q | 1;
    case ZTT_I_RMM: return q + ((cmp > 0 || (cmp == 0 && v >= 0)) ? 1 : 0);
    case ZTT_I_RTZ: return q + (v < 0 ? 1 : 0);
    case ZTT_I_RUP: return q + 1;
    default: assert(false); return q;
  }
}

uint64_t ztt_convert(unsigned td, unsigned t1, uint64_t bits, unsigned rm, bool sat, uint8_t& flags)
{
  if (ztt_is_int(t1) && ztt_is_int(td))
    return ztt_int_fit(td, ztt_int_value(t1, bits), sat);
  ztt_xval x = ztt_decode(t1, bits);
  if (ztt_is_int(td))
    return ztt_to_int(td, x, rm, flags);
  return ztt_encode(td, x, rm, sat, flags);
}

// ---------------------------------------------------------------- binary128

static const int F128_BIAS = 16383;

float128_t ztt_to_f128(const ztt_xval& v)
{
  float128_t f;
  uint64_t s = uint64_t(v.sign) << 63;
  switch (v.cls) {
    case ztt_xval::ZERO: f.v[1] = s; f.v[0] = 0; return f;
    case ztt_xval::INF:  f.v[1] = s | 0x7fff000000000000ULL; f.v[0] = 0; return f;
    case ztt_xval::QNAN: f.v[1] = 0x7fff800000000000ULL; f.v[0] = 0; return f;
    case ztt_xval::SNAN: f.v[1] = 0x7fff400000000000ULL; f.v[0] = 0; return f;
    case ztt_xval::NUM: break;
  }
  ztt_u128 sig = v.sig;
  int64_t exp = v.exp;
  unsigned L = bitlen(sig);
  if (L > 113) {                    // round to odd: jam the lost bits
    unsigned sh = L - 113;
    bool lost = (sig & low_mask(sh)) != 0;
    sig = (sig >> sh) | (lost ? 1 : 0);
    exp += sh;
  } else {
    sig <<= (113 - L);
    exp -= (113 - L);
  }
  int64_t be = exp + 112 + F128_BIAS;
  assert(be > 0 && be < 0x7fff);
  ztt_u128 frac = sig & low_mask(112);
  f.v[1] = s | (uint64_t(be) << 48) | uint64_t(frac >> 64);
  f.v[0] = uint64_t(frac);
  return f;
}

ztt_xval ztt_from_f128(float128_t f)
{
  ztt_xval x;
  x.sign = f.v[1] >> 63;
  uint64_t be = (f.v[1] >> 48) & 0x7fff;
  ztt_u128 frac = (ztt_u128(f.v[1] & 0xffffffffffffULL) << 64) | f.v[0];
  if (be == 0x7fff) {
    if (frac == 0)
      x.cls = ztt_xval::INF;
    else
      x.cls = ((f.v[1] >> 47) & 1) ? ztt_xval::QNAN : ztt_xval::SNAN;
    return x;
  }
  if (be == 0) {
    if (frac == 0) {
      x.cls = ztt_xval::ZERO;
      return x;
    }
    x.cls = ztt_xval::NUM;
    x.sig = frac;
    x.exp = 1 - F128_BIAS - 112;
    return x;
  }
  x.cls = ztt_xval::NUM;
  x.sig = frac | (ztt_u128(1) << 112);
  x.exp = int32_t(be) - F128_BIAS - 112;
  return x;
}

float128_t ztt_f128_from_bits(unsigned type, uint64_t bits)
{
  return ztt_to_f128(ztt_decode(type, bits));
}

namespace {
struct sf_scope {
  uint_fast8_t saved_rm, saved_flags;
  explicit sf_scope(uint_fast8_t rm) : saved_rm(softfloat_roundingMode), saved_flags(softfloat_exceptionFlags) {
    softfloat_roundingMode = rm;
    softfloat_exceptionFlags = 0;
  }
  uint8_t flags() const { return softfloat_exceptionFlags & (softfloat_flag_invalid | softfloat_flag_infinite); }
  ~sf_scope() {
    softfloat_roundingMode = saved_rm;
    softfloat_exceptionFlags = saved_flags;
  }
};
}

static inline bool f128_is_pos_zero(float128_t a)
{
  return a.v[1] == 0 && a.v[0] == 0;
}

// Round to odd yields +0 for an exact zero sum of opposite signs; IEEE 754
// gives -0 there when the sum is rounded toward -inf.
static inline float128_t zero_sign(float128_t r, float128_t a, float128_t b, unsigned frm)
{
  if (frm == ZTT_RDN && f128_is_pos_zero(r) && !(f128_is_pos_zero(a) && f128_is_pos_zero(b)))
    r.v[1] |= 1ULL << 63;
  return r;
}

float128_t ztt_f128_add(float128_t a, float128_t b, unsigned frm, uint8_t& flags)
{
  sf_scope s(softfloat_round_odd);
  float128_t r = f128_add(a, b);
  flags |= s.flags();
  return zero_sign(r, a, b, frm);
}

float128_t ztt_f128_sub(float128_t a, float128_t b, unsigned frm, uint8_t& flags)
{
  float128_t nb = b;
  nb.v[1] ^= 1ULL << 63;
  return ztt_f128_add(a, nb, frm, flags);
}

float128_t ztt_f128_mul(float128_t a, float128_t b, uint8_t& flags)
{
  sf_scope s(softfloat_round_odd);
  float128_t r = f128_mul(a, b);
  flags |= s.flags();
  return r;
}

float128_t ztt_f128_div(float128_t a, float128_t b, uint8_t& flags)
{
  sf_scope s(softfloat_round_odd);
  float128_t r = f128_div(a, b);
  flags |= s.flags();
  return r;
}

float128_t ztt_f128_sqrt(float128_t a, uint8_t& flags)
{
  sf_scope s(softfloat_round_odd);
  float128_t r = f128_sqrt(a);
  flags |= s.flags();
  return r;
}

bool ztt_f128_isinf(float128_t a)
{
  return ((a.v[1] >> 48) & 0x7fff) == 0x7fff && (a.v[1] & 0xffffffffffffULL) == 0 && a.v[0] == 0;
}

float128_t ztt_f128_inf(bool sign)
{
  float128_t f;
  f.v[1] = (uint64_t(sign) << 63) | 0x7fff000000000000ULL;
  f.v[0] = 0;
  return f;
}

// ---------------------------------------------------------------- exp2

ztt_xval ztt_exp2(const ztt_xval& x, uint8_t& flags)
{
  ztt_xval r;
  switch (x.cls) {
    case ztt_xval::SNAN:
      flags |= ZTT_FLAG_NV;
      [[fallthrough]];
    case ztt_xval::QNAN:
      r.cls = ztt_xval::QNAN;
      return r;
    case ztt_xval::INF:
      if (!x.sign)
        r.cls = ztt_xval::INF;
      return r;                     // 2^-inf = +0
    case ztt_xval::ZERO:
      r.cls = ztt_xval::NUM;
      r.sig = 1;
      return r;
    case ztt_xval::NUM:
      break;
  }

  const int64_t LIMIT = 1 << 20;    // beyond every datatype's range
  int64_t lead = int64_t(x.exp) + bitlen(x.sig) - 1;
  r.cls = ztt_xval::NUM;
  r.sig = 1;
  if (lead >= 20) {                 // |x| >= 2^20: an integer for every source datatype
    r.exp = int32_t(x.sign ? -LIMIT : LIMIT);
    return r;
  }

  // x = ip + fp with ip = floor(x), 0 <= fp < 1.
  int64_t ip;
  bool integral;
  if (x.exp >= 0) {
    ip = int64_t(x.sig << x.exp);
    integral = true;
  } else {
    unsigned sh = unsigned(-x.exp);
    ztt_u128 whole = sh >= 128 ? 0 : x.sig >> sh;
    integral = (x.sig & low_mask(sh)) == 0;
    ip = int64_t(whole);
  }
  if (x.sign)
    ip = -ip - (integral ? 0 : 1);
  if (integral) {
    r.exp = int32_t(ip);
    return r;
  }

  // 2^fp = e^(fp ln 2) by its Taylor series, in binary128 with RNE.
  uint_fast8_t saved_rm = softfloat_roundingMode, saved_flags = softfloat_exceptionFlags;
  softfloat_roundingMode = softfloat_round_near_even;
  float128_t xf = ztt_to_f128(x);
  float128_t fp = f128_sub(xf, i64_to_f128(ip));
  float128_t ln2;
  ln2.v[1] = 0x3ffe62e42fefa39eULL;  // ln 2 in binary128
  ln2.v[0] = 0xf35793c7673007e6ULL;
  float128_t t = f128_mul(fp, ln2);
  float128_t term = i64_to_f128(1), sum = term;
  for (int k = 1; k <= 40; k++) {
    term = f128_div(f128_mul(term, t), i64_to_f128(k));
    sum = f128_add(sum, term);
  }
  softfloat_roundingMode = saved_rm;
  softfloat_exceptionFlags = saved_flags;

  r = ztt_from_f128(sum);
  r.sig |= 1;                       // 2^fp is irrational: never exact
  r.exp += int32_t(ip);
  return r;
}
