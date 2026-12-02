// See LICENSE for license details.
//
// Ztt numerics: exact decoding of every Ztt datatype, rounding to every
// Ztt datatype with the Ztt rounding modes and saturation, integer rounding,
// and the floating-point arithmetic that the instructions are built from.
//
// Floating-point operations are computed in binary128 with round-to-odd and
// then rounded once to the destination datatype. binary128 has 113 bits of
// precision, at least 2p + 2 for every destination (p <= 53), so this double
// rounding yields the correctly rounded result.

#ifndef _RISCV_ZTT_FP_H
#define _RISCV_ZTT_FP_H

#include <cstdint>
#include "softfloat_types.h"

typedef unsigned __int128 ztt_u128;
typedef __int128 ztt_i128;

// fflags bits, which are also the softfloat flag bits.
enum : uint8_t {
  ZTT_FLAG_NX = 0x01, ZTT_FLAG_UF = 0x02, ZTT_FLAG_OF = 0x04,
  ZTT_FLAG_DZ = 0x08, ZTT_FLAG_NV = 0x10,
};

// An exact value: (-1)^sign * sig * 2^exp for cls == NUM (sig != 0).
struct ztt_xval {
  enum cls_t : uint8_t { ZERO, NUM, INF, QNAN, SNAN };
  cls_t cls = ZERO;
  bool sign = false;
  int32_t exp = 0;
  ztt_u128 sig = 0;

  bool is_nan() const { return cls == QNAN || cls == SNAN; }
};

// Decoding: an FP datatype to its exact value, or an integer datatype.
ztt_xval ztt_decode(unsigned type, uint64_t bits);
ztt_i128 ztt_int_value(unsigned type, uint64_t bits);
ztt_xval ztt_from_int(ztt_i128 v);

// Rounding to a floating-point datatype (not TF32) with frm (ztt_frm_t),
// saturating as selected by sat. A signaling NaN raises NV.
uint64_t ztt_encode(unsigned type, const ztt_xval& v, unsigned frm, bool sat, uint8_t& flags);
// Rounding to an integer datatype, always saturating, as F converts (NV on
// NaN or out of range, NX if inexact).
uint64_t ztt_to_int(unsigned type, const ztt_xval& v, unsigned frm, uint8_t& flags);
// Fitting an exact integer to an integer datatype: wrap or saturate.
uint64_t ztt_int_fit(unsigned type, ztt_i128 v, bool sat);
// v / 2^sh rounded with an integer rounding mode (ztt_irm_t).
ztt_i128 ztt_round_shift(ztt_i128 v, unsigned sh, unsigned irm);
// Conversion of one element (mcvt); rm is resolved (frm or irm by the types).
uint64_t ztt_convert(unsigned td, unsigned t1, uint64_t bits, unsigned rm, bool sat, uint8_t& flags);

// binary128 interface.
float128_t ztt_to_f128(const ztt_xval& v);
ztt_xval ztt_from_f128(float128_t f);
float128_t ztt_f128_from_bits(unsigned type, uint64_t bits);   // decode, then to_f128

// Round-to-odd binary128 operations; they accrue NV and DZ into flags.
// A sum takes the final rounding mode frm only for the sign of an exact zero,
// which IEEE 754 makes -0 under RDN when the addends have opposite signs.
// Products of Ztt datatypes are exact in binary128.
float128_t ztt_f128_add(float128_t a, float128_t b, unsigned frm, uint8_t& flags);
float128_t ztt_f128_sub(float128_t a, float128_t b, unsigned frm, uint8_t& flags);
float128_t ztt_f128_mul(float128_t a, float128_t b, uint8_t& flags);
float128_t ztt_f128_div(float128_t a, float128_t b, uint8_t& flags);
float128_t ztt_f128_sqrt(float128_t a, uint8_t& flags);
bool ztt_f128_isinf(float128_t a);
float128_t ztt_f128_inf(bool sign);

// Rounds a binary128 value to a floating-point datatype.
static inline uint64_t ztt_round_f128(unsigned type, float128_t f, unsigned frm, bool sat, uint8_t& flags)
{
  return ztt_encode(type, ztt_from_f128(f), frm, sat, flags);
}

// 2^x for mexp2: exact where x is an integer, otherwise within an ulp of
// binary128 and marked inexact, so that rounding to nearest gives one of the
// two representable values adjacent to 2^x.
ztt_xval ztt_exp2(const ztt_xval& x, uint8_t& flags);

// Largest finite value of an FP datatype, as an exact value.
ztt_xval ztt_max_finite(unsigned type, bool sign);

#endif
