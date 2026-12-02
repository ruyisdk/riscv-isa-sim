// See LICENSE for license details.
//
// Ztt datatypes: type codes, format parameters, and the datatype
// combinations that each operation supports. Pure functions, no state.

#ifndef _RISCV_ZTT_TYPES_H
#define _RISCV_ZTT_TYPES_H

#include <cstdint>

// 5-bit type codes (ztt-type-code-table).
enum ztt_type_code : unsigned {
  ZTT_INT2 = 0x00, ZTT_UINT2 = 0x01, ZTT_INT4 = 0x02, ZTT_UINT4 = 0x03,
  ZTT_INT8 = 0x04, ZTT_UINT8 = 0x05, ZTT_INT16 = 0x06, ZTT_UINT16 = 0x07,
  ZTT_INT32 = 0x08, ZTT_UINT32 = 0x09, ZTT_INT64 = 0x0a, ZTT_UINT64 = 0x0b,
  ZTT_E2M1 = 0x10, ZTT_E2M3 = 0x11, ZTT_E3M2 = 0x12, ZTT_E4M3 = 0x13,
  ZTT_E5M2 = 0x14, ZTT_E8M0 = 0x15,
  ZTT_FP16 = 0x18, ZTT_BF16 = 0x19, ZTT_TF32 = 0x1b, ZTT_FP32 = 0x1c,
  ZTT_FP64 = 0x1d,
};

// Kinds of floating-point formats, by their special values.
enum ztt_fp_kind : uint8_t {
  ZTT_FK_IEEE,   // infinities and NaNs as in IEEE 754 (FP16, BF16, TF32, FP32, FP64, E5M2)
  ZTT_FK_E4M3,   // no infinity; NaN is S.1111.111
  ZTT_FK_NONE,   // neither infinity nor NaN (E2M1, E2M3, E3M2)
  ZTT_FK_E8M0,   // unsigned powers of two; 0xff is NaN
};

struct ztt_type_info_t {
  bool valid;
  bool is_fp;
  bool is_signed;     // integer types: signed; FP types: have a sign bit
  unsigned width;     // container width in bits (8 for E2M3/E3M2, 32 for TF32)
  unsigned ebits;     // FP: exponent bits
  unsigned mbits;     // FP: stored mantissa bits
  int bias;           // FP: exponent bias
  ztt_fp_kind kind;
  uint64_t canon_nan; // FP: canonical NaN (0 where none)
  const char* name;   // assembler token
};

const ztt_type_info_t& ztt_tinfo(unsigned code);

static inline bool ztt_valid(unsigned t) { return ztt_tinfo(t).valid; }
static inline bool ztt_is_fp(unsigned t) { return ztt_tinfo(t).is_fp; }
static inline bool ztt_is_int(unsigned t) { return ztt_tinfo(t).valid && !ztt_tinfo(t).is_fp; }
static inline bool ztt_is_sint(unsigned t) { return ztt_is_int(t) && ztt_tinfo(t).is_signed; }
static inline bool ztt_is_uint(unsigned t) { return ztt_is_int(t) && !ztt_tinfo(t).is_signed; }
static inline unsigned ztt_width(unsigned t) { return ztt_tinfo(t).width; }
static inline const char* ztt_type_name(unsigned t) { return ztt_tinfo(t).name; }

// Integer type code of the given width (2..64) and signedness.
unsigned ztt_int_type(unsigned width, bool is_signed);

// Implemented extensions that change which combinations are supported.
struct ztt_caps_t {
  bool f = false, d = false;
  bool zttc = false, zttg = false, zttn = false;
  bool fp64mm = false, fp32fp64mm = false, i16i64mm = false;
  bool xofp8 = false, xofp4 = false, xnofp8 = false, xnofp4 = false;
  bool acc64() const { return fp64mm || fp32fp64mm || i16i64mm; }
};

// mmacc: ztt-mmacc-table plus ztt-acc64-table.
bool ztt_mmacc_supported(unsigned t1, unsigned t2, unsigned td, const ztt_caps_t& caps);
// mmaccn: FP16/BF16/TF32/FP32 sources of one width, FP32 destination.
bool ztt_mmaccn_supported(unsigned t1, unsigned t2, unsigned td);
// mmaccs: ztt-mx-table; bs selects blocks of 16.
bool ztt_mmaccs_supported(unsigned t1, unsigned t2, unsigned td, bool bs, const ztt_caps_t& caps);
// mcvt: every pair except the exceptions of ztt-ops-mcvt.
bool ztt_mcvt_supported(unsigned t1, unsigned td, const ztt_caps_t& caps);
// t converts exactly to the accumulator type td (ztt-exact-table).
bool ztt_converts_exactly(unsigned t, unsigned td);

// Rounding modes after resolving DYN.
enum ztt_frm_t : unsigned { ZTT_RNE = 0, ZTT_RTZ, ZTT_RDN, ZTT_RUP, ZTT_RMM, ZTT_ROD };
// Integer rounding encodings (ztt-rm-table).
enum ztt_irm_t : unsigned { ZTT_I_RNU = 0, ZTT_I_RNE, ZTT_I_RDN, ZTT_I_ROD, ZTT_I_RMM, ZTT_I_RTZ, ZTT_I_RUP };

// Group size of an operand of width w with column field kc, times 8
// (a slot of w/16 of a register gives w/2).
static inline unsigned ztt_g8(unsigned kc, unsigned w) { return ((1u << kc) * w) / 2; }

#endif
