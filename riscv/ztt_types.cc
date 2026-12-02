// See LICENSE for license details.

#include "ztt_types.h"

static const ztt_type_info_t invalid_type = {false, false, false, 0, 0, 0, 0, ZTT_FK_IEEE, 0, "?"};

static const ztt_type_info_t type_table[32] = {
  /* 0x00 */ {true, false, true,  2, 0, 0, 0, ZTT_FK_IEEE, 0, "int2"},
  /* 0x01 */ {true, false, false, 2, 0, 0, 0, ZTT_FK_IEEE, 0, "uint2"},
  /* 0x02 */ {true, false, true,  4, 0, 0, 0, ZTT_FK_IEEE, 0, "int4"},
  /* 0x03 */ {true, false, false, 4, 0, 0, 0, ZTT_FK_IEEE, 0, "uint4"},
  /* 0x04 */ {true, false, true,  8, 0, 0, 0, ZTT_FK_IEEE, 0, "int8"},
  /* 0x05 */ {true, false, false, 8, 0, 0, 0, ZTT_FK_IEEE, 0, "uint8"},
  /* 0x06 */ {true, false, true,  16, 0, 0, 0, ZTT_FK_IEEE, 0, "int16"},
  /* 0x07 */ {true, false, false, 16, 0, 0, 0, ZTT_FK_IEEE, 0, "uint16"},
  /* 0x08 */ {true, false, true,  32, 0, 0, 0, ZTT_FK_IEEE, 0, "int32"},
  /* 0x09 */ {true, false, false, 32, 0, 0, 0, ZTT_FK_IEEE, 0, "uint32"},
  /* 0x0a */ {true, false, true,  64, 0, 0, 0, ZTT_FK_IEEE, 0, "int64"},
  /* 0x0b */ {true, false, false, 64, 0, 0, 0, ZTT_FK_IEEE, 0, "uint64"},
  invalid_type, invalid_type, invalid_type, invalid_type,
  /* 0x10 */ {true, true, true,  4,  2, 1, 1,   ZTT_FK_NONE, 0, "e2m1"},
  /* 0x11 */ {true, true, true,  8,  2, 3, 1,   ZTT_FK_NONE, 0, "e2m3"},
  /* 0x12 */ {true, true, true,  8,  3, 2, 3,   ZTT_FK_NONE, 0, "e3m2"},
  /* 0x13 */ {true, true, true,  8,  4, 3, 7,   ZTT_FK_E4M3, 0x7f, "e4m3"},
  /* 0x14 */ {true, true, true,  8,  5, 2, 15,  ZTT_FK_IEEE, 0x7f, "e5m2"},
  /* 0x15 */ {true, true, false, 8,  8, 0, 127, ZTT_FK_E8M0, 0xff, "e8m0"},
  invalid_type, invalid_type,
  /* 0x18 */ {true, true, true,  16, 5, 10, 15,  ZTT_FK_IEEE, 0x7e00, "fp16"},
  /* 0x19 */ {true, true, true,  16, 8, 7, 127,  ZTT_FK_IEEE, 0x7fc0, "bf16"},
  invalid_type,
  /* 0x1b */ {true, true, true,  32, 8, 10, 127, ZTT_FK_IEEE, 0x7fc00000, "tf32"},
  /* 0x1c */ {true, true, true,  32, 8, 23, 127, ZTT_FK_IEEE, 0x7fc00000, "fp32"},
  /* 0x1d */ {true, true, true,  64, 11, 52, 1023, ZTT_FK_IEEE, 0x7ff8000000000000ULL, "fp64"},
  invalid_type, invalid_type,
};

const ztt_type_info_t& ztt_tinfo(unsigned code)
{
  return code < 32 ? type_table[code] : invalid_type;
}

unsigned ztt_int_type(unsigned width, bool is_signed)
{
  unsigned lg = 0;
  while ((2u << lg) < width)
    lg++;
  return (lg << 1) | (is_signed ? 0 : 1);
}

static bool is_fp8_mx(unsigned t)
{
  return t == ZTT_E2M3 || t == ZTT_E3M2 || t == ZTT_E4M3 || t == ZTT_E5M2;
}

bool ztt_mmacc_supported(unsigned t1, unsigned t2, unsigned td, const ztt_caps_t& caps)
{
  if (!ztt_valid(t1) || !ztt_valid(t2) || !ztt_valid(td))
    return false;
  if (ztt_width(t1) != ztt_width(t2))
    return false;

  if (ztt_is_int(t1) && ztt_is_int(t2) && ztt_is_int(td)) {
    unsigned w = ztt_width(t1);
    if (w <= 16 && ztt_width(td) == 32)
      return true;
    // Ztti16i64mm: INT16/UINT16 into INT64/UINT64.
    return w == 16 && ztt_width(td) == 64 && caps.i16i64mm;
  }
  if (!(ztt_is_fp(t1) && ztt_is_fp(t2) && ztt_is_fp(td)))
    return false;

  bool t1_32 = t1 == ZTT_TF32 || t1 == ZTT_FP32;
  bool t2_32 = t2 == ZTT_TF32 || t2 == ZTT_FP32;
  if (td == ZTT_FP32) {
    if (t1 == ZTT_E2M1 && t2 == ZTT_E2M1)
      return true;
    if (is_fp8_mx(t1) && is_fp8_mx(t2))
      return true;
    if ((t1 == ZTT_FP16 || t1 == ZTT_BF16) && (t2 == ZTT_FP16 || t2 == ZTT_BF16))
      return true;
    return t1_32 && t2_32;
  }
  if (td == ZTT_FP64) {
    if (t1 == ZTT_FP64 && t2 == ZTT_FP64)
      return caps.fp64mm;
    return t1_32 && t2_32 && caps.fp32fp64mm;
  }
  return false;
}

bool ztt_mmaccn_supported(unsigned t1, unsigned t2, unsigned td)
{
  if (td != ZTT_FP32)
    return false;
  bool h1 = t1 == ZTT_FP16 || t1 == ZTT_BF16, h2 = t2 == ZTT_FP16 || t2 == ZTT_BF16;
  bool s1 = t1 == ZTT_TF32 || t1 == ZTT_FP32, s2 = t2 == ZTT_TF32 || t2 == ZTT_FP32;
  return (h1 && h2) || (s1 && s2);
}

bool ztt_mmaccs_supported(unsigned t1, unsigned t2, unsigned td, bool bs, const ztt_caps_t& caps)
{
  if (td != ZTT_FP32)
    return false;
  if (is_fp8_mx(t1) && is_fp8_mx(t2))
    return bs ? caps.xnofp8 : caps.xofp8;
  if (t1 == ZTT_E2M1 && t2 == ZTT_E2M1)
    return bs ? caps.xnofp4 : caps.xofp4;
  return false;
}

bool ztt_mcvt_supported(unsigned t1, unsigned td, const ztt_caps_t& caps)
{
  if (!ztt_valid(t1) || !ztt_valid(td))
    return false;
  if (td == ZTT_TF32)            // TF32 is a source-only datatype
    return false;
  auto e8m0_partner = [](unsigned t) {
    return t == ZTT_FP32 || t == ZTT_INT32 || t == ZTT_UINT32 ||
           t == ZTT_INT64 || t == ZTT_UINT64 || t == ZTT_FP64;
  };
  if (t1 == ZTT_E8M0 && !e8m0_partner(td))
    return false;
  if (td == ZTT_E8M0 && !e8m0_partner(t1))
    return false;
  if (t1 == ZTT_FP64 && ztt_is_fp(td) && ztt_width(td) < 32)
    return false;
  if ((ztt_width(t1) == 64 || ztt_width(td) == 64) && !caps.acc64())
    return false;
  return true;
}

bool ztt_converts_exactly(unsigned t, unsigned td)
{
  if (!ztt_valid(t))
    return false;
  switch (td) {
    case ZTT_FP32:
      if (t == ZTT_FP32 || t == ZTT_FP16 || t == ZTT_BF16 || t == ZTT_E2M1 ||
          t == ZTT_E2M3 || t == ZTT_E3M2 || t == ZTT_E4M3 || t == ZTT_E5M2)
        return true;
      return ztt_is_int(t) && ztt_width(t) <= 16;
    case ZTT_INT32:
      return t == ZTT_INT32 || (ztt_is_int(t) && ztt_width(t) <= 16);
    case ZTT_UINT32:
      return t == ZTT_UINT32 || (ztt_is_uint(t) && ztt_width(t) <= 16);
    default:
      return false;
  }
}
