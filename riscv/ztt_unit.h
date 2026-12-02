// See LICENSE for license details.
//
// Ztt attached-matrix state and execution. The instruction handlers in
// riscv/insns/ztt_*.h call into this unit, which checks the encoding,
// evaluates the instruction into a local buffer, and commits once.

#ifndef _RISCV_ZTT_UNIT_H
#define _RISCV_ZTT_UNIT_H

#include <cstdint>
#include <vector>
#include "decode.h"
#include "ztt_types.h"

class processor_t;

class ztt_unit_t
{
public:
  processor_t* p = nullptr;
  unsigned N = 16;       // rows of a matrix register; side of an accumulator
  unsigned RLEN = 256;   // bits in a row of a matrix register
  unsigned R = 8;        // accumulator registers

  // Register images (architectural, little-endian): see ztt-register-images.
  std::vector<uint8_t> mreg;   // 32 registers of N * RLEN/8 bytes
  std::vector<uint8_t> acc;    // 8 registers of 4 * N * N bytes (R used)

  void configure(processor_t* proc, unsigned n, unsigned rlen, bool zttc);
  void reset();

  unsigned mreg_bytes() const { return N * RLEN / 8; }
  unsigned acc_bytes() const { return 4 * N * N; }
  uint8_t* mreg_image(unsigned r) { return &mreg[size_t(r) * mreg_bytes()]; }
  uint8_t* acc_image(unsigned a) { return &acc[size_t(a) * acc_bytes()]; }
  ztt_caps_t caps() const;

  // Instruction entry points.
  void exec_mzero(insn_t insn);
  void exec_mdiscard(insn_t insn);
  void exec_whole(insn_t insn, bool store, bool accum);
  void exec_mfill(insn_t insn);
  void exec_mid(insn_t insn, bool col);
  reg_t exec_mmv_x_m(insn_t insn);
  void exec_mmv_m_x(insn_t insn);
  void exec_ls(insn_t insn);          // 64-bit memory format
  void exec_ls_short(insn_t insn);    // 32-bit short forms
  void exec_mmacc(insn_t insn);
  void exec_mmaccn(insn_t insn);
  void exec_mmaccs(insn_t insn);
  void exec_mmacc_short(insn_t insn, bool n);
  void exec_mcvt(insn_t insn);
  void exec_ew(insn_t insn);

  // An operand: a matrix-register slot, register, or group, or an
  // accumulator register, part, or pair (ztt-operands).
  struct opnd_t {
    bool is_acc = false;
    unsigned reg = 0;
    unsigned w = 16;      // element width in the register (8 for E2M3, E3M2, p6)
    unsigned g = 1;       // matrix registers: 1, 2, 4, or 0 for a slot
    unsigned idx = 0;     // slot index, or part index of an accumulator
  };
  uint64_t get(const opnd_t& o, unsigned r, unsigned c) const;
  void set(const opnd_t& o, unsigned r, unsigned c, uint64_t v);

private:
  struct ctx_t;
  void mm_core(ctx_t& c, unsigned md, unsigned ms1, unsigned ms2,
               unsigned td, unsigned t1, unsigned t2, unsigned rm, bool sat,
               unsigned kc, int kind, unsigned mx);
  void ls_core(ctx_t& c, unsigned md, bool store, bool trans, bool accum,
               bool partial, unsigned es, unsigned lg);
};

#endif
