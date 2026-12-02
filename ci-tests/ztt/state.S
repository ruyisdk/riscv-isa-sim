/* See LICENSE for license details. */
#include "ztt_encoding.h"

  .section .text.init,"ax",@progbits
  .option norvc
  .globl _start
_start:
  la t0, handler
  csrw mtvec, t0
  li s0, 0
  li s1, 0x06000000               /* mstatus.TS */
  li s2, 0x02000000               /* Initial */

  .macro check_ts value
    csrr t0, mstatus
    and t1, t0, s1
    bne t1, \value, fail
  .endm
  .macro illegal op:vararg
    la s0, 1f
1:  \op
    bnez s0, fail
  .endm

  check_ts zero
  illegal csrr t0, CSR_AMENLENB
  illegal csrr t0, CSR_AMEROWS
  illegal .4byte 0x60004077        /* mzero acc0 */
  csrs mstatus, s2
#ifdef NO_ZTT
  check_ts zero
  illegal .4byte 0x60004077
  illegal csrr t0, CSR_AMENLENB
#else
  check_ts s2
  csrr t0, CSR_AMENLENB
  li t1, EXPECT_BYTES
  bne t0, t1, fail
  csrr t0, CSR_AMEROWS
  li t1, EXPECT_ROWS
  bne t0, t1, fail
  illegal csrw CSR_AMEROWS, zero
  illegal csrw CSR_AMENLENB, zero
  la a0, scratch
  .4byte 0x60554077                /* mss.1r m0, (a0); store leaves TS unchanged */
  check_ts s2
  bltz t0, fail                    /* SD clear; no other extension is dirty */
  .4byte 0x60004077
  check_ts s1
  bgez t0, fail                    /* Dirty TS sets SD on both XLENs */
  .4byte 0x60104077                /* mdiscard */
  check_ts s2
  bltz t0, fail
#endif
  la t1, begin_signature
  li t0, 0x5a747450
  sw t0, 0(t1)
  li t0, 1
  j finish

  .balign 4
handler:
  beqz s0, fail
  csrr t3, mcause
  li t4, 2
  bne t3, t4, fail
  csrr t3, mepc
  bne t3, s0, fail
  addi t3, t3, 4                   /* All expected traps are 32-bit instructions. */
  csrw mepc, t3
  li s0, 0
  mret
fail:
  li t0, 3
finish:
  la t1, tohost
  sw zero, 4(t1)
  sw t0, 0(t1)
2: j 2b

  .bss
  .balign 64
scratch: .space 512                /* Largest tested M image: 16 * 32 bytes. */
  .section .tohost,"aw",@progbits
  .balign 64
  .globl tohost
tohost: .dword 0
  .balign 64
  .globl fromhost
fromhost: .dword 0
  .data
  .balign 4
  .globl begin_signature, end_signature
begin_signature: .word 0
end_signature:
