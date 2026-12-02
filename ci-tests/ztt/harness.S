# Shared part of the generated Ztt tests (ci-tests/ztt/gen_tests.py).
# s8: case number; s9: expected mcause; s10: trap taken; s11: length of the
# instruction expected to trap, 0 when no trap is expected.

  .text
check:                          # a0: result, a1: expected, a2: bytes
  beqz a2, 2f
1:
  lbu t1, 0(a0)
  lbu t2, 0(a1)
  bne t1, t2, 3f
  addi a0, a0, 1
  addi a1, a1, 1
  addi a2, a2, -1
  bnez a2, 1b
2:
  ret
3:
  mv s7, a2
  j fail_mismatch

copy:                           # a0: destination, a1: source, a2: bytes
  beqz a2, 2f
1:
  lbu t1, 0(a1)
  sb t1, 0(a0)
  addi a0, a0, 1
  addi a1, a1, 1
  addi a2, a2, -1
  bnez a2, 1b
2:
  ret

  .balign 4
trap_handler:
  beqz s11, fail_trap
  csrr t6, mcause
  bne t6, s9, fail_trap
  csrr t6, mepc
  add t6, t6, s11
  csrw mepc, t6
  li s10, 1
  li s11, 0
  mret

putc:                           # a0: character; returns through t3
#if __riscv_xlen == 64
  li t5, 0x0101000000000000
  or t5, t5, a0
  la t4, tohost
  sd t5, 0(t4)
#else
  li t5, 0x2000                 # FS on: tohost is written in one 64-bit store
  csrs mstatus, t5
  la t4, putc_buf
  sw a0, 0(t4)
  li t5, 0x01010000
  sw t5, 4(t4)
  fld ft0, 0(t4)
  la t4, tohost
  fsd ft0, 0(t4)
#endif
1:                              # the host clears tohost once it has the character
  lw t5, 0(t4)
  bnez t5, 1b
  jr t3

puts:                           # a1: string; returns through ra
  lbu a0, 0(a1)
  beqz a0, 1f
  jal t3, putc
  addi a1, a1, 1
  j puts
1:
  ret

puthex:                         # a2: value; returns through ra
  li t1, __riscv_xlen - 4
1:
  srl a0, a2, t1
  andi a0, a0, 15
  li t2, 10
  blt a0, t2, 2f
  addi a0, a0, 'a' - '0' - 10
2:
  addi a0, a0, '0'
  jal t3, putc
  addi t1, t1, -4
  bgez t1, 1b
  ret

fail_mismatch:
  la a1, msg_fail
  call puts
  mv a2, s8
  call puthex
  la a1, msg_mismatch
  call puts
  mv a2, s7
  call puthex
  j fail_exit

fail_trap:
  la a1, msg_fail
  call puts
  mv a2, s8
  call puthex
  la a1, msg_trap
  call puts
  csrr a2, mcause
  call puthex
  la a1, msg_tval
  call puts
  csrr a2, mtval
  call puthex
  j fail_exit

fail_notrap:
  la a1, msg_fail
  call puts
  mv a2, s8
  call puthex
  la a1, msg_notrap
  call puts
  j fail_exit

fail_exit:
  li a0, '\n'
  jal t3, putc
  li t0, 3
  j exit

pass:
  mv s7, a0
  la a1, msg_pass
  call puts
  mv a2, s7
  call puthex
  li a0, '\n'
  jal t3, putc
  li t0, 1
exit:
  la t1, tohost
  sw zero, 4(t1)
  sw t0, 0(t1)
1:
  j 1b

  .section .rodata
msg_fail:     .asciz "FAIL case 0x"
msg_mismatch: .asciz ": mismatch, bytes left 0x"
msg_trap:     .asciz ": unexpected trap, mcause 0x"
msg_tval:     .asciz " mtval 0x"
msg_notrap:   .asciz ": expected trap not taken"
msg_pass:     .asciz "PASS, cases 0x"

  .data
  .balign 8
putc_buf: .dword 0

  .section .tohost, "aw", @progbits
  .balign 64
  .globl tohost
tohost: .dword 0
  .balign 64
  .globl fromhost
fromhost: .dword 0
