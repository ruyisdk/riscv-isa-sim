# Ztt source map

Ztt (attached matrix, explicitly typed) follows the draft in
ptomsich/riscv-isa-manual, branch `ame-explicitly-typed`, commit `a993880f`
(`src/unpriv/ztt.adoc` and `src/unpriv/ztt-insns/*.adoc`). The 64-bit
instructions use the Zl 64-bit encoding, so Ztte implies Zl.

## Files

| File | Contents |
|---|---|
| `ztt_encoding.h` | Opcode, MATCH/MASK of every instruction, CSR numbers. Header only. |
| `ztt_types.{h,cc}` | Datatype table (`ztt_tinfo`), extension capabilities (`ztt_caps_t`), and the legality tables: which mmacc/mmaccn/mmaccs/mcvt datatype tuples exist under which extensions. |
| `ztt_fp.{h,cc}` | Bit-exact number formats: decode any datatype to an exact value, encode with any rounding mode and saturation, integer fitting and rounding shifts, and the f128 helpers (softfloat, round-to-odd) used by the matrix multiply and by mexp2/mrec/mrsqrt. |
| `ztt_unit.{h,cc}` | `ztt_unit_t`, the matrix state of a hart, plus one `exec_*` method per instruction family. Each method checks the encoding, reads its operands, evaluates into a local buffer, and commits once. |
| `insns/ztt_*.h` | One-line handlers that call `P.ZTT.exec_*`. |
| `../ci-tests/ztt/` | Independent Python reference model and generated bare-metal tests (`run.sh`). |

Hooks elsewhere: `isa_parser.h` and `disasm/isa_parser.cc` (extensions and
implies), `processor.{h,cc}` (the `ZTT` member, N/RLEN checks, CSRs),
`csrs.{h,cc}` (mstatus.TS, `ztt_csr_t`), `cfg.{h,cc}` and `spike_main/spike.cc`
(`--ztt-n`, `--ztt-rlen`), `disasm/disasm.cc` (`add_ztt_insns`), and
`riscv.mk.in`.

## Changing the opcode

The draft leaves the major opcode of the 64-bit instructions OPEN. This
model uses the Zl custom space: zlop (inst[6:5]) = `10`, zlmaj (inst[36:34])
= `101` in this xamept0p4 interop build (`000` on the original branch). To move it:

1. Edit `ZTT_ZLOP` and `ZTT_ZLMAJ` at the top of `riscv/ztt_encoding.h`.
   Every 64-bit MATCH is built from them; nothing else in C++ hard-codes the
   opcode.
2. Edit `ZLOP, ZLMAJ` at the top of `ci-tests/ztt/ztt_ops.py`.
3. Rebuild and run `make check`, which fails on an overlap with another
   instruction, then `ci-tests/ztt/run.sh`.

Values you cannot use: zlop `01` (Sail `test_zl_fetch` uses it for illegal
instructions), zlop/zlmaj `00/000` and `11/000`-`11/010` (taken by Zl), and
zlmaj `111` (a length marker, not a 64-bit instruction).

The 32-bit forms live in OP-VE (`1110111`) with funct3 = `100`
(`ZTT32_MATCH_BASE`). They are also an assumption; change them in the same
header and in `e32` in `ztt_ops.py`.

## Parameters and implementation choices

| Item | Choice |
|---|---|
| N, RLEN | `--ztt-n` (default 16) and `--ztt-rlen` (default 16N). N must be a nonzero multiple of 4 and at most 1024; RLEN a multiple of 64; with Zttc RLEN must be 16N, without it one of 2N, 4N, 8N, 16N. |
| R | 8 accumulator registers with Zttc, 4 without. |
| CSRs | `amenlenb` (0xCC1) = RLEN/8 and `amerows` (0xCC2) = N for xamept0p4, read-only; illegal while TS is Off. |
| mstatus.TS | Bits 26:25, also in sstatus and vsstatus. Any instruction that writes matrix state sets TS to Dirty (and SD); stores do not. TS resets to Off. mdiscard sets TS to Initial. |
| Matrix multiply numerics | (P=1, psm=0, rnd=xct) for every width. Each sub-dot-product of W = 16/max(w1, w2) products (W = 1 at 16 bits and above) is summed exactly in f128 with round-to-odd, then `C <- round_rm(C + S)` with saturation per update. An exact zero sum under RDN is -0 (IEEE sign rule). |
| Block-scaled mmaccs | The scale 2^(ea+eb-254) is encoded to FP32 with rm and sat, then multiplies S exactly; an infinite scaled S with sat becomes +-FLT_MAX; a 0xff scale makes C the canonical NaN. |
| mexp2, mrec, mrsqrt | Computed in f128 (exp2 by series with a sticky bit), rounded with RNE; exact results stay exact. |
| E5M2 NaNs | Quiet when the top mantissa bit is 1, signaling otherwise, as in IEEE binary formats. |
| Reserved rounding | DYN with frm >= 5 is illegal; rm = 6 is reserved; ROD is reserved when the destination is an integer type. |
| Part index (UNSPECIFIED) | An accumulator part index of 16N/RLEN or more is an illegal instruction. |
| Loads | Read all elements before writing any, so a fault leaves the destination unchanged. |
| Misaligned access | Address-misaligned exception with tval = base address. |
| Reductions | mredmax/mredmin are not implemented: the draft gives no encoding. |

## Testing

    cd build && make -j && make check          # builds, checks opcode overlap
    ci-tests/ztt/run.sh                         # five configurations, 300 cases each
    ci-tests/ztt/run.sh full4:7:1000           # CONFIG:SEED:COUNT

`gen_tests.py` draws random cases (including illegal encodings, misaligned
addresses, and TS/FS Off) and computes the expected registers, memory, and
fflags with `ztt_model.py`/`ztt_ops.py`, which do not share code with the C++
model. A failure prints the case number; the case is commented in
`build/ztt-tests/<config>-<seed>.S`.
