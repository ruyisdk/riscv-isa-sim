#!/usr/bin/env bash
# See LICENSE for license details.
set -eu
d=$(cd "$(dirname "$0")" && pwd)
spike=${SPIKE:-$d/../../build/spike}
out=${OUT:-$d/../../build/ztt-state}
mkdir -p "$out"

run_guest() {
  local isa=$1 n=$2 bytes=$3
  shift 3
  local base="$out/$isa-$n"
  local defs=("-DEXPECT_ROWS=$n" "-DEXPECT_BYTES=$bytes")
  if (( n == 0 )); then defs+=(-DNO_ZTT); fi
  "${CLANG:-clang}" --target="riscv$x-unknown-elf" -march="rv${x}gc" \
    -mno-relax "-I$d/../../riscv" "${defs[@]}" -c "$d/state.S" -o "$base.o"
  "${LLD:-ld.lld}" -T "$d/link.ld" "$base.o" -o "$base.elf"
  : > "$base.signature"
  "$spike" -m16 --instructions=200000 "--isa=$isa" "$@" \
    "+signature=$base.signature" +signature-granularity=4 "$base.elf"
  grep -qx 5a747450 "$base.signature"
  echo "$isa (rows=$n, bytes=$bytes): ok"
}

reject() {
  local variant=$1 diagnostic=$2
  shift 2
  local log="$out/rv$x-$variant-negative.log"
  if "$spike" -m16 --instructions=200000 "$@" "$out/rv${x}imac_zl-0.elf" >"$log" 2>&1; then
    echo "accepted invalid geometry: $*" >&2
    return 1
  fi
  grep -Fq "$diagnostic" "$log"
  echo "$variant (rv$x): rejected"
}

for x in 32 64; do
  run_guest "rv${x}imac_zl" 0 0
  run_guest "rv${x}imac_ztte" 16 32
  run_guest "rv${x}imac_ztte" 8 8 --ztt-n=8 --ztt-rlen=64
  run_guest "rv${x}imac_zttc" 4 8 --ztt-n=4
  reject odd-n 'Ztt N' "--isa=rv${x}imac_ztte" --ztt-n=5
  reject excessive-n 'Ztt N' "--isa=rv${x}imac_ztte" --ztt-n=1028
  reject fraction-rlen 'invalid Ztt RLEN' "--isa=rv${x}imac_ztte" --ztt-n=4 --ztt-rlen=32
  reject wrong-ratio 'invalid Ztt RLEN' "--isa=rv${x}imac_ztte" --ztt-n=16 --ztt-rlen=192
  reject compact-rlen 'invalid Ztt RLEN' "--isa=rv${x}imac_zttc" --ztt-n=8 --ztt-rlen=64
done
