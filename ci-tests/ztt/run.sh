#!/bin/bash
# Generates, builds, and runs the Ztt tests on Spike.
# usage: run.sh [CONFIG[:SEED[:COUNT]] ...]   (default: every configuration)
set -e
D=$(cd "$(dirname "$0")" && pwd)
SPIKE=${SPIKE:-$D/../../build/spike}
CLANG=${CLANG:-/opt/homebrew/opt/llvm@21/bin/clang}
LLD=${LLD:-/opt/homebrew/opt/lld@21/bin/ld.lld}
OUT=${OUT:-$D/../../build/ztt-tests}
mkdir -p "$OUT"
[ $# -gt 0 ] || set -- full4:1 full8:2 zttc:3 ztte:4 rv32:5
status=0
for spec in "$@"; do
  IFS=: read -r cfg seed count <<< "$spec"
  seed=${seed:-1}; count=${count:-300}
  base="$OUT/$cfg-$seed"
  python3 "$D/gen_tests.py" "$cfg" "$base.S" "$seed" "$count"
  xlen=$(python3 "$D/gen_tests.py" --xlen "$cfg")
  "$CLANG" --target=riscv$xlen-unknown-elf -march=rv${xlen}gc -mno-relax -c "$base.S" -o "$base.o"
  "$LLD" -T "$D/link.ld" "$base.o" -o "$base.elf"
  args=$(python3 "$D/gen_tests.py" --spike-args "$cfg")
  if "$SPIKE" $args "$base.elf"; then echo "$cfg-$seed: ok"; else echo "$cfg-$seed: FAILED"; status=1; fi
done
exit $status
