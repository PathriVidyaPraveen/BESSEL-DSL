#!/bin/sh
# the optimization pipeline must not change any result.
#   LLVM_ROOT=/path/to/llvm-17 sh tests/run_opt_check.sh     (from the repo root)

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${LLVM_ROOT:?set LLVM_ROOT to the LLVM/MLIR 17 install directory}"
OPT=${BESSEL_OPT:-$ROOT/mlir/build/bin/bessel-opt}
CC_BIN=${CC_BIN:-$LLVM_ROOT/bin/clang}
WORK=${WORK:-$ROOT/build/optcheck}
RT=$ROOT/runtime
PY=${PYTHON:-python3}
PIPE=${PIPE:---bessel-optimize}
EIGS_LIBS=${BESSEL_EIGS_LIBS:--larpack -llapack -lblas -lgfortran}
fail=0

[ -x "$OPT" ] || { echo "bessel-opt not found at $OPT (build mlir/ first)"; exit 2; }
mkdir -p "$WORK"
printf 'void bessel_main(void);\nint main(void) { bessel_main(); return 0; }\n' > "$WORK/main.c"

# lower <in.mlir> <out.ll>: affine/vector/scf/memref -> LLVM IR
# (order matters: vector-to-scf before lower-affine, vector-to-llvm before
#  the memref lowering)
lower() {
  "$LLVM_ROOT/bin/mlir-opt" "$1" \
      --convert-vector-to-scf --lower-affine --convert-scf-to-cf --convert-vector-to-llvm \
      --convert-complex-to-standard --convert-math-to-llvm --convert-math-to-libm \
      --convert-complex-to-llvm --arith-expand --expand-strided-metadata \
      --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
      --convert-cf-to-llvm --reconcile-unrealized-casts -o "$2.mlir" || return 1
  "$LLVM_ROOT/bin/mlir-translate" --mlir-to-llvmir "$2.mlir" -o "$2"
}

check() { # check <label> <command...>
  _k_label=$1; shift
  if "$@"; then echo "PASS $_k_label"; else echo "FAIL $_k_label"; fail=1; fi
}

# ---- 1. heat stencils ----
H=$WORK/heat
mkdir -p "$H"
for mode in plain opt; do
  for f in heat1d heat2d; do
    if [ $mode = plain ]; then cp "$ROOT/mlir/test/opt_apply/$f.mlir" "$H/$f.$mode.mlir"
    else "$OPT" "$ROOT/mlir/test/opt_apply/$f.mlir" "$PIPE" -o "$H/$f.$mode.mlir" || fail=1; fi
    lower "$H/$f.$mode.mlir" "$H/$f.$mode.ll" || fail=1
  done
  "$CC_BIN" -O2 -Wno-override-module "$H/heat1d.$mode.ll" "$H/heat2d.$mode.ll" \
      "$ROOT/tests/opt/heat_main.c" -lm -o "$H/heat_$mode" || fail=1
  (cd "$H" && ./heat_$mode > out_$mode.txt 2> time_$mode.txt)
done
check "heat stencils bit-identical with $PIPE" cmp -s "$H/out_plain.txt" "$H/out_opt.txt"
echo "  plain: $(cat "$H/time_plain.txt")"
echo "  opt  : $(cat "$H/time_opt.txt")"

# ---- 2. worked examples ----
for ex in 9_1_free_particle 9_2_barrier_2d 9_3_harmonic_tise 9_4_condensate_gpe 9_5_spinor_tdse; do
  d=$WORK/ex$ex; mkdir -p "$d/compiled" "$d/reference"
  src=$ROOT/examples/example_$ex.bessel; refargs=""
  # only the TISE program needs the eigensolver (as in the driver)
  if [ $ex = 9_3_harmonic_tise ]; then EIG="$RT/bessel_eigs.c"; LIBS="$EIGS_LIBS -lm"
  else EIG=""; LIBS="-lm"; fi
  if [ $ex = 9_2_barrier_2d ]; then   # 51 steps, as in run_p5.sh
    sed 's/to *20\.0;/to 0.51;/' "$src" > "$d/short.bessel"; src=$d/short.bessel; refargs=51
  fi
  if "$OPT" --emit-affine "$src" -o "$d/compiled/affine.mlir" &&
     "$OPT" "$d/compiled/affine.mlir" "$PIPE" -o "$d/compiled/opt.mlir" &&
     lower "$d/compiled/opt.mlir" "$d/compiled/prog.ll" &&
     "$CC_BIN" -O2 -Wno-override-module "$d/compiled/prog.ll" "$WORK/main.c" \
         "$RT/bessel_runtime.c" "$RT/bessel_runtime_mlir.c" ${EIG:+"$EIG"} \
         -I"$RT" $LIBS -o "$d/compiled/prog" &&
     (cd "$d/compiled" && ./prog > stdout.txt) &&
     "$CC_BIN" -O2 "$ROOT/examples/example_$ex.c" "$RT/bessel_runtime.c" -I"$RT" -lm \
         -o "$d/reference/ref" &&
     (cd "$d/reference" && ./ref $refargs > stdout.txt 2> stderr.txt); then
    check "$ex scalars" $PY "$ROOT/tests/p5/compare.py" scalars \
        "$d/compiled/stdout.txt" "$d/reference/stdout.txt" 1e-9
    for f in "$d"/reference/*.csv; do
      [ -e "$f" ] || continue
      n=$(basename "$f")
      check "$ex $n" $PY "$ROOT/tests/p5/compare.py" csv "$d/compiled/$n" "$f" 1e-9
    done
  else
    echo "FAIL $ex (build or run)"; fail=1
  fi
done

[ $fail -eq 0 ] && echo "Optimization checks: ALL PASS" || echo "Optimization checks: FAILURES"
exit $fail