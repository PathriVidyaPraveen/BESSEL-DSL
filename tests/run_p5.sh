#!/bin/sh
# Person 5 check: TDSE / GPE code generation, end to end.
#
#   LLVM_ROOT=/path/to/llvm-17 sh tests/run_p5.sh        (from the repo root)
#
# Each worked example is compiled  .bessel -> bessel-opt --emit-affine ->
# mlir-opt (standard lowering to the LLVM dialect) -> mlir-translate -> clang,
# linked with runtime/, run, and compared with Person 1's reference C program
# (examples/example_9_*.c):
#   9.1  free particle, 1D periodic        total probability + density
#   9.2  2D barrier, ADI periodic          density (51 steps, both sweep orders)
#   9.4  GPE condensate, 1D absorbing      density (Picard every step)
#   9.5  spinor, SI units, 1D periodic     energy + spin_z
# plus conservation of the total probability (9.1) and spin_z (9.5).
# The lowering pipeline below is only a test harness; the real driver and
# optimization pipeline are Person 6's.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${LLVM_ROOT:?set LLVM_ROOT to the LLVM/MLIR 17 install directory}"
OPT=${BESSEL_OPT:-$ROOT/mlir/build/bin/bessel-opt}
CC_BIN=${CC_BIN:-$LLVM_ROOT/bin/clang}
WORK=${WORK:-$ROOT/build/p5}
RT=$ROOT/runtime
PY=${PYTHON:-python3}  # tests/p5/compare.py needs only the standard library
fail=0

[ -x "$OPT" ] || { echo "bessel-opt not found at $OPT (build mlir/ first)"; exit 2; }
mkdir -p "$WORK"
printf 'void bessel_main(void);\nint main(void) { bessel_main(); return 0; }\n' > "$WORK/main.c"

# compile <file.bessel> <out_dir>  ->  <out_dir>/prog
compile() {   # (helper variables are prefixed: POSIX sh has no locals)
  _c_src=$1; _c_dir=$2
  mkdir -p "$_c_dir"
  "$OPT" --emit-affine "$_c_src" -o "$_c_dir/affine.mlir" || return 1
  "$LLVM_ROOT/bin/mlir-opt" "$_c_dir/affine.mlir" \
      --lower-affine --convert-scf-to-cf --convert-complex-to-standard \
      --convert-math-to-llvm --convert-math-to-libm --convert-complex-to-llvm --arith-expand \
      --expand-strided-metadata --finalize-memref-to-llvm --convert-arith-to-llvm \
      --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
      -o "$_c_dir/llvm.mlir" || return 1
  "$LLVM_ROOT/bin/mlir-translate" --mlir-to-llvmir "$_c_dir/llvm.mlir" -o "$_c_dir/prog.ll" || return 1
  "$CC_BIN" -O2 -Wno-override-module "$_c_dir/prog.ll" "$WORK/main.c" \
      "$RT/bessel_runtime.c" "$RT/bessel_runtime_mlir.c" -I"$RT" -lm -o "$_c_dir/prog"
}

# reference <example.c> <out_dir> [args]  ->  runs it in <out_dir>
reference() {
  _r_c=$1; _r_dir=$2; shift 2
  mkdir -p "$_r_dir"
  "$CC_BIN" -O2 "$_r_c" "$RT/bessel_runtime.c" -I"$RT" -lm -o "$_r_dir/ref" || return 1
  (cd "$_r_dir" && ./ref "$@" > stdout.txt 2> stderr.txt)
}

run() { (cd "$1" && ./prog > stdout.txt); }

check() { # check <label> <command...>
  _k_label=$1; shift
  if "$@"; then echo "PASS $_k_label"; else echo "FAIL $_k_label"; fail=1; fi
}

TOL=1e-9

for ex in 9_1_free_particle 9_4_condensate_gpe 9_5_spinor_tdse; do
  src=$ROOT/examples/example_$ex.bessel
  out=$WORK/ex$ex
  if compile "$src" "$out/compiled" && run "$out/compiled" &&
     reference "$ROOT/examples/example_$ex.c" "$out/reference"; then
    check "$ex scalars" $PY "$ROOT/tests/p5/compare.py" scalars \
        "$out/compiled/stdout.txt" "$out/reference/stdout.txt" $TOL
    for f in "$out"/reference/*.csv; do
      [ -e "$f" ] || continue
      n=$(basename "$f")
      check "$ex $n" $PY "$ROOT/tests/p5/compare.py" csv "$out/compiled/$n" "$f" $TOL
    done
  else
    echo "FAIL $ex (build or run)"; fail=1
  fi
done
check "9_1 total probability conserved" $PY "$ROOT/tests/p5/compare.py" conserved \
    "$WORK/ex9_1_free_particle/compiled/stdout.txt" total_probability 1e-10
check "9_5 spin_z conserved" $PY "$ROOT/tests/p5/compare.py" conserved \
    "$WORK/ex9_5_spinor_tdse/compiled/stdout.txt" spin_z 1e-10

# 9.2: 2000 steps on a 1000 x 1000 grid is long; 51 steps exercise both ADI
# sweep orders and end on an even step. The reference takes nsteps as argv[1].
out=$WORK/ex9_2_barrier_2d
mkdir -p "$out"
sed 's/to *20\.0;/to 0.51;/' "$ROOT/examples/example_9_2_barrier_2d.bessel" > "$out/short.bessel"
if compile "$out/short.bessel" "$out/compiled" && run "$out/compiled" &&
   reference "$ROOT/examples/example_9_2_barrier_2d.c" "$out/reference" 51; then
  check "9_2_barrier_2d probability_density.csv (51 steps)" $PY "$ROOT/tests/p5/compare.py" csv \
      "$out/compiled/probability_density.csv" "$out/reference/probability_density.csv" $TOL
else
  echo "FAIL 9_2_barrier_2d (build or run)"; fail=1
fi

[ $fail -eq 0 ] && echo "Person 5 checks: ALL PASS" || echo "Person 5 checks: FAILURES"
exit $fail