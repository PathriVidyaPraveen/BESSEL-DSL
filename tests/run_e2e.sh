#!/bin/sh
# End-to-end test of the whole compiler through the driver.

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BESSEL=${BESSEL:-$ROOT/mlir/build/bin/bessel}
CC_REF=${CC_REF:-cc}
WORK=${WORK:-$ROOT/build/e2e}
RT=$ROOT/runtime
PY=${PYTHON:-python3}
TOL=1e-9
fail=0

[ -x "$BESSEL" ] || { echo "driver not found at $BESSEL (build mlir/ first)"; exit 2; }
mkdir -p "$WORK"

check() { # check <label> <command...>
  _k_label=$1; shift
  if "$@" > "$WORK/last_check.txt" 2>&1; then echo "PASS $_k_label"
  else echo "FAIL $_k_label"; sed 's/^/     /' "$WORK/last_check.txt"; fail=1; fi
}

# expect_exit <label> <wanted status> <command...>
expect_exit() {
  _e_label=$1; _e_want=$2; shift 2
  "$@" > /dev/null 2>&1
  _e_got=$?
  if [ "$_e_got" -eq "$_e_want" ]; then echo "PASS $_e_label (exit $_e_got)"
  else echo "FAIL $_e_label (exit $_e_got, wanted $_e_want)"; fail=1; fi
}

# ---- 1. worked examples against the references ----
for ex in 9_1_free_particle 9_2_barrier_2d 9_3_harmonic_tise 9_4_condensate_gpe 9_5_spinor_tdse; do
  d=$WORK/ex$ex
  mkdir -p "$d/reference"
  src=$ROOT/examples/example_$ex.bessel; refargs=""
  if [ $ex = 9_2_barrier_2d ]; then
    sed 's/to *20\.0;/to 0.51;/' "$src" > "$d/short.bessel"; src=$d/short.bessel; refargs=51
  fi
  if ! "$CC_REF" -O2 "$ROOT/examples/example_$ex.c" "$RT/bessel_runtime.c" -I"$RT" -lm \
         -o "$d/reference/ref" ||
     ! (cd "$d/reference" && ./ref $refargs > stdout.txt 2> stderr.txt); then
    echo "FAIL $ex (reference program)"; fail=1; continue
  fi
  for mode in opt O0; do
    flags=""; [ $mode = O0 ] && flags=-O0
    mkdir -p "$d/$mode"
    if "$BESSEL" $flags "$src" -o "$d/$mode/prog" && (cd "$d/$mode" && ./prog > stdout.txt); then
      check "$ex [$mode] scalars" $PY "$ROOT/tests/p5/compare.py" scalars \
          "$d/$mode/stdout.txt" "$d/reference/stdout.txt" $TOL
      for f in "$d"/reference/*.csv; do
        [ -e "$f" ] || continue
        n=$(basename "$f")
        check "$ex [$mode] $n" $PY "$ROOT/tests/p5/compare.py" csv "$d/$mode/$n" "$f" $TOL
      done
    else
      echo "FAIL $ex [$mode] (compile or run)"; fail=1
    fi
  done
done

# TISE: the energy must also be close to the exact discrete value
# E0(h) = 0.5 - h^2/32 = 0.499921875 for h = 0.05 (spec 9.3)
check "9_3 energy close to 0.5 - h^2/32" $PY -c "
import re,sys
t=open('$WORK/ex9_3_harmonic_tise/opt/stdout.txt').read()
e=float(re.search(r'energy = ([-0-9.e+]+)',t).group(1))
sys.exit(0 if abs(e-0.499921875) < 1e-6 else 1)"

# ---- 2. exit status ----
B=$WORK/bad; mkdir -p "$B"
EX3=$ROOT/examples/example_9_3_harmonic_tise.bessel
sed 's/real omega = 1.0;/real omega = 1.0; real bad = 2i;/' "$EX3" > "$B/lexical.bessel"
sed 's/real omega = 1.0;/real omega = 1.0 real x2 = 3.0;/' "$EX3" > "$B/syntax.bessel"
sed 's/dirichlet(0.0);/absorbing(width = 1.0, strength = 0.1);/' "$EX3" > "$B/semantic.bessel"
sed 's/-(hbar \* hbar \/ (2 \* mass)) \* laplacian/(hbar * hbar \/ (2 * mass)) * laplacian/' \
    "$EX3" > "$B/tise_sign.bessel"
sed 's/field psi : complex;/field psi : complex[2];/' "$EX3" > "$B/tise_arity.bessel"
expect_exit "valid program"          0 "$BESSEL" "$EX3" -o "$B/ok"
expect_exit "lexical error"          1 "$BESSEL" "$B/lexical.bessel" -o "$B/x"
expect_exit "syntax error"           1 "$BESSEL" "$B/syntax.bessel" -o "$B/x"
expect_exit "semantic error"         3 "$BESSEL" "$B/semantic.bessel" -o "$B/x"
expect_exit "missing input file"     1 "$BESSEL" "$B/no_such_file.bessel"
expect_exit "unknown option"         2 "$BESSEL" --no-such-option "$EX3"
expect_exit "no input"               2 "$BESSEL"
expect_exit "semantic error (TISE kinetic sign)" 3 "$BESSEL" "$B/tise_sign.bessel" -o "$B/x"
expect_exit "semantic error (TISE spinor field)" 3 "$BESSEL" "$B/tise_arity.bessel" -o "$B/x"
# a .mlir input without bessel_main cannot become a program: back-end error
expect_exit "back-end error (no bessel_main)" 4 "$BESSEL" "$ROOT/mlir/test/opt_refuse/call_in_body.mlir" -o "$B/x"

# ---- 3. emit stages ----
for k in stencil bessel affine llvm; do
  check "--emit=$k" sh -c "\"$BESSEL\" --emit=$k \"$EX3\" -o \"$B/out.$k\" && test -s \"$B/out.$k\""
done

[ $fail -eq 0 ] && echo "End-to-end checks: ALL PASS" || echo "End-to-end checks: FAILURES"
exit $fail