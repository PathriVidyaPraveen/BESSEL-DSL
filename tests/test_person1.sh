#!/bin/sh
# Person 1 test suite: front-end fixes, equation normalization, --emit-stencil,
# and the naive C reference programs.
# Run from BESSEL-DSL/:   sh tests/test_person1.sh
# Env: BIN=path/to/bessel (default ./build/bessel), SKIP_REFS=1 to skip C references,
#      REF_STEPS_2D=N (time steps for the slow 2D example, default 20)
BIN=${BIN:-./build/bessel}
T=${TMPDIR:-/tmp}/p1_tests.$$
REF=build/ref
REF_STEPS_2D=${REF_STEPS_2D:-20}
fail=0
mkdir -p "$T" "$REF"
trap 'rm -rf "$T"' EXIT

ok()  { echo "PASS: $1"; }
bad() { echo "FAIL: $1"; fail=1; }

# mk_prog <rhs> [extra top-level declarations]  ->  $T/prog.bessel
mk_prog() {
cat > "$T/prog.bessel" <<PROG
domain x = [0, 10] step 0.1;
real hbar = 1.0;
real mass = 1.0;
real A = 2.0;
real dt = 0.01;
field psi : complex;
field V : real;
initial V(x) = 0.5 * x^2;
initial psi(x) = exp(-(x - 5.0)^2);
operator H = kinetic(mass) + potential(V);
$2
equation TDSE {
    i * hbar * ddt(psi) = $1;
}
boundary psi {
    periodic;
}
evolve psi {
    from 0.0;
    to 1.0;
    step dt;
}
observable total_probability = integrate(abs(psi)^2);
PROG
}

K='-(hbar * hbar / (2 * mass)) * laplacian(psi)'
VALID_RHS='-(hbar * hbar / (2 * mass)) * laplacian(psi) + V * psi'

# run_case <description> <expected_rc> <expected_error_lines> [forbidden text]
run_case() {
    desc=$1; erc=$2; nerr=$3; forbid=$4
    "$BIN" "$T/prog.bessel" > "$T/out.txt" 2> "$T/err.txt"
    rc=$?
    n=$(grep -c 'error:' "$T/err.txt")
    if [ "$rc" -ne "$erc" ]; then
        bad "$desc (exit code $rc, expected $erc)"; sed 's/^/    /' "$T/err.txt"; return
    fi
    if [ "$n" -ne "$nerr" ]; then
        bad "$desc (got $n 'error:' lines, expected $nerr)"; sed 's/^/    /' "$T/err.txt"; return
    fi
    if [ -n "$forbid" ] && grep -Fq "$forbid" "$T/err.txt"; then
        bad "$desc (unexpected follow-up: $forbid)"; sed 's/^/    /' "$T/err.txt"; return
    fi
    ok "$desc"
}

if [ ! -x "$BIN" ]; then
    echo "compiler binary $BIN not found; run 'make' first (or set BIN=...)"
    exit 1
fi

echo "== Test 1: imaginary literals (lexer) =="
for lit in 2i 2.5i; do
    mk_prog "$VALID_RHS" "real lit_test = $lit;"
    "$BIN" "$T/prog.bessel" > "$T/out.txt" 2> "$T/err.txt"; rc=$?
    n=$(grep -Fc 'imaginary literals are not supported, write 2 * i' "$T/err.txt")
    s=$(grep -c 'syntax error' "$T/err.txt")
    if [ "$rc" -eq 1 ] && [ "$n" -eq 1 ] && [ "$s" -eq 0 ]; then
        ok "'$lit' gives one specific lexical error and no syntax error"
    else
        bad "'$lit': rc=$rc, specific msgs=$n, syntax errors=$s"; sed 's/^/    /' "$T/err.txt"
    fi
done

echo "== Test 2: 'i' as a loop variable =="
mk_prog "$VALID_RHS" 'real loop_a() { real s = 0.0; for (int i = 0; i < 3; i = i + 1) { s = s + 1.0; } return s; }'
"$BIN" "$T/prog.bessel" > "$T/out.txt" 2> "$T/err.txt"; rc=$?
n=$(grep -Fc "'i' is the imaginary unit and cannot be used as a loop variable" "$T/err.txt")
g=$(grep -Fc "is predefined" "$T/err.txt")
if [ "$rc" -eq 3 ] && [ "$n" -ge 1 ] && [ "$g" -eq 0 ]; then
    ok "for (int i ...) gets the dedicated message, not the generic 'predefined' one"
else
    bad "for (int i ...): rc=$rc, dedicated=$n, generic=$g"; sed 's/^/    /' "$T/err.txt"
fi

echo "== Test 3: duplicate error in for (i = 0; ...; i = i + 1) =="
mk_prog "$VALID_RHS" 'int loop_b() { int k = 0; for (i = 0; k < 3; i = i + 1) { k = k + 1; } return k; }'
run_case "assigning to i in a for loop is reported once" 3 1

echo "== Test 4: valid equation forms (exit 0, no errors) =="
n=0
while IFS='|' read -r label rhs; do
    [ -z "$label" ] && continue
    mk_prog "$rhs"
    run_case "valid: $label" 0 0 "exactly one kinetic term"
done <<CASES
-hbar*hbar*laplacian(psi)/(2*mass)|-hbar * hbar * laplacian(psi) / (2 * mass) + V * psi
-laplacian(psi)/A|-laplacian(psi) / A + V * psi
-laplacian(psi)/2.0|-laplacian(psi) / 2.0 + V * psi
psi/A|$K + psi / A
V*psi/A|$K + V * psi / A
psi/V|$K + psi / V
psi/(1+x^2)|$K + psi / (1 + x^2)
H(psi)/A|H(psi) / A
(-0.5*laplacian(psi) + V*psi)/A|(-0.5 * laplacian(psi) + V * psi) / A
0.5*(-laplacian(psi) + V*psi)|0.5 * (-laplacian(psi) + V * psi)
0.5 * -laplacian(psi)|0.5 * -laplacian(psi) + V * psi
CASES

echo "== Test 5: rejected forms (exit 3, exactly one error, no cascade) =="
mk_prog "$K + A / psi"
run_case "rejected: A/psi (field in denominator)" 3 1 "exactly one kinetic term"
mk_prog "laplacian(psi) / (1 + x^2) + V * psi"
run_case "rejected: laplacian(psi)/(1+x^2) (non-constant kinetic coeff)" 3 1 "exactly one kinetic term"
mk_prog "laplacian(psi / A) + V * psi"
run_case "rejected: laplacian(psi/A) (argument is not the field)" 3 1 "exactly one kinetic term"
mk_prog "$K + psi / 0"
run_case "rejected: psi/0 (division by zero)" 3 1 "exactly one kinetic term"
mk_prog "laplacian(psi) / 0.0 + V * psi"
run_case "rejected: laplacian(psi)/0.0 (division by zero)" 3 1 "exactly one kinetic term"
mk_prog "$K + V * psi / (A - 2.0)"
run_case "rejected: V*psi/(A-2.0) (constant zero denominator)" 3 1 "exactly one kinetic term"
mk_prog "$K + 5 + A / psi"
run_case "two independent bad terms give two errors" 3 2 "exactly one kinetic term"
mk_prog "$VALID_RHS" 'operator T = kinetic(mass) / 2.0;'
run_case "rejected: operator T = kinetic(mass) / 2.0" 3 1
mk_prog "$VALID_RHS" 'observable bad_obs = expectation(H / A, psi);'
run_case "rejected: expectation(H / A, psi)" 3 1
mk_prog "$VALID_RHS" 'operator T1 = 0.5 * kinetic(mass); operator T2 = (1 / A) * kinetic(mass);'
run_case "accepted: 0.5 * kinetic(mass) and (1/A) * kinetic(mass)" 0 0

echo "== Test 6: --emit-stencil on the five worked examples =="
for e in 9_1_free_particle 9_2_barrier_2d 9_3_harmonic_tise 9_4_condensate_gpe 9_5_spinor_tdse; do
    "$BIN" --emit-stencil "examples/example_$e.bessel" > "$T/st.txt" 2> "$T/st_err.txt"; rc=$?
    if [ "$rc" -eq 0 ] && grep -q 'Spatial Discretization' "$T/st.txt" && grep -q 'Observables' "$T/st.txt"; then
        ok "--emit-stencil example_$e"
    else
        bad "--emit-stencil example_$e (rc=$rc)"; head -5 "$T/st_err.txt" | sed 's/^/    /'
    fi
done
"$BIN" --emit-stencil examples/example_9_1_free_particle.bessel | grep -q 'N = M)' \
    && ok "periodic example reports N = M" || bad "periodic example should report N = M"
"$BIN" --emit-stencil examples/example_9_4_condensate_gpe.bessel | grep -q 'N = M + 1' \
    && ok "non-periodic example reports N = M + 1" || bad "non-periodic example should report N = M + 1"


echo "== Test 6b: several nonlinear terms add up in the stencil IR =="
cat > "$T/gpe2.bessel" <<GPE2
domain x = [0, 10] step 0.1;
real hbar = 1.0;
real mass = 1.0;
real g = 1.5;
real dt = 0.01;
field psi : complex;
initial psi(x) = exp(-(x - 5.0)^2);
equation GPE {
    i * hbar * ddt(psi) = -(hbar * hbar / (2 * mass)) * laplacian(psi) + abs(psi)^2 * psi * g + g * abs(psi)^2 * psi;
}
boundary psi {
    periodic;
}
evolve psi {
    from 0.0;
    to 1.0;
    step dt;
}
GPE2
"$BIN" --emit-stencil "$T/gpe2.bessel" > "$T/st.txt" 2>&1
grep -q 'Coefficient g = 3$' "$T/st.txt" && ok "two nonlinear terms 1.5 + 1.5 give coefficient 3" \
    || bad "two nonlinear terms should give coefficient 3"

if [ -n "$SKIP_REFS" ]; then
    echo "SKIP_REFS set: skipping Test 7"
else
echo "== Test 7: naive C reference programs =="
for e in 9_1_free_particle 9_2_barrier_2d 9_3_harmonic_tise 9_4_condensate_gpe 9_5_spinor_tdse; do
    if gcc -std=c11 -O2 -Wall -o "$REF/example_$e" "examples/example_$e.c" runtime/bessel_runtime.c -lm 2> "$T/cc.txt"; then
        ok "compile example_$e.c"
    else
        bad "compile example_$e.c"; sed 's/^/    /' "$T/cc.txt"
    fi
done
ROOT=$(pwd)
runref() {  # runref <name> [args]  -> stdout in $T/ref_out.txt, cwd = $T/run_<name>
    name=$1; shift
    mkdir -p "$T/run_$name"
    ( cd "$T/run_$name" && "$ROOT/$REF/example_$name" "$@" > "$T/ref_out.txt" 2> "$T/ref_err.txt" )
}
awk_ok() { awk "BEGIN{exit !($1)}"; }

if [ -x "$REF/example_9_1_free_particle" ]; then
    runref 9_1_free_particle; rc=$?
    p0=$(grep total_probability "$T/ref_out.txt" | sed -n 1p | awk '{print $3}')
    p1=$(grep total_probability "$T/ref_out.txt" | sed -n 2p | awk '{print $3}')
    if [ "$rc" -eq 0 ] && awk_ok "($p1 - $p0) < 1e-5 * $p0 && ($p0 - $p1) < 1e-5 * $p0" && [ -s "$T/run_9_1_free_particle/probability_density.csv" ]; then
        ok "9.1 total probability conserved ($p0 -> $p1), CSV written"
    else bad "9.1 probability conservation ($p0 -> $p1)"; fi
fi
if [ -x "$REF/example_9_2_barrier_2d" ]; then
    runref 9_2_barrier_2d "$REF_STEPS_2D"; rc=$?
    lines=$(wc -l < "$T/run_9_2_barrier_2d/probability_density.csv" 2>/dev/null || echo 0)
    if [ "$rc" -eq 0 ] && [ "$lines" -gt 0 ]; then
        ok "9.2 ran ($REF_STEPS_2D steps), CSV has $lines rows"
    else bad "9.2 run/CSV (rc=$rc, rows=$lines)"; fi
fi
if [ -x "$REF/example_9_3_harmonic_tise" ]; then
    runref 9_3_harmonic_tise; rc=$?
    en=$(grep '^energy' "$T/ref_out.txt" | awk '{print $3}')
    if [ "$rc" -eq 0 ] && awk_ok "($en - 0.5) < 1e-3 && (0.5 - $en) < 1e-3"; then
        ok "9.3 ground-state energy = $en (expected 0.5)"
    else bad "9.3 energy = '$en', expected about 0.5"; fi
fi
if [ -x "$REF/example_9_4_condensate_gpe" ]; then
    runref 9_4_condensate_gpe; rc=$?
    p0=$(grep total_probability "$T/ref_out.txt" | sed -n 1p | awk '{print $3}')
    p1=$(grep total_probability "$T/ref_out.txt" | sed -n 2p | awk '{print $3}')
    if [ "$rc" -eq 0 ] && grep -q 'steps not converged = 0' "$T/ref_err.txt" \
       && awk_ok "$p1 <= $p0 * (1 + 1e-9)" && [ -s "$T/run_9_4_condensate_gpe/probability_density.csv" ]; then
        ok "9.4 Picard converged every step, probability $p0 -> $p1 (never grows)"
    else bad "9.4 Picard/probability ($p0 -> $p1)"; cat "$T/ref_err.txt" | sed 's/^/    /'; fi
fi
if [ -x "$REF/example_9_5_spinor_tdse" ]; then
    runref 9_5_spinor_tdse; rc=$?
    s0=$(grep '^spin_z' "$T/ref_out.txt" | sed -n 1p | awk '{print $3}')
    s1=$(grep '^spin_z' "$T/ref_out.txt" | sed -n 2p | awk '{print $3}')
    e0=$(grep '^energy' "$T/ref_out.txt" | sed -n 1p | awk '{print $3}')
    e1=$(grep '^energy' "$T/ref_out.txt" | sed -n 2p | awk '{print $3}')
    if [ "$rc" -eq 0 ] && awk_ok "($s1 - $s0) < 1e-6 * $s0 && ($s0 - $s1) < 1e-6 * $s0" \
       && awk_ok "(($e1 - $e0) / $e0) < 1e-6 && (($e0 - $e1) / $e0) < 1e-6"; then
        ok "9.5 spin_z conserved ($s0 -> $s1), energy conserved ($e0 -> $e1)"
    else bad "9.5 spin_z ($s0 -> $s1) / energy ($e0 -> $e1)"; fi
fi
fi

echo
if [ "$fail" -eq 0 ]; then echo "ALL PERSON 1 TESTS PASSED"; else echo "SOME PERSON 1 TESTS FAILED"; fi
exit $fail
