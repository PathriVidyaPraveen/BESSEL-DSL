#!/bin/sh
# Regression tests for spec conformance fixes (tests/spec/*.bessel).
#   make test-spec                      front end only (build/bessel)
#   DRIVER=mlir/build/bin/bessel make test-spec    also compile and run
# Run from the repository root.
BIN=${BIN:-./build/bessel}
DRIVER=${DRIVER:-mlir/build/bin/bessel}
D=tests/spec
fails=0
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

pass() { echo "PASS: $1"; }
fail() { echo "FAIL: $1"; fails=$((fails + 1)); }

# expect_front <file> <exit code> <number of errors> [message ...]
expect_front() {
    f=$1; want=$2; nerr=$3; shift 3
    "$BIN" "$D/$f" > "$TMP/out" 2> "$TMP/err"; rc=$?
    if [ "$rc" != "$want" ]; then
        fail "$f: exit $rc, expected $want"; cat "$TMP/err"; return
    fi
    n=$(grep -c 'error:' "$TMP/err")
    if [ "$n" != "$nerr" ]; then
        fail "$f: $n error(s), expected $nerr"; cat "$TMP/err"; return
    fi
    for m in "$@"; do
        if ! grep -qF -- "$m" "$TMP/err" "$TMP/out"; then
            fail "$f: missing \"$m\""; cat "$TMP/err"; return
        fi
    done
    pass "$f (exit $want, $nerr error(s))"
}

echo "== front end ($BIN)"
expect_front spec_6_5_rejection.bessel 3 2 \
    "dimensional mismatch in equation body -- the coefficient \`5' of psi is dimensionless, expected [J]" \
    "expectation() arity mismatch -- operator Sz expects arity 2, field psi has arity 1"
expect_front lhs_constant_hbar.bessel 0 0 "governs psi, hbar = 2"
expect_front lhs_negative_hbar.bessel 3 1 "hbar on the left-hand side must be a positive constant"
expect_front lhs_nonconstant_hbar.bessel 3 1 "a positive real constant hbar"
expect_front function_code_after_return.bessel 3 1 "does not return a value on every path"
expect_front potential_of_function.bessel 0 0
expect_front spinor_density.bessel 0 0

if [ ! -x "$DRIVER" ]; then
    echo "(driver $DRIVER not built: back-end checks skipped)"
else
    echo "== back end ($DRIVER)"
    # run <file> <name>: compile and run in $TMP/<name>
    run() {
        mkdir -p "$TMP/$2"
        if ! "$DRIVER" "$1" -o "$TMP/$2/prog" 2> "$TMP/$2/cerr"; then
            fail "$2: compile failed"; cat "$TMP/$2/cerr"; return 1
        fi
        (cd "$TMP/$2" && ./prog > stdout 2> stderr) || { fail "$2: run failed"; cat "$TMP/$2/stderr"; return 1; }
        return 0
    }
    if run "$D/potential_of_function.bessel" pot; then
        n=$(grep -c '^energy = ' "$TMP/pot/stdout"); s=$(grep -c '^shifted = ' "$TMP/pot/stdout")
        if [ "$n" = 2 ] && [ "$s" = 2 ]; then pass "potential(f(x)) compiles; scalar observables at from and to"
        else fail "potential_of_function: energy printed $n, shifted $s time(s)"; cat "$TMP/pot/stdout"; fi
        if grep -q '^energy = .*i$' "$TMP/pot/stdout"; then
            fail "energy of a Hermitian H printed with an imaginary rounding tail"; cat "$TMP/pot/stdout"
        else pass "energy printed as a real number"; fi
    fi
    if run "$D/spinor_density.bessel" spin; then
        r=$(wc -l < "$TMP/spin/density.csv"); c=$(head -1 "$TMP/spin/state.csv" | tr -cd ';' | wc -c)
        t=$(grep -c '^total_probability = ' "$TMP/spin/stdout")
        if [ "$r" = 100 ] && [ "$c" = 1 ] && [ "$t" = 2 ]; then pass "spinor field arithmetic, integrate and complex CSV"
        else fail "spinor_density: density rows $r, state separators $c, total printed $t"; fi
        python3 tests/p5/compare.py conserved "$TMP/spin/stdout" total_probability 1e-10 \
            && pass "spinor total probability conserved" || fail "spinor total probability not conserved"
    fi
    # `@` on a built-in constant asserts the dimension only (spec 2.1.5):
    # ELECTRON_MASS @ (g) and ELECTRON_MASS @ (kg) are the same value.
    sed 's/to 1e-12 @ (s)/to 1e-14 @ (s)/' examples/example_9_5_spinor_tdse.bessel > "$TMP/kg.bessel"
    sed 's/ELECTRON_MASS @ (kg)/ELECTRON_MASS @ (g)/' "$TMP/kg.bessel" > "$TMP/g.bessel"
    if run "$TMP/kg.bessel" kg && run "$TMP/g.bessel" g; then
        if cmp -s "$TMP/kg/stdout" "$TMP/g/stdout"; then pass "unit on a built-in constant is not rescaled"
        else fail "ELECTRON_MASS @ (g) changed the result"; diff "$TMP/kg/stdout" "$TMP/g/stdout"; fi
    fi
fi

if [ "$fails" -ne 0 ]; then
    echo "$fails spec test(s) FAILED"
    exit 1
fi
echo "ALL SPEC TESTS PASSED"
