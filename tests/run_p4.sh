BIN=${BIN:-./build/bessel}
P4_TMP=$(mktemp -d)
trap 'rm -rf "$P4_TMP"' EXIT
VALID=tests/p4_valid.bessel
INVALID=tests/p4_errors.bessel
fail=0

ok() {
    echo "PASS: $1"
}

bad() {
    echo "FAIL: $1"
    fail=1
}

check_ast() {
    pattern=$1
    description=$2
    if grep -Eq "$pattern" "$P4_TMP"/p4_valid.out; then
        ok "AST: $description"
    else
        bad "AST: $description"
    fi
}

check_diag() {
    message=$1
    expected=$2
    description=$3

    count=$(grep -F -c "$message" "$P4_TMP"/p4_errors.out || true)

    if [ "$count" -eq "$expected" ]; then
        ok "diagnostic ($count): $description"
    else
        bad "diagnostic ($description): expected $expected, got $count"
    fi
}

"$BIN" --no-program-checks "$VALID" > "$P4_TMP"/p4_valid.out 2>&1
rc=$?

if [ "$rc" -eq 0 ]; then
    ok "valid program accepted"
else
    bad "valid program should exit 0, got $rc"
    cat "$P4_TMP"/p4_valid.out
fi

if grep -q 'error:' "$P4_TMP"/p4_valid.out; then
    bad "valid program produced error diagnostics"
    grep 'error:' "$P4_TMP"/p4_valid.out
else
    ok "valid program has no error diagnostics"
fi

check_ast 'VarDecl global_count .*: int$' \
    "integer declaration"
check_ast 'VarDecl global_value .*: real$' \
    "real declaration"
check_ast 'VarDecl global_flag .*: bool$' \
    "boolean declaration"
check_ast 'FuncDef add_values .*function\(2 params\) -> real' \
    "function parameters and real return type"
check_ast 'FuncDef choose_value .*function\(3 params\) -> int' \
    "function parameters and integer return type"

check_ast 'VarDecl values .*: real\[3\]$' \
    "array declaration and dimension"
check_ast 'InitList .*: real\[3\]$' \
    "array initializer type and dimension"
check_ast 'Index .*: real$' \
    "array indexing result type"

check_ast 'BinOp \+ .*: real$' \
    "arithmetic expression type"
check_ast 'BinOp < .*: bool$' \
    "comparison expression type"
check_ast 'Assign = .*: real$' \
    "simple assignment"
check_ast 'Assign \+= .*: real$' \
    "addition assignment"
check_ast 'Assign -= .*: real$' \
    "subtraction assignment"
check_ast 'Assign \*= .*: real$' \
    "multiplication assignment"
check_ast 'Assign /= .*: real$' \
    "division assignment"

check_ast 'If ' "if statement"
check_ast 'For ' "for loop"
check_ast 'While ' "while loop"
check_ast 'DoWhile ' "do-while loop"
check_ast 'Call add_values .*: real' \
    "function call result type"
check_ast 'Call choose_value .*: int' \
    "integer-returning function call"
check_ast 'units: natural' \
    "program metadata"


"$BIN" --no-program-checks "$INVALID" > "$P4_TMP"/p4_errors.out 2>&1
rc=$?

if [ "$rc" -eq 3 ]; then
    ok "invalid program rejected with semantic exit code 3"
else
    bad "invalid program should exit 3, got $rc"
    cat "$P4_TMP"/p4_errors.out
fi

errors=$(grep -c 'error:' "$P4_TMP"/p4_errors.out || true)

if [ "$errors" -eq 14 ]; then
    ok "invalid program reports exactly 14 errors"
else
    bad "expected 14 errors, got $errors"
    grep 'error:' "$P4_TMP"/p4_errors.out
fi

check_diag "cannot initialize int variable 'bad_scalar' with a value of type bool" \
    1 "incompatible scalar initializer"

check_diag "array size must be an integer literal" \
    1 "invalid array size"

check_diag "initializer for 'bad_array' does not match its declared shape" \
    1 "array initializer shape mismatch"

check_diag "return type mismatch: function 'bad_return_type'" \
    1 "incompatible return type"

check_diag "'return;' is not allowed" \
    1 "missing return value"

check_diag "function 'missing_branch_return' does not return a value on every path" \
    1 "missing return on a control-flow path"

check_diag "the if condition must be bool, got int" \
    1 "invalid if condition"

check_diag "the while condition must be bool, got int" \
    1 "invalid while condition"

check_diag "cannot assign to global variable 'counter': functions must be pure" \
    2 "global writes forbidden in functions"

check_diag "function 'needs_real' expects 1 argument, got 2" \
    1 "incorrect function argument count"

check_diag "print is not allowed: functions must be pure" \
    1 "print forbidden by purity rules"

check_diag "a call cannot be used as a statement" \
    1 "standalone function call forbidden"

check_diag "array parameter 'values' is read-only" \
    1 "writing to an array parameter"

if [ "$fail" -eq 0 ]; then
    echo
    echo "All Person 4 runner checks passed."
else
    echo
    echo "Person 4 runner checks FAILED."
fi

exit "$fail"
