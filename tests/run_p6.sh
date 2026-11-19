#!/bin/sh
# usage: BIN=./build/bessel sh tests/run_p6.sh
BIN=${BIN:-./build/bessel}
fail=0
ok()  { echo "PASS $1"; }
bad() { echo "FAIL $1"; fail=1; }

# valid program: exit 0, record shows the classified TISE
out=$("$BIN" tests/p6_valid.bessel 2>&1); rc=$?
good=1
[ "$rc" -eq 0 ] || good=0
echo "$out" | grep -q 'error:' && good=0
echo "$out" | grep -qF 'governs psi' || good=0
echo "$out" | grep -qF 'kinetic' || good=0
echo "$out" | grep -qF 'density(field)' || good=0
if [ "$good" -eq 1 ]; then
  ok valid
else
  echo "$out"
  bad valid
fi

# error program: exit 3, five errors
out=$("$BIN" tests/p6_errors.bessel 2>&1); rc=$?
n=$(echo "$out" | grep -c 'error:')
nl=$(echo "$out" | grep -c 'nonlinear')
op=$(echo "$out" | grep -c 'not an operator')
ar=$(echo "$out" | grep -c 'arity')
ap=$(echo "$out" | grep -c 'not operator application')
if [ "$rc" -eq 3 ] && [ "$n" -eq 5 ] && [ "$nl" -ge 1 ] && [ "$op" -ge 1 ] && [ "$ar" -ge 1 ] && [ "$ap" -ge 1 ]; then
  ok errors
else
  echo "  rc=$rc errors=$n nl=$nl op=$op ar=$ar ap=$ap"
  echo "$out"
  bad errors
fi

exit $fail