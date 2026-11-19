#!/bin/sh
# usage: BIN=./bessel sh tests/run_person2.sh   (BIN = your compiler binary)
BIN=${BIN:-./build/bessel}
fail=0
ok()  { echo "PASS $1"; }
bad() { echo "FAIL $1"; fail=1; }

out=$("$BIN" --no-program-checks tests/p2_natural_valid.bessel 2>&1); rc=$?
[ $rc -eq 0 ] && echo "$out" | grep -qF 'units: natural' && ok natural || bad natural

out=$("$BIN" --no-program-checks tests/p2_units_valid.bessel 2>&1); rc=$?
good=1
[ $rc -eq 0 ] || good=0
echo "$out" | grep -qF 'units: dimensioned (SI)' || good=0
for t in 'real [M^1 L^2 T^-1]' 'real [M^1]' 'real [M^1 L^2 T^-2]' 'real [L^-1]' \
         'real [L^2]' 'real [L^1 T^-2]' 'real [L^1 T^-1]' \
         'real [M^1 L^2 T^-2 Theta^-1]' 'real [T^1 I^1]' 'real [N^-1]' \
         'real [M^-1 L^-3 T^4 I^2]' 'real [M^1 L^1 T^-2 I^-2]'; do
  echo "$out" | grep -qF "$t" || { echo "  missing: $t"; good=0; }
done
[ $good -eq 1 ] && ok units_valid || bad units_valid

out=$("$BIN" --no-program-checks tests/p2_errors.bessel 2>&1); rc=$?
n=$(echo "$out" | grep -c 'error:')
u=$(echo "$out" | grep -c 'unknown unit')
o=$(echo "$out" | grep -c "can only be applied")
m=$(echo "$out" | grep -c 'does not match')
dm=$(echo "$out" | grep -c 'dimension mismatch in +')
[ $rc -eq 3 ] && [ "$n" -eq 8 ] && [ "$u" -eq 2 ] && [ "$o" -eq 3 ] && [ "$m" -eq 2 ] && [ "$dm" -eq 1 ]\
  && ok errors || { echo "  rc=$rc errors=$n unit=$u only=$o mismatch=$m"; bad errors; }
exit $fail