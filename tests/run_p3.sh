#!/bin/sh
# usage: BIN=./bessel sh tests/run_p3.sh
BIN=${BIN:-./build/bessel}
fail=0
ok()  { echo "PASS $1"; }
bad() { echo "FAIL $1"; fail=1; }

# Natural-unit program: no errors, natural mode, expression types on nodes
out=$("$BIN" --no-program-checks tests/p3_valid.bessel 2>&1); rc=$?
good=1
[ $rc -eq 0 ] || good=0
echo "$out" | grep -qF 'units: natural' || good=0

for t in 'Call abs .*  : real' 'Call conj .*  : complex' 'Call pow .*  : complex' \
         'Call sqrt .*  : complex' 'Call exp .*  : complex' 'Call atan2 .*  : real' \
         'BinOp / .*  : int' 'BinOp % .*  : int' 'BinOp \^ .*  : real' \
         ': int\[2\]\[2\]' 'Index .*  : complex' \
         'Call ddt .*  : field complex' 'Call laplacian .*  : field complex' \
         'Call abs .*  : field real' 'Call integrate .*  : real'; do
  echo "$out" | grep -qE "$t" || { echo "  missing: $t"; good=0; }
done

[ $good -eq 1 ] && ok valid || bad valid

# Natural errors: 16 errors, one per bad line
out=$("$BIN" --no-program-checks tests/p3_errors.bessel 2>&1); rc=$?
n=$(echo "$out" | grep -c 'error:')
d=$(echo "$out" | grep -c 'division by zero')
m=$(echo "$out" | grep -c 'only defined for int')
c=$(echo "$out" | grep -c 'not defined for complex')
u=$(echo "$out" | grep -c 'undeclared name')
x=$(echo "$out" | grep -c 'cannot index')
b=$(echo "$out" | grep -c 'out of bounds')
a=$(echo "$out" | grep -c 'argument')

[ $rc -eq 3 ] && [ "$n" -eq 16 ] && [ "$d" -eq 1 ] && [ "$m" -eq 1 ] && [ "$c" -eq 2 ] \
  && [ "$u" -eq 1 ] && [ "$x" -eq 1 ] && [ "$b" -eq 1 ] && [ "$a" -ge 3 ] \
  && ok errors || { echo "  rc=$rc errors=$n div=$d mod=$m complex=$c undecl=$u index=$x bounds=$b arg=$a"; bad errors; }

exit $fail