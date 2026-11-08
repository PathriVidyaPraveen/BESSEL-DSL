#!/usr/bin/env python3
"""Compare a compiled BESSEL run with a reference run (Person 5 checks).

  compare.py scalars <compiled_stdout> <reference_stdout> <rel_tol>
      Every observable printed by both runs ("name = value" lines, complex
      values "a + bi" are compared by their real part) must agree, in order.
  compare.py csv <compiled.csv> <reference.csv> <rel_tol>
      Same number of values; max |a - b| <= rel_tol * max |b|.
  compare.py conserved <stdout> <name> <rel_tol>
      The first and last value printed for <name> agree (e.g. the total
      probability at `from` and at `to`).
"""
import csv
import re
import sys

LINE = re.compile(r"^\s*(\w+)\s*=\s*(\S+)(?:\s*([+-])\s*(\S+)i)?\s*$")


def scalars(path):
    out = {}
    for line in open(path):
        m = LINE.match(line)
        if m:
            try:
                out.setdefault(m.group(1), []).append(float(m.group(2)))
            except ValueError:
                pass
    return out


def values(path):
    v = []
    for row in csv.reader(open(path)):
        for x in row:
            x = x.strip()
            if x:
                try:
                    v.append(float(x))
                except ValueError:
                    pass  # header text
    return v


def rel(a, b, scale):
    return abs(a - b) / scale if scale > 0 else abs(a - b)


def main():
    mode, a, b, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    if mode == "scalars":
        sa, sb = scalars(a), scalars(b)
        common = sorted(set(sa) & set(sb))
        if not common:
            print("  no common scalar observables")
            return 0
        worst = 0.0
        for name in common:
            if len(sa[name]) != len(sb[name]):
                print(f"  FAIL {name}: printed {len(sa[name])} vs {len(sb[name])} times")
                return 1
            for x, y in zip(sa[name], sb[name]):
                worst = max(worst, rel(x, y, max(abs(y), 1e-300)))
        print(f"  scalars {', '.join(common)}: max rel diff {worst:.2e}")
        return 0 if worst <= tol else 1
    if mode == "csv":
        va, vb = values(a), values(b)
        if len(va) != len(vb):
            print(f"  FAIL csv length {len(va)} vs {len(vb)}")
            return 1
        scale = max(abs(y) for y in vb)
        err = max(abs(x - y) for x, y in zip(va, vb))
        print(f"  field ({len(va)} points): max rel diff {err / scale:.2e}")
        return 0 if err <= tol * scale else 1
    if mode == "conserved":
        s = scalars(a).get(b, [])
        if len(s) < 2:
            print(f"  FAIL {b} printed {len(s)} time(s)")
            return 1
        r = rel(s[-1], s[0], abs(s[0]))
        print(f"  {b}: from {s[0]!r} to {s[-1]!r}, rel change {r:.2e}")
        return 0 if r <= tol else 1
    print("unknown mode", mode)
    return 2


if __name__ == "__main__":
    sys.exit(main())