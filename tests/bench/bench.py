#!/usr/bin/env python3
"""Chapter 8 benchmark: BESSEL-generated code against the hand-written C references.

Every build is first checked against its baseline and physical invariants;
only correct runs are timed. Results go to build/bench/results.csv and report.md.
"""

import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "p5"))
import compare  # noqa: E402  (Person 5's checker: scalars(), values(), rel())

EX = os.path.join(ROOT, "examples")
RT = os.path.join(ROOT, "runtime")
TOL = 1e-9

# ---------------------------------------------------------------------------
# Optimization configurations for the driver
# ---------------------------------------------------------------------------
PASSES = ["temporal-blocking", "fusion", "vectorize", "tile", "parallelize"]


def only(*on):
    """driver flags that switch off every pass not listed in `on`"""
    return ["--no-" + p for p in PASSES if p not in on]


ALL = []
O0 = ["-O0"]
ABLATION = [
    ("O0 (no affine opts)", O0),
    ("fusion only", only("fusion")),
    ("vectorize only", only("vectorize")),
    ("tile only", only("tile")),
    ("parallelize only", only("parallelize")),
    ("fusion + vectorize", only("fusion", "vectorize")),
    ("fusion + vectorize + tile", only("fusion", "vectorize", "tile")),
    ("all (default)", ALL),
    ("all, strict complex", ["--strict-complex"]),
]
SCALING = [("O0", O0), ("all", ALL)]


# ---------------------------------------------------------------------------
# Test cases. Each variant edits the .bessel source and the baseline C source
# with plain text replacements, so the two always describe the same problem.
# ---------------------------------------------------------------------------
def sub(text, old, new):
    if old not in text:
        raise RuntimeError(f"benchmark edit failed: {old!r} not found")
    return text.replace(old, new)


def read(path):
    with open(path) as f:
        return f.read()


class Variant:
    def __init__(self, case, label, bessel, ref_c, ref_args, checks, ref_cflags=()):
        self.case, self.label = case, label
        self.bessel, self.ref_c, self.ref_args = bessel, ref_c, list(ref_args)
        self.checks = checks          # extra physics checks: list of callables(stdout_path)
        self.ref_cflags = list(ref_cflags)


def conserved(name, tol):
    def chk(stdout):
        s = compare.scalars(stdout).get(name, [])
        if len(s) < 2:
            return f"{name} printed {len(s)} time(s)"
        r = compare.rel(s[-1], s[0], abs(s[0]))
        return None if r <= tol else f"{name} changed by {r:.2e} (limit {tol:g})"
    return chk


def tise_exact(h):
    want = 0.5 - h * h / 32.0  # lowest discrete level of the harmonic oscillator

    def chk(stdout):
        e = compare.scalars(stdout).get("energy", [None])[-1]
        if e is None:
            return "no energy printed"
        return None if abs(e - want) < 1e-5 else f"energy {e} not close to {want}"
    return chk


def case_tdse1d(sizes, steps_list, default_k, default_steps):
    b0, c0 = read(f"{EX}/example_9_1_free_particle.bessel"), read(f"{EX}/example_9_1_free_particle.c")
    out = []
    for k, steps in [(k, default_steps) for k in sizes] + [(default_k, s) for s in steps_list]:
        b = sub(b0, "domain x = [0, 100] step 0.1;", f"domain x = [0, {100 * k}] step 0.1;")
        b = sub(b, "to 50.0;", f"to {steps * 0.01:.10g};")
        c = sub(c0, "long N = 1000;", f"long N = {1000 * k};")
        out.append(Variant("tdse1d", f"N={1000 * k} steps={steps}", b, c, [str(steps)],
                           [conserved("total_probability", 1e-10)]))
    return out


def case_gpe1d(sizes, steps_list, default_k, default_steps):
    b0, c0 = read(f"{EX}/example_9_4_condensate_gpe.bessel"), read(f"{EX}/example_9_4_condensate_gpe.c")
    out = []
    for k, steps in [(k, default_steps) for k in sizes] + [(default_k, s) for s in steps_list]:
        b = sub(b0, "domain x = [-50, 50] step 0.1;", f"domain x = [{-50 * k}, {50 * k}] step 0.1;")
        b = sub(b, "to 40.0;", f"to {steps * 0.005:.10g};")
        c = sub(c0, "#define N      1001", f"#define N      {1000 * k + 1}")
        c = sub(c, "#define XMIN   (-50.0)", f"#define XMIN   ({-50.0 * k})")
        c = sub(c, "#define TTO    40.0", f"#define TTO    {steps * 0.005:.10g}")
        out.append(Variant("gpe1d", f"N={1000 * k + 1} steps={steps}", b, c, [], []))
    return out


def case_adi2d(steps_list):
    b0, c0 = read(f"{EX}/example_9_2_barrier_2d.bessel"), read(f"{EX}/example_9_2_barrier_2d.c")
    out = []
    for steps in steps_list:
        b = sub(b0, "to 20.0;", f"to {steps * 0.01:.10g};")
        out.append(Variant("adi2d", f"N=1000x1000 steps={steps}", b, c0, [str(steps)], []))
    return out


def case_spinor(steps_list):
    b0, c0 = read(f"{EX}/example_9_5_spinor_tdse.bessel"), read(f"{EX}/example_9_5_spinor_tdse.c")
    out = []
    for steps in steps_list:
        b = sub(b0, "to   1e-12 @ (s);", f"to   {steps * 1e-16:.10g} @ (s);")
        c = sub(c0, "#define TTO   1e-12", f"#define TTO   {steps * 1e-16:.10g}")
        out.append(Variant("spinor", f"N=1000 steps={steps}", b, c, [],
                           [conserved("spin_z", 1e-10)]))
    return out


def case_tise(hs):
    b0 = read(f"{EX}/example_9_3_harmonic_tise.bessel")
    c0 = read(os.path.join(ROOT, "tests", "bench", "tise_baseline.c"))
    out = []
    for h in hs:
        b = sub(b0, "domain x = [-10, 10] step 0.05;", f"domain x = [-10, 10] step {h};")
        n = int(round(20 / h)) + 1
        out.append(Variant("tise", f"N={n} (h={h})", b, c0, [str(h)], [tise_exact(h)],
                           ref_cflags=[os.path.join(RT, "bessel_eigs.c"), "-larpack",
                                       "-llapack", "-lblas", "-lgfortran"]))
    return out


# ---------------------------------------------------------------------------
# Building, running, checking
# ---------------------------------------------------------------------------
def sh(cmd, cwd=None, timeout=3600):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def timed_run(exe, args, cwd, repeat, timeout):
    """runs exe `repeat` times in cwd, returns (ok, median seconds, message)"""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        with open(os.path.join(cwd, "stdout.txt"), "w") as out:
            r = subprocess.run([exe] + args, cwd=cwd, stdout=out, stderr=subprocess.PIPE,
                               text=True, timeout=timeout)
        times.append(time.perf_counter() - t0)
        if r.returncode != 0:
            return False, 0.0, f"exit {r.returncode}: {r.stderr.strip()[:200]}"
    return True, statistics.median(times), ""


def same_results(dir_a, dir_b):
    """every common scalar and every baseline CSV must agree (rel tol TOL)"""
    sa = compare.scalars(os.path.join(dir_a, "stdout.txt"))
    sb = compare.scalars(os.path.join(dir_b, "stdout.txt"))
    common = sorted(set(sa) & set(sb))
    if not common and not any(f.endswith(".csv") for f in os.listdir(dir_b)):
        return "nothing to compare"
    for name in common:
        if len(sa[name]) != len(sb[name]):
            return f"{name} printed {len(sa[name])} vs {len(sb[name])} times"
        for x, y in zip(sa[name], sb[name]):
            if compare.rel(x, y, max(abs(y), 1e-300)) > TOL:
                return f"{name}: {x!r} vs baseline {y!r}"
    for f in os.listdir(dir_b):
        if not f.endswith(".csv"):
            continue
        pa = os.path.join(dir_a, f)
        if not os.path.exists(pa):
            return f"missing {f}"
        va, vb = compare.values(pa), compare.values(os.path.join(dir_b, f))
        if len(va) != len(vb):
            return f"{f}: {len(va)} vs {len(vb)} values"
        scale = max(abs(y) for y in vb) or 1.0
        err = max(abs(x - y) for x, y in zip(va, vb))
        if err > TOL * scale:
            return f"{f}: max rel diff {err / scale:.2e}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small sizes, 1 repetition")
    ap.add_argument("--repeat", type=int, default=3, help="runs per timing (median)")
    ap.add_argument("--cases", default="tdse1d,gpe1d,adi2d,spinor,tise")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--bessel", default=os.environ.get("BESSEL", os.path.join(ROOT, "mlir", "build", "bin", "bessel")))
    ap.add_argument("--cc", default=os.environ.get("CC_REF", "cc"), help="compiler for the baselines")
    ap.add_argument("--work", default=os.path.join(ROOT, "build", "bench"))
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    if a.quick:
        a.repeat = 1
    if not os.access(a.bessel, os.X_OK):
        print(f"driver not found at {a.bessel} (build mlir/ first)")
        return 2

    # sizes: (grid multipliers, step counts, default multiplier, default steps)
    if a.quick:
        variants = {
            "tdse1d": case_tdse1d([1, 4], [500], 1, 2000),
            "gpe1d": case_gpe1d([1, 2], [200], 1, 800),
            "adi2d": case_adi2d([5]),
            "spinor": case_spinor([1000]),
            "tise": case_tise([0.05, 0.02]),
        }
    else:
        variants = {
            "tdse1d": case_tdse1d([1, 4, 16], [1000, 20000], 1, 5000),
            "gpe1d": case_gpe1d([1, 4, 16], [2000, 16000], 1, 8000),
            "adi2d": case_adi2d([51, 11]),
            "spinor": case_spinor([10000]),
            "tise": case_tise([0.05, 0.02, 0.01, 0.005]),
        }
    cases = [c for c in a.cases.split(",") if c]
    for c in cases:
        if c not in variants:
            print(f"unknown case {c}; known: {', '.join(variants)}")
            return 2

    shutil.rmtree(a.work, ignore_errors=True)
    os.makedirs(a.work)
    rows, failures = [], []

    def run_variant(v, configs, kind):
        d = os.path.join(a.work, v.case, re.sub(r"[^A-Za-z0-9.=]+", "_", v.label))
        os.makedirs(os.path.join(d, "baseline"), exist_ok=True)
        with open(os.path.join(d, "prog.bessel"), "w") as f:
            f.write(v.bessel)
        with open(os.path.join(d, "baseline", "ref.c"), "w") as f:
            # the references include "../runtime/bessel_runtime.h"; the copy
            # lives elsewhere, so use -I runtime instead
            f.write(v.ref_c.replace('"../runtime/bessel_runtime.h"', '"bessel_runtime.h"'))
        rc, _, err = sh([a.cc, "-O2", "-I", RT, os.path.join(d, "baseline", "ref.c"),
                         os.path.join(RT, "bessel_runtime.c"), "-o",
                         os.path.join(d, "baseline", "ref")] + v.ref_cflags + ["-lm"])
        if rc != 0:
            failures.append(f"{v.case} {v.label}: baseline does not compile: {err[:300]}")
            return
        ok, tb, msg = timed_run(os.path.join(d, "baseline", "ref"), v.ref_args,
                                os.path.join(d, "baseline"), a.repeat, a.timeout)
        if not ok:
            failures.append(f"{v.case} {v.label}: baseline failed: {msg}")
            return
        for name, flags in configs:
            cdir = os.path.join(d, re.sub(r"[^A-Za-z0-9]+", "_", name))
            os.makedirs(cdir, exist_ok=True)
            rc, _, err = sh([a.bessel] + flags + [os.path.join(d, "prog.bessel"), "-o",
                                                  os.path.join(cdir, "prog")])
            if rc != 0:
                failures.append(f"{v.case} {v.label} [{name}]: bessel exit {rc}: {err[:300]}")
                continue
            # correctness first (one run), then timing
            ok, _, msg = timed_run(os.path.join(cdir, "prog"), [], cdir, 1, a.timeout)
            problem = msg if not ok else same_results(cdir, os.path.join(d, "baseline"))
            if not problem:
                for chk in v.checks:
                    problem = chk(os.path.join(cdir, "stdout.txt"))
                    if problem:
                        break
            if problem:
                failures.append(f"{v.case} {v.label} [{name}]: {problem}")
                rows.append((kind, v.case, v.label, name, None, tb, None, "FAIL"))
                print(f"  FAIL {v.case:7s} {v.label:24s} {name:26s} {problem}")
                continue
            ok, t, msg = timed_run(os.path.join(cdir, "prog"), [], cdir, a.repeat, a.timeout)
            if not ok:
                failures.append(f"{v.case} {v.label} [{name}]: {msg}")
                continue
            rows.append((kind, v.case, v.label, name, t, tb, tb / t, "ok"))
            print(f"  ok   {v.case:7s} {v.label:24s} {name:26s} bessel {t:8.3f} s   "
                  f"baseline {tb:8.3f} s   speedup {tb / t:5.2f}x", flush=True)

    print(f"BESSEL Chapter 8 benchmark (repeat={a.repeat}, work dir {a.work})")
    print("scaling:")
    for c in cases:
        for v in variants[c]:
            run_variant(v, SCALING, "scaling")
    if not a.no_ablation:
        print("ablation (default size):")
        for c in cases:
            run_variant(variants[c][0], ABLATION, "ablation")  # first variant = default size

    # ---- write results ----
    with open(os.path.join(a.work, "results.csv"), "w") as f:
        f.write("kind,case,size,config,bessel_s,baseline_s,speedup,status\n")
        for r in rows:
            f.write(",".join("" if x is None else (f"{x:.6f}" if isinstance(x, float) else str(x))
                             for x in r) + "\n")
    with open(os.path.join(a.work, "report.md"), "w") as f:
        f.write(f"# BESSEL benchmark results\n\nMedian of {a.repeat} run(s), whole-program wall "
                f"time. Baseline: hand-written C (cc -O2). Speedup = baseline / BESSEL.\n")
        for kind, title in (("scaling", "Scaling"), ("ablation", "Optimizations one at a time")):
            f.write(f"\n## {title}\n\n| case | size | config | BESSEL (s) | baseline (s) | speedup |\n"
                    "|---|---|---|---|---|---|\n")
            for r in rows:
                if r[0] == kind and r[7] == "ok":
                    f.write(f"| {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.2f}x |\n")
        if failures:
            f.write("\n## Correctness failures (not timed)\n\n")
            for x in failures:
                f.write(f"- {x}\n")
    print(f"\nwrote {os.path.join(a.work, 'results.csv')} and {os.path.join(a.work, 'report.md')}")
    if failures:
        print(f"{len(failures)} correctness problem(s):")
        for x in failures:
            print("  " + x)
        return 1
    print("all runs passed the correctness checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())