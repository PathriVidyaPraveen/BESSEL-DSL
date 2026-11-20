# BESSEL-DSL

**BESSEL** (Bose-Einstein-Schrodinger Simulation and Execution Language) is a domain-specific language for quantum physics and condensed matter physics, named in honor of Friedrich Wilhelm Bessel. This repository contains the language design and its compiler, built as the course project for **CS3423 Compilers-II**.

A BESSEL program states a quantum simulation by its physics: domains, fields, one governing equation (TDSE, TISE or GPE), boundary conditions and observables. The compiler checks it, discretizes the equation into a finite-difference stencil, generates the solver (Crank-Nicolson with Thomas / ADI line solves, Picard iteration for the GPE, a Lanczos eigensolver for the TISE), optimizes the loops in MLIR's affine dialect and produces a native executable through LLVM.

The full language is described in the [Language Specification](docs/BESSEL_Language_Specification.pdf).

## Contents

- [Project Status](#project-status)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Quick Start](#quick-start)
- [Writing a BESSEL Program](#writing-a-bessel-program)
- [Compiling and Running Programs](#compiling-and-running-programs)
- [Optimizations](#optimizations)
- [The Front End on Its Own](#the-front-end-on-its-own)
- [Testing](#testing)
- [Benchmark](#benchmark)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Project Status

| Phase | Status |
|---|---|
| Lexical analysis (Flex) | Done |
| Syntax analysis + AST construction (Bison) | Done |
| Semantic analysis | Done |
| Intermediate representation (Stencil IR, `bessel` MLIR dialect) | Done |
| Optimizations | Done |
| Code generation | Done |

## Repository Structure

```
BESSEL-DSL/
├── Makefile          Builds the front end; test and build shortcuts
├── docs/             Language specification
├── src/              Front end: lexer, parser, AST, semantic analysis, Stencil IR
├── mlir/             Back end
│   ├── include/      `bessel` dialect definition (BesselOps.td) and pass headers
│   ├── lib/Bessel/   Dialect, equation-class code generation, lowering to affine, optimizations
│   ├── frontend/     C API over the front end and MLIRGen (AST -> bessel dialect)
│   ├── tools/        `bessel` (compiler driver) and `bessel-opt` (MLIR optimizer tool)
│   └── test/         Dialect, lowering and optimization tests (run by ctest)
├── runtime/          Support library linked into every compiled program (output, eigensolver)
├── examples/         The worked examples of spec chapter 9 and their hand-written C references
├── tests/            Test programs, test scripts and the benchmark
└── build/            Front-end build output (created by make)
```

## Requirements

| Tool | Needed for |
|---|---|
| `gcc` (C11), `make`, `flex`, `bison` (3.x) | the front end |
| LLVM/MLIR **17.0.6** with its `clang`, `mlir-opt`, `mlir-translate`; `cmake` (3.20 or later) | the compiler driver and back end |
| ARPACK, LAPACK, BLAS and `gfortran` | only TISE programs (eigensolver) |
| `python3` (standard library only) | test and benchmark scripts |

The project is built and tested on Linux. On Windows, use **WSL** (Ubuntu) and run every command below inside it; the repository can stay on the Windows drive (`/mnt/c/...`), although building on the Linux file system is faster.

## Setup

### 1. System packages (Ubuntu / Debian / WSL)

```bash
sudo apt update
sudo apt install build-essential flex bison cmake ninja-build python3 git
sudo apt install libarpack2-dev liblapack-dev libblas-dev gfortran
```

### 2. LLVM/MLIR 17.0.6

The back end needs an LLVM 17.0.6 installation that includes MLIR (its CMake files are in `<LLVM_ROOT>/lib/cmake/mlir`) and `clang`. The usual distribution packages of LLVM do not include MLIR, so build it once from source (about 1 to 2 hours, 20 to 30 GB of disk while building):

```bash
git clone --depth 1 --branch llvmorg-17.0.6 https://github.com/llvm/llvm-project.git ~/llvm-project
cmake -S ~/llvm-project/llvm -B ~/llvm-project/build -G Ninja \
    -DLLVM_ENABLE_PROJECTS="mlir;clang" -DLLVM_TARGETS_TO_BUILD=host \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DCMAKE_INSTALL_PREFIX=$HOME/llvm-17
cmake --build ~/llvm-project/build --target install
```

If your machine runs out of memory while linking, add `-DLLVM_PARALLEL_LINK_JOBS=1` to the first `cmake` command.

From now on, `LLVM_ROOT` is the installation directory:

```bash
export LLVM_ROOT=$HOME/llvm-17
```

Check it: `$LLVM_ROOT/bin/clang --version` prints `clang version 17.0.6`, and `$LLVM_ROOT/lib/cmake/mlir/MLIRConfig.cmake` exists.

### 3. Build BESSEL

From the repository root:

```bash
make                              # front end -> build/bessel
make mlir LLVM_ROOT=$LLVM_ROOT    # back end  -> mlir/build/bin/bessel, bessel-opt, libbessel_rt.a
```

`make mlir` runs these two steps, which you can also run yourself (for example to put the build directory elsewhere or use more parallel jobs):

```bash
CC="$LLVM_ROOT/bin/clang" CXX="$LLVM_ROOT/bin/clang++" cmake -S mlir -B mlir/build \
    -DMLIR_DIR="$LLVM_ROOT/lib/cmake/mlir" -DLLVM_DIR="$LLVM_ROOT/lib/cmake/llvm" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build mlir/build -j$(nproc)
```

The build produces:

| File | What it is |
|---|---|
| `build/bessel` | front end only (parse, check, print AST / Stencil IR) |
| `mlir/build/bin/bessel` | **the compiler**: `.bessel` source to native executable |
| `mlir/build/bin/bessel-opt` | MLIR tool with the BESSEL dialect and passes registered |
| `mlir/build/lib/libbessel_rt.a` | runtime library, linked automatically by the compiler |

Optionally put the compiler on your `PATH` so it can be called as `bessel`:

```bash
export PATH=$PWD/mlir/build/bin:$PATH
```

To remove the front-end build, run `make clean`; to remove the back-end build, delete `mlir/build`.

## Quick Start

```bash
export PATH=$PWD/mlir/build/bin:$PATH
mkdir -p ~/bessel-demo && cp examples/example_9_1_free_particle.bessel ~/bessel-demo/ && cd ~/bessel-demo
bessel example_9_1_free_particle.bessel -o free_particle
./free_particle
```

Output:

```
total_probability = 8.86226925452759
total_probability = 8.8622692545377
```

The total probability at the start and at the end of the evolution agree (Crank-Nicolson conserves it), and the final probability density is written to `probability_density.csv`.

## Writing a BESSEL Program

A program is a list of declarations; there is no `main`. This is worked example 9.1 (a free Gaussian wave packet):

```
domain x = [0, 100] step 0.1;          // spatial grid

real hbar = 1.0;
real mass = 1.0;
real dt   = 0.01;

field psi : complex;                   // the wavefunction

real gaussian(real x, real center, real width) {
    return exp(-(x - center)^2 / (2 * width^2));
}

initial psi(x) = gaussian(x, 50.0, 5.0);

equation TDSE {
    i * hbar * ddt(psi) = -(hbar * hbar / (2 * mass)) * laplacian(psi);
}

boundary psi { periodic; }

evolve psi { from 0.0; to 50.0; step dt; }

observable probability_density = abs(psi)^2;            // field  -> probability_density.csv
observable total_probability   = integrate(abs(psi)^2); // scalar -> printed
```

The `examples/` directory has all five worked examples of spec chapter 9:

| File | Equation | Shows |
|---|---|---|
| `example_9_1_free_particle.bessel` | TDSE, 1D | periodic boundary, probability conservation |
| `example_9_2_barrier_2d.bessel` | TDSE, 2D | ADI solver, a potential given by a function (large: 1000 x 1000 grid) |
| `example_9_3_harmonic_tise.bessel` | TISE, 1D | eigensolver, operators, `expectation` (needs ARPACK) |
| `example_9_4_condensate_gpe.bessel` | GPE, 1D | nonlinear term, Picard iteration, absorbing boundary |
| `example_9_5_spinor_tdse.bessel` | TDSE, 1D, SI units | two-component spinor, units, Pauli operator |

Each has a hand-written C program next to it (`example_*.c`) that solves the same problem and is used as the reference in the tests.

## Compiling and Running Programs

The driver works like `gcc`: it compiles a `.bessel` file to an executable, which you then run.

```bash
bessel program.bessel -o program        # compile (optimizations on, the default)
./program                               # run
```

### Optimization levels

```bash
bessel -O0 program.bessel -o program_O0     # no loop optimizations
bessel -O2 program.bessel -o program_O2     # all optimizations (same as the default)
bessel --no-tile --no-vectorize program.bessel -o program_partial   # switch passes off one by one
bessel --opt-report program.bessel -o program   # print why each optimization was or was not applied
```

`-O0` switches off the BESSEL loop optimizations; the final machine-code step always uses clang `-O2`. All levels compute the same results (up to floating-point rounding).

### Looking at the compiler stages

```bash
bessel --emit=stencil program.bessel    # Stencil IR after semantic analysis
bessel --emit=bessel  program.bessel    # the `bessel` MLIR dialect
bessel --emit=affine  program.bessel    # affine program after code generation and optimization
bessel --emit=llvm    program.bessel    # LLVM IR
```

With `--emit`, output goes to standard output unless `-o` is given. The driver also accepts a `.mlir` file in the `bessel` dialect as input.

### Program output

- **Scalar observables** are printed to standard output as `name = value`. In a TDSE or GPE program each one is printed twice, for the field at `from` and at `to`. A complex value is printed as `a + bi`; a part that is only rounding noise (below 1e-12 of the other part) is left out.
- **Field observables** are written to `name.csv` in the current directory, one entry per grid point, first declared axis fastest (2D: one line per `y`, `x` values separated by commas). An entry of a complex or multi-component field lists its components separated by `;`.
- If the GPE Picard iteration reaches its iteration limit before its tolerance, a warning goes to standard error.

### Options

| Option | Meaning |
|---|---|
| `-o <file>` | output file (default `a.out`, or standard output with `--emit`) |
| `--emit=stencil` | stop after semantic analysis and print StencilIR |
| `--emit=bessel` | print the `bessel` MLIR dialect |
| `--emit=affine` | print the affine program after code generation and optimization |
| `--emit=llvm` | print LLVM IR |
| `-O0` | no affine optimizations (the final clang step still uses `-O2`) |
| `-O`, `-O1`, `-O2`, `-O3` | all affine optimizations (the default) |
| `--no-temporal-blocking`, `--no-fusion`, `--no-vectorize`, `--no-tile`, `--no-parallelize` | switch off one optimization |
| `--tile-size=N`, `--vector-size=N`, `--time-tile=N`, `--space-tile=N` | optimization parameters (defaults 32, 4, 16, 64) |
| `--opt-report` | print why each optimization was or was not applied |
| `--strict-complex` | C99 Annex G complex multiply and divide (slower) |
| `--cc=<path>`, `-v`, `--save-temps` | clang to use, print the clang command, keep the temporary `.ll` file |
| `-h`, `--help` | list the options |

Environment variables read by the driver:

| Variable | Meaning |
|---|---|
| `BESSEL_CC` | clang used for the final step (default: the clang of the LLVM used to build BESSEL) |
| `BESSEL_RUNTIME` | path of `libbessel_rt.a` (default: the one in the build directory) |
| `BESSEL_EIGS_LIBS` | libraries for the TISE eigensolver (default `-larpack -llapack -lblas -lgfortran`) |

ARPACK is linked only for TISE programs, so TDSE and GPE programs build without it.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | lexical or syntax error (or the input file cannot be opened) |
| 2 | bad command line |
| 3 | semantic error |
| 4 | back-end error (MLIR generation, lowering or clang failed) |

Errors are reported with file, line and column; independent errors are all reported. For example, the program of spec section 6.5 gives:

```
spec_6_5_rejection.bessel:15:9: error: dimensional mismatch in equation body -- the coefficient `5' of psi is dimensionless, expected [J]
spec_6_5_rejection.bessel:29:19: error: expectation() arity mismatch -- operator Sz expects arity 2, field psi has arity 1
```

## Optimizations

The pipeline runs temporal blocking, loop fusion, vectorization, tiling and parallelization on the affine program. Each transformation is applied only where dependence analysis proves it legal; `--opt-report` shows the decisions.

- Tiling and vectorization use MLIR's own utilities through legality-checked passes (`bessel-affine-tile`, `bessel-affine-vectorize`). In MLIR 17.0.6, the upstream `affine-loop-tile` and `affine-super-vectorize` passes give wrong results on a plain explicit stencil; see `mlir/lib/Bessel/SafeAffine.cpp`.
- The stencil and pointwise loop nests of 2D and 3D programs are tiled and vectorized. The Thomas line solves are recurrences along a line, so they are not tiled or vectorized along that line (spec 7.2).
- Temporal blocking (`bessel-temporal-blocking`) skews and tiles explicit time-stepping stencils only when dependence analysis proves it legal. It never applies to the Crank-Nicolson (TDSE) and Picard (GPE) code (spec 7.4); `--opt-report` prints the reason. It does apply to the explicit heat stencils in `mlir/test/opt_apply/`.
- `affine-parallelize` marks the parallel loops, but they are still lowered to sequential code.
- Complex multiply and divide are lowered with the plain formulas (Smith's algorithm for division), like `-fcx-limited-range` in gcc and clang. MLIR's default lowering adds C99 Annex G checks for infinite and NaN operands, which made the generated code several times slower. Results differ only when an operand is infinite or NaN; `--strict-complex` restores MLIR's version.

With `bessel-opt`, the same pipeline is available as `--bessel-optimize`, for example:

```bash
mlir/build/bin/bessel-opt --emit-affine examples/example_9_1_free_particle.bessel -o prog.mlir
mlir/build/bin/bessel-opt prog.mlir --bessel-optimize="tile=false report=true"
```

## The Front End on Its Own

`build/bessel` (built by `make`) runs only parsing and semantic analysis. It needs no LLVM and is useful for checking programs:

```bash
./build/bessel [--parse-only] [--emit-stencil] [--no-program-checks] <program.bessel>
```

- If the program is valid, the typed AST and the program record of semantic analysis are printed to standard output and the exit code is `0`. `--parse-only` prints the untyped AST; `--emit-stencil` prints the Stencil IR instead; `--no-program-checks` skips the whole-program rules (for files that hold declarations only).
- Every lexical or syntax error is printed to standard error with its line and column (exit code `1`); every semantic error likewise (exit code `3`).

To see the token stream of a program (useful for debugging), build the standalone lexer after running `make`:

```bash
gcc -std=c11 -D_POSIX_C_SOURCE=200809L -DBESSEL_LEXER_STANDALONE -Isrc -Ibuild \
    -o build/bessel_lexer build/lex.yy.c
./build/bessel_lexer <program.bessel>
```

## Testing

Run the tests from the repository root after building.

| Command | What it checks | Needs |
|---|---|---|
| `make test-p1` | lexer, equation classification, Stencil IR, the C reference programs and their physics | `gcc` |
| `make test-p2` ... `make test-p4`, `make test-p6` | semantic analysis: types and units, expressions, statements, operators and observables | `gcc` |
| `make test-spec` | spec conformance regressions in `tests/spec/` (front end; the back-end part runs when the driver is built) | `gcc`; driver for the back-end part |
| `ctest --test-dir mlir/build --output-on-failure` | dialect parsing and verification, lowering, optimization legality (110 tests) | back end |
| `make test-p5 LLVM_ROOT=$LLVM_ROOT` | TDSE / GPE code generation against the reference C programs | back end |
| `make test-e2e` | all five examples through the driver (optimized and `-O0`) against the references, exit codes, every `--emit` stage | back end, ARPACK |
| `make test-opt LLVM_ROOT=$LLVM_ROOT` | the optimizations change no result | back end, ARPACK for 9.3 |

The scripts look for the back end in `mlir/build`. If you built it elsewhere, point them at it:

```bash
export BESSEL=/path/to/build/bin/bessel BESSEL_OPT=/path/to/build/bin/bessel-opt DRIVER=$BESSEL
```

Generated test files go to `build/` (`build/e2e`, `build/optcheck`, ...).

## Benchmark

```bash
python3 tests/bench/bench.py --quick     # a few minutes
python3 tests/bench/bench.py             # full run, larger grids and more steps
```

The benchmark compares the generated code with the hand-written C programs in `examples/` (for the TISE, with `tests/bench/tise_baseline.c`, which calls the same ARPACK eigensolver). Every build is first checked against the baseline and against physical checks (conserved probability and spin, exact TISE energy), and only correct runs are timed. It varies grid size and number of time steps, and switches the optimizations on one at a time. Results go to `build/bench/results.csv` and `build/bench/report.md`. Run it on an otherwise idle machine; timings in WSL on a busy machine vary a lot from run to run.

## Troubleshooting

| Problem | Fix |
|---|---|
| `cmake` cannot find `MLIRConfig.cmake` | `LLVM_ROOT` must be an LLVM 17.0.6 installation built with MLIR (see [Setup](#2-llvmmlir-1706)); check that `$LLVM_ROOT/lib/cmake/mlir` exists. |
| `make test-p5` / `make test-opt`: `set LLVM_ROOT ...` | pass it: `make test-p5 LLVM_ROOT=$HOME/llvm-17`. |
| `cannot find -larpack` (or `-llapack`, `-lblas`, `-lgfortran`) when compiling a TISE program | install `libarpack2-dev liblapack-dev libblas-dev gfortran`, or set `BESSEL_EIGS_LIBS` to the libraries on your system. Other programs do not need them. |
| `bessel: command not found` | use the full path `mlir/build/bin/bessel`, or add `mlir/build/bin` to `PATH`. |
| `make: *** No targets specified and no makefile found` | run `make` from the repository root. |
| test scripts fail with `: not found` or `$'\r'` errors | the scripts have Windows line endings (for example after a checkout with `core.autocrlf=true`); check out again with `git config core.autocrlf input`, or convert them with `sed -i 's/\r$//' tests/*.sh`. |
| very slow builds in WSL | the repository is on the Windows drive (`/mnt/c`); build in the Linux file system instead, for example `cmake -S mlir -B ~/bessel-build ...`, and set `BESSEL` / `BESSEL_OPT` for the tests. |

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
