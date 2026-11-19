# BESSEL-DSL

**BESSEL** (Bose-Einstein-Schrodinger Simulation and Execution Language) is a domain-specific language for quantum physics and condensed matter physics, named in honor of Friedrich Wilhelm Bessel. This repository contains the language design and its compiler, built as the course project for **CS3423 Compilers-II**.

The full language is described in the [Language Specification](docs/BESSEL_Language_Specification.pdf).

## Project Status

| Phase | Status |
|---|---|
| Lexical analysis (Flex) | Done |
| Syntax analysis + AST construction (Bison) | Done |
| Semantic analysis | Done |
| Intermediate representation | Done |
| Optimizations | Done |
| Code generation | Done |

## Repository Structure

```
BESSEL-DSL/
├── Makefile      Builds the compiler
├── docs/         Language specification
├── src/          Compiler source code (front end)
├── mlir/         MLIR back end: dialect, lowering, optimizations, driver
├── tests/        Test programs and expected outputs
├── examples/     Sample BESSEL programs and their hand-written C references
├── runtime/      Support library for generated programs
└── build/        Generated files and the compiler binary (created by make)
```

## Requirements

- `gcc` (C11)
- `flex`
- `bison` (3.x)
- `make`
- LLVM/MLIR 17.0.6 with its matching `clang`, and `cmake` (for the MLIR component)
- ARPACK, LAPACK, BLAS and `gfortran` (eigensolver for TISE programs)
- `python3` (test and benchmark scripts)

On Ubuntu / Debian / WSL:

```bash
sudo apt install build-essential flex bison
sudo apt install cmake python3 libarpack2-dev liblapack-dev libblas-dev gfortran
```

## Building

From the repository root:

```bash
make
```

This produces the compiler at `build/bessel`. To remove all generated files:

```bash
make clean
```

## Usage

`build/bessel` is the front end (parsing and semantic analysis). The full compiler is the driver `mlir/build/bin/bessel` described in [Compiling BESSEL Programs](#compiling-bessel-programs).

```bash
./build/bessel [--parse-only] [--emit-stencil] [--no-program-checks] <program.bessel>
```

- If the program is valid, the typed AST and the program record of semantic analysis are printed to standard output and the exit code is `0`. `--parse-only` prints the untyped AST; `--emit-stencil` prints the Stencil IR instead.
- Every lexical or syntax error is printed to standard error with its line and column (exit code `1`); every semantic error likewise (exit code `3`). Independent errors are all reported.

### Running the lexer on its own

To see the token stream of a program (useful for debugging), build the standalone lexer after running `make`:

```bash
gcc -std=c11 -D_POSIX_C_SOURCE=200809L -DBESSEL_LEXER_STANDALONE -Isrc -Ibuild \
    -o build/bessel_lexer build/lex.yy.c
./build/bessel_lexer <program.bessel>
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Building the MLIR Component

Requires LLVM/MLIR 17.0.6 and its matching Clang compiler.

Set LLVM_ROOT to your LLVM installation directory. Then configure using:

`CC="$LLVM_ROOT/bin/clang" CXX="$LLVM_ROOT/bin/clang++" cmake -S mlir -B mlir/build -DMLIR_DIR="$LLVM_ROOT/lib/cmake/mlir" -DLLVM_DIR="$LLVM_ROOT/lib/cmake/llvm" -DCMAKE_BUILD_TYPE=Release`

Build using `cmake --build mlir/build -j2`.

Or do both steps with `make mlir LLVM_ROOT=/path/to/llvm-17`.

This produces `mlir/build/bin/bessel` (the compiler driver), `mlir/build/bin/bessel-opt` (the MLIR optimizer tool) and the runtime library `mlir/build/lib/libbessel_rt.a`.

Run using `./mlir/build/bin/bessel-opt input.mlir`.

## Compiling BESSEL Programs

The driver compiles a `.bessel` program to a native executable:

```bash
./mlir/build/bin/bessel examples/example_9_3_harmonic_tise.bessel -o harmonic
./harmonic
```

Scalar observables are printed to standard output as `name = value`; in a TDSE or GPE program each one is printed twice, for the field at `from` and at `to`. A complex value is printed as `a + bi`; a part that is only rounding noise (below 1e-12 of the other part) is left out. Field observables are written to `name.csv` in the current directory, one entry per grid point, first declared axis fastest; an entry of a complex or multi-component field lists its components separated by `;`. If the GPE Picard iteration reaches its iteration limit before its tolerance, a warning goes to standard error.

| Option | Meaning |
|---|---|
| `-o <file>` | output file (default `a.out`, or standard output with `--emit`) |
| `--emit=stencil` | stop after semantic analysis and print StencilIR |
| `--emit=bessel` | print the `bessel` MLIR dialect |
| `--emit=affine` | print the affine program after code generation and optimization |
| `--emit=llvm` | print LLVM IR |
| `-O0` | no affine optimizations (the final clang step still uses `-O2`) |
| `--no-temporal-blocking`, `--no-fusion`, `--no-vectorize`, `--no-tile`, `--no-parallelize` | switch off one optimization |
| `--tile-size=N`, `--vector-size=N`, `--time-tile=N`, `--space-tile=N` | optimization parameters (defaults 32, 4, 16, 64) |
| `--opt-report` | print why each optimization was or was not applied |
| `--strict-complex` | C99 Annex G complex multiply and divide (slower) |
| `--cc=<path>`, `-v`, `--save-temps` | clang to use, print the clang command, keep the temporary `.ll` file |

Exit codes:

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | lexical or syntax error (or the input file cannot be opened) |
| 2 | bad command line |
| 3 | semantic error |
| 4 | back-end error (MLIR generation, lowering or clang failed) |

ARPACK is linked only for TISE programs, so TDSE and GPE programs build without it.

### Optimizations

The pipeline runs temporal blocking, loop fusion, vectorization, tiling and parallelization on the affine program.

- Tiling and vectorization use MLIR's own utilities through legality-checked passes (`bessel-affine-tile`, `bessel-affine-vectorize`). In MLIR 17.0.6, the upstream `affine-loop-tile` and `affine-super-vectorize` passes give wrong results on a plain explicit stencil; see `mlir/lib/Bessel/SafeAffine.cpp`.
- Temporal blocking (`bessel-temporal-blocking`) skews and tiles explicit time-stepping stencils only when dependence analysis proves it legal. It never applies to the Crank-Nicolson (TDSE) and Picard (GPE) code; `--opt-report` prints the reason.
- `affine-parallelize` marks the parallel loops, but they are still lowered to sequential code.
- Complex multiply and divide are lowered with the plain formulas (Smith's algorithm for division), like `-fcx-limited-range` in gcc and clang. MLIR's default lowering adds C99 Annex G checks for infinite and NaN operands, which made the generated code 3 to 4 times slower. Results differ only when an operand is infinite or NaN; `--strict-complex` restores MLIR's version.

With `bessel-opt`, the same pipeline is available as `--bessel-optimize`, for example `--bessel-optimize="tile=false report=true"`.

## Testing

After building the MLIR component, run all tests using:

```bash
ctest --test-dir mlir/build --output-on-failure
```

Other test targets:

| Command | What it checks |
|---|---|
| `make test-p1` ... `make test-p4`, `make test-p6` | front end (`build/bessel`) |
| `make test-p5` | TDSE / GPE code generation against the reference C programs |
| `make test-e2e` | all five examples through the driver (optimized and `-O0`) against the references, exit codes, every `--emit` stage |
| `make test-opt` | the optimizations change no result |
| `make test-spec` | spec conformance regressions in `tests/spec/` (diagnostics of spec 6.5, the TDSE/GPE left-hand side, potentials of functions, multi-component fields, units on constants); the back-end part runs when the driver is built |

## Benchmark

```bash
python3 tests/bench/bench.py --quick     # a few minutes
python3 tests/bench/bench.py             # full run, larger grids and more steps
```

The benchmark compares the generated code with the hand-written C programs in `examples/` (for the TISE, with `tests/bench/tise_baseline.c`, which calls the same ARPACK eigensolver). Every build is first checked against the baseline and against physical checks (conserved probability and spin, exact TISE energy), and only correct runs are timed. It varies grid size and number of time steps, and switches the optimizations on one at a time. Results go to `build/bench/results.csv` and `build/bench/report.md`.