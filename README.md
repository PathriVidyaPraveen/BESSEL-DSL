# BESSEL-DSL

**BESSEL** (Bose-Einstein-Schrodinger Simulation and Execution Language) is a domain-specific language for quantum physics and condensed matter physics, named in honor of Friedrich Wilhelm Bessel. This repository contains the language design and its compiler, built as the course project for **CS3423 Compilers-II**.

The full language is described in the [Language Specification](docs/BESSEL_Language_Specification.pdf).

## Project Status

| Phase | Status |
|---|---|
| Lexical analysis (Flex) | Done |
| Syntax analysis + AST construction (Bison) | Done |
| Semantic analysis | Planned |
| Intermediate representation | Planned |
| Optimizations | Planned |
| Code generation | Planned |

## Repository Structure

```
BESSEL-DSL/
├── Makefile      Builds the compiler
├── docs/         Language specification
├── src/          Compiler source code
├── tests/        Test programs and expected outputs
├── examples/     Sample BESSEL programs
├── runtime/      (Future) support library for generated programs
└── build/        Generated files and the compiler binary (created by make)
```

## Requirements

- `gcc` (C11)
- `flex`
- `bison` (3.x)
- `make`

On Ubuntu / Debian / WSL:

```bash
sudo apt install build-essential flex bison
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

```bash
./build/bessel <program.bessel>
```

- If the program is valid, its Abstract Syntax Tree (AST) is printed to standard output and the exit code is `0`.
- If the program has errors, each lexical or syntax error is printed to standard error with its line and column, and the exit code is non-zero.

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

Build using `cmake --build mlir/build --target bessel-opt -j2`.

Run using `./mlir/build/bin/bessel-opt input.mlir`.

## Testing

After building the MLIR component, run all tests using:

```bash
ctest --test-dir mlir/build --output-on-failure
```
