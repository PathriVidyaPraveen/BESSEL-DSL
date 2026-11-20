// bessel: the compiler driver.
#include "Bessel/BesselDialect.h"
#include "Bessel/EquationCodegen.h"
#include "Bessel/LowerToAffine.h"
#include "Bessel/Optimize.h"
#include "MLIRGen.h"
#include "bessel_frontend.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef BESSEL_RUNTIME_LIB
#define BESSEL_RUNTIME_LIB "libbessel_rt.a"
#endif
#ifndef BESSEL_CLANG
#define BESSEL_CLANG "clang"
#endif

using namespace mlir;

namespace {

enum ExitCode { kOk = 0, kSyntax = 1, kUsage = 2, kSemantic = 3, kBackend = 4 };
enum class Emit { Exe, Stencil, Bessel, Affine, LLVM };

struct Args {
  std::string input;
  std::string output;          // empty: a.out for executables, stdout otherwise
  Emit emit = Emit::Exe;
  bessel::OptOptions opt;
  std::string cc;              // clang to use (empty: BESSEL_CC or the built-in path)
  bool verbose = false;
  bool keepTemps = false;
  bool strictComplex = false;  // keep MLIR's C99 Annex G complex mul / div
};

void usage() {
  llvm::errs()
      << "usage: bessel [options] <file.bessel | file.mlir>\n"
         "  -o <file>                output file (default a.out, or stdout with --emit)\n"
         "  --emit=stencil|bessel|affine|llvm\n"
         "                           stop after that stage and print it\n"
         "  -O0                      no affine optimizations (LLVM still uses -O2)\n"
         "  --no-temporal-blocking   --no-fusion   --no-vectorize   --no-tile\n"
         "  --no-parallelize         switch off one optimization\n"
         "  --tile-size=N  --vector-size=N  --time-tile=N  --space-tile=N\n"
         "  --opt-report             print why each optimization fired or not\n"
         "  --cc=<path>              clang used for the last step\n"
         "  -v                       print the clang command\n"
         "  --save-temps             keep the temporary .ll file\n"
         "  --strict-complex         C99 Annex G complex mul / div (slower; default is\n"
         "                           the plain formulas, like -fcx-limited-range)\n"
         "exit status: 0 ok, 1 syntax error, 2 bad command line, 3 semantic error,\n"
         "             4 back-end error\n";
}

bool startsWith(const std::string &s, const char *p) { return s.rfind(p, 0) == 0; }
bool endsWith(const std::string &s, const std::string &suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// reads the number after '=' in "--name=N"; false if it is not a number >= 1
bool readCount(const std::string &a, unsigned &out) {
  std::string v = a.substr(a.find('=') + 1);
  if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos)
    return false;
  unsigned long n = std::strtoul(v.c_str(), nullptr, 10);
  if (n < 1 || n > 100000)
    return false;
  out = (unsigned)n;
  return true;
}

// returns false on a bad command line
bool parseArgs(int argc, char **argv, Args &a) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    if (s == "-h" || s == "--help") {
      usage();
      std::exit(kOk);
    } else if (s == "-o") {
      if (i + 1 >= argc)
        return false;
      a.output = argv[++i];
    } else if (startsWith(s, "--emit=")) {
      std::string k = s.substr(7);
      if (k == "stencil") a.emit = Emit::Stencil;
      else if (k == "bessel") a.emit = Emit::Bessel;
      else if (k == "affine") a.emit = Emit::Affine;
      else if (k == "llvm") a.emit = Emit::LLVM;
      else return false;
    } else if (s == "--emit-stencil") { // old C driver spelling
      a.emit = Emit::Stencil;
    } else if (s == "-O0") {
      a.opt.temporalBlocking = a.opt.fusion = a.opt.vectorize = false;
      a.opt.tile = a.opt.parallelize = false;
    } else if (s == "-O" || s == "-O1" || s == "-O2" || s == "-O3") {
      // every pass on (the default); sizes and --opt-report given earlier stay
      a.opt.temporalBlocking = a.opt.fusion = a.opt.vectorize = true;
      a.opt.tile = a.opt.parallelize = true;
    } else if (s == "--no-temporal-blocking") {
      a.opt.temporalBlocking = false;
    } else if (s == "--no-fusion") {
      a.opt.fusion = false;
    } else if (s == "--no-vectorize") {
      a.opt.vectorize = false;
    } else if (s == "--no-tile") {
      a.opt.tile = false;
    } else if (s == "--no-parallelize") {
      a.opt.parallelize = false;
    } else if (startsWith(s, "--tile-size=")) {
      if (!readCount(s, a.opt.tileSize)) return false;
    } else if (startsWith(s, "--vector-size=")) {
      if (!readCount(s, a.opt.vectorSize)) return false;
    } else if (startsWith(s, "--time-tile=")) {
      if (!readCount(s, a.opt.timeTile)) return false;
    } else if (startsWith(s, "--space-tile=")) {
      if (!readCount(s, a.opt.spaceTile)) return false;
    } else if (s == "--opt-report") {
      a.opt.report = true;
    } else if (startsWith(s, "--cc=")) {
      a.cc = s.substr(5);
    } else if (s == "-v") {
      a.verbose = true;
    } else if (s == "--save-temps") {
      a.keepTemps = true;
    } else if (s == "--strict-complex") {
      a.strictComplex = true;
    } else if (!s.empty() && s[0] == '-') {
      llvm::errs() << "bessel: unknown option '" << s << "'\n";
      return false;
    } else if (a.input.empty()) {
      a.input = s;
    } else {
      llvm::errs() << "bessel: more than one input file\n";
      return false;
    }
  }
  return !a.input.empty();
}

// MLIRGen and some MLIR code report problems with llvm::report_fatal_error,
// which would abort (exit 134). We print the message and exit with 4.
void fatalHandler(void *, const char *reason, bool) {
  llvm::outs().flush();
  std::fflush(stdout);
  std::fprintf(stderr, "bessel: error: %s\n", reason);
  std::fflush(stderr);
  std::_Exit(kBackend);
}

// opens -o for text output, or stdout
std::unique_ptr<llvm::raw_fd_ostream> openText(const std::string &path) {
  std::error_code ec;
  auto os = std::make_unique<llvm::raw_fd_ostream>(path.empty() ? "-" : path, ec);
  if (ec) {
    llvm::errs() << "bessel: cannot write '" << path << "': " << ec.message() << "\n";
    return nullptr;
  }
  return os;
}

// ---------------------------------------------------------------------------
// Fast complex multiply and divide.
//
// MLIR 17's convert-complex-to-standard lowers every complex.mul with the full
// C99 Annex G recovery for infinite / NaN operands: about 30 compares and
// selects per multiply. Our TDSE / GPE / spinor loops are full of complex
// multiplies, and the benchmark showed this made BESSEL code 2 to 4 times
// slower than the hand-written C. We lower them ourselves first, with the
// usual formulas (what gcc / clang do with -fcx-limited-range):
//   (a+bi)(c+di) = (ac - bd) + (ad + bc)i
//   (a+bi)/(c+di): Smith's algorithm, which avoids overflow in c^2 + d^2:
//     |c| >= |d|: r = d/c, den = c + d r, ((a + b r) + (b - a r)i) / den
//     otherwise : r = c/d, den = c r + d, ((a r + b) + (b r - a)i) / den
// Results differ from Annex G only when an operand is infinite or NaN, which a
// finite physics simulation never has. --strict-complex keeps MLIR's version.
// ---------------------------------------------------------------------------
struct FastComplexMul : public OpRewritePattern<complex::MulOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(complex::MulOp op, PatternRewriter &rw) const override {
    Location loc = op.getLoc();
    auto ty = llvm::cast<ComplexType>(op.getType());
    Type f = ty.getElementType();
    Value a = rw.create<complex::ReOp>(loc, f, op.getLhs());
    Value b = rw.create<complex::ImOp>(loc, f, op.getLhs());
    Value c = rw.create<complex::ReOp>(loc, f, op.getRhs());
    Value d = rw.create<complex::ImOp>(loc, f, op.getRhs());
    Value re = rw.create<arith::SubFOp>(loc, rw.create<arith::MulFOp>(loc, a, c),
                                        rw.create<arith::MulFOp>(loc, b, d));
    Value im = rw.create<arith::AddFOp>(loc, rw.create<arith::MulFOp>(loc, a, d),
                                        rw.create<arith::MulFOp>(loc, b, c));
    rw.replaceOpWithNewOp<complex::CreateOp>(op, ty, re, im);
    return success();
  }
};

struct FastComplexDiv : public OpRewritePattern<complex::DivOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(complex::DivOp op, PatternRewriter &rw) const override {
    Location loc = op.getLoc();
    auto ty = llvm::cast<ComplexType>(op.getType());
    Type f = ty.getElementType();
    Value a = rw.create<complex::ReOp>(loc, f, op.getLhs());
    Value b = rw.create<complex::ImOp>(loc, f, op.getLhs());
    Value c = rw.create<complex::ReOp>(loc, f, op.getRhs());
    Value d = rw.create<complex::ImOp>(loc, f, op.getRhs());
    auto mul = [&](Value x, Value y) { return rw.create<arith::MulFOp>(loc, x, y).getResult(); };
    auto add = [&](Value x, Value y) { return rw.create<arith::AddFOp>(loc, x, y).getResult(); };
    auto sub = [&](Value x, Value y) { return rw.create<arith::SubFOp>(loc, x, y).getResult(); };
    auto div = [&](Value x, Value y) { return rw.create<arith::DivFOp>(loc, x, y).getResult(); };
    // case |c| >= |d|
    Value r1 = div(d, c);
    Value den1 = add(c, mul(d, r1));
    Value re1 = div(add(a, mul(b, r1)), den1);
    Value im1 = div(sub(b, mul(a, r1)), den1);
    // case |c| < |d|
    Value r2 = div(c, d);
    Value den2 = add(mul(c, r2), d);
    Value re2 = div(add(mul(a, r2), b), den2);
    Value im2 = div(sub(mul(b, r2), a), den2);
    Value absC = rw.create<math::AbsFOp>(loc, c);
    Value absD = rw.create<math::AbsFOp>(loc, d);
    Value first = rw.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGE, absC, absD);
    Value re = rw.create<arith::SelectOp>(loc, first, re1, re2);
    Value im = rw.create<arith::SelectOp>(loc, first, im1, im2);
    rw.replaceOpWithNewOp<complex::CreateOp>(op, ty, re, im);
    return success();
  }
};

LogicalResult lowerFastComplex(ModuleOp m) {
  RewritePatternSet patterns(m.getContext());
  patterns.add<FastComplexMul, FastComplexDiv>(m.getContext());
  return applyPatternsAndFoldGreedily(m, std::move(patterns));
}

void addLowerToLLVMPasses(PassManager &pm) {
  // order matters: vector-to-scf before lower-affine (it creates affine.apply),
  // vector-to-llvm before the memref lowering (it creates memref ops)
  pm.addPass(createConvertVectorToSCFPass());
  pm.addPass(createLowerAffinePass());
  pm.addPass(createConvertSCFToCFPass());
  pm.addPass(createConvertVectorToLLVMPass());
  pm.addPass(createConvertComplexToStandardPass());
  pm.addPass(createConvertMathToLLVMPass());
  pm.addPass(createConvertMathToLibmPass());
  pm.addPass(createConvertComplexToLLVMPass());
  pm.addPass(arith::createArithExpandOpsPass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(createArithToLLVMConversionPass());
  pm.addPass(createConvertFuncToLLVMPass());
  pm.addPass(createConvertControlFlowToLLVMPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
}

int run(const Args &a) {
  DialectRegistry registry;
  registry.insert<bessel::BesselDialect, affine::AffineDialect, arith::ArithDialect,
                  complex::ComplexDialect, func::FuncDialect, math::MathDialect,
                  memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect,
                  LLVM::LLVMDialect>();
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  // Without a handler MLIR prints errors only, so the --opt-report remarks of
  // the optimization passes were lost. Print errors and warnings always and
  // remarks when --opt-report is given.
  context.printOpOnDiagnostic(false); // no IR dump attached to every remark
  auto where = [](Location l) {
    std::string s;
    if (!llvm::isa<UnknownLoc>(l)) {
      llvm::raw_string_ostream os(s);
      os << l << ": ";
    } else {
      s = "bessel: ";
    }
    return s;
  };
  ScopedDiagnosticHandler diagHandler(&context, [&](Diagnostic &d) {
    const char *sev = "error";
    switch (d.getSeverity()) {
    case DiagnosticSeverity::Remark:
      if (!a.opt.report)
        return success();
      sev = "remark";
      break;
    case DiagnosticSeverity::Warning: sev = "warning"; break;
    case DiagnosticSeverity::Note: sev = "note"; break;
    default: break;
    }
    llvm::errs() << where(d.getLocation()) << sev << ": " << d << "\n";
    for (Diagnostic &n : d.getNotes())
      llvm::errs() << where(n.getLocation()) << "note: " << n << "\n";
    return success();
  });

  // ---- front end ----
  OwningOpRef<ModuleOp> mod;
  if (endsWith(a.input, ".mlir")) {
    if (a.emit == Emit::Stencil) {
      llvm::errs() << "bessel: --emit=stencil needs a .bessel input\n";
      return kUsage;
    }
    mod = parseSourceFile<ModuleOp>(a.input, &context);
    if (!mod)
      return kSyntax;
  } else {
    int status = 0;
    BesselFrontend *fe = bessel_frontend_open(a.input.c_str(), &status);
    if (!fe) {
      // bessel_frontend_open: 1 cannot open / syntax, 3 semantic, 4 out of memory
      if (status == 3)
        return kSemantic;
      if (status == 4)
        return kBackend;
      return kSyntax;
    }
    if (a.emit == Emit::Stencil) {
      FILE *out = a.output.empty() ? stdout : std::fopen(a.output.c_str(), "w");
      if (!out) {
        std::perror(a.output.c_str());
        bessel_frontend_close(fe);
        return kBackend;
      }
      bessel_frontend_print_stencil(fe, out);
      if (out != stdout)
        std::fclose(out);
      bessel_frontend_close(fe);
      return kOk;
    }
    bessel::MLIRGen gen(context);
    mod = OwningOpRef<ModuleOp>(gen.generate(fe));
    bessel_frontend_close(fe);
  }
  if (!mod || failed(verify(*mod))) {
    llvm::errs() << "bessel: the generated bessel module is not valid\n";
    return kBackend;
  }
  if (a.emit == Emit::Bessel) {
    auto os = openText(a.output);
    if (!os)
      return kBackend;
    mod->print(*os);
    *os << "\n";
    return kOk;
  }

  // ---- equation codegen, lowering to affine, optimizations ----
  {
    PassManager pm(&context);
    pm.addPass(bessel::createEquationCodegenPass());
    pm.addPass(bessel::createLowerBesselToAffinePass(/*stubSolvers=*/false));
    if (failed(bessel::addOptimizationPasses(pm, a.opt)))
      return kBackend;
    if (failed(pm.run(*mod))) {
      llvm::errs() << "bessel: lowering to affine failed\n";
      return kBackend;
    }
  }
  if (a.emit == Emit::Affine) {
    auto os = openText(a.output);
    if (!os)
      return kBackend;
    mod->print(*os);
    *os << "\n";
    return kOk;
  }

  // ---- LLVM dialect and LLVM IR ----
  if (!a.strictComplex && failed(lowerFastComplex(*mod))) {
    llvm::errs() << "bessel: complex lowering failed\n";
    return kBackend;
  }
  {
    PassManager pm(&context);
    addLowerToLLVMPasses(pm);
    if (failed(pm.run(*mod))) {
      llvm::errs() << "bessel: lowering to the LLVM dialect failed\n";
      return kBackend;
    }
  }
  llvm::LLVMContext llvmCtx;
  std::unique_ptr<llvm::Module> llvmMod = translateModuleToLLVMIR(*mod, llvmCtx, "bessel");
  if (!llvmMod) {
    llvm::errs() << "bessel: translation to LLVM IR failed\n";
    return kBackend;
  }
  if (a.emit == Emit::LLVM) {
    auto os = openText(a.output);
    if (!os)
      return kBackend;
    llvmMod->print(*os, nullptr);
    return kOk;
  }

  // ---- native code: clang ----
  if (!llvmMod->getFunction("bessel_main")) {
    llvm::errs() << "bessel: the program has no bessel_main (nothing to run)\n";
    return kBackend;
  }
  bool needsEigs = llvmMod->getFunction("bessel_tise_lowest_mr") != nullptr;

  int fd = -1;
  llvm::SmallString<128> llPath;
  if (llvm::sys::fs::createTemporaryFile("bessel", "ll", fd, llPath)) {
    llvm::errs() << "bessel: cannot create a temporary file\n";
    return kBackend;
  }
  {
    llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
    llvmMod->print(os, nullptr);
  }

  std::string cc = a.cc;
  if (cc.empty())
    if (const char *e = std::getenv("BESSEL_CC"))
      cc = e;
  if (cc.empty())
    cc = BESSEL_CLANG;
  if (cc.find('/') == std::string::npos) { // a bare name: look in PATH
    auto found = llvm::sys::findProgramByName(cc);
    if (!found) {
      llvm::errs() << "bessel: cannot find '" << cc << "' (use --cc= or BESSEL_CC)\n";
      return kBackend;
    }
    cc = *found;
  }
  std::string rtlib = BESSEL_RUNTIME_LIB;
  if (const char *e = std::getenv("BESSEL_RUNTIME"))
    rtlib = e;

  std::string out = a.output.empty() ? "a.out" : a.output;
  std::vector<std::string> argv = {cc, "-O2", "-Wno-override-module",
                                   std::string(llPath.str()), rtlib, "-o", out};
  if (needsEigs) { // TISE: the external eigensolver (spec 5.3 step 8)
    const char *e = std::getenv("BESSEL_EIGS_LIBS");
    std::string libs = e ? e : "-larpack -llapack -lblas -lgfortran";
    size_t p = 0;
    while (p < libs.size()) {
      size_t q = libs.find(' ', p);
      if (q == std::string::npos) q = libs.size();
      if (q > p) argv.push_back(libs.substr(p, q - p));
      p = q + 1;
    }
  }
  argv.push_back("-lm");

  std::vector<llvm::StringRef> refs(argv.begin(), argv.end());
  if (a.verbose) {
    for (auto &s : argv)
      llvm::errs() << s << " ";
    llvm::errs() << "\n";
  }
  std::string err;
  int rc = llvm::sys::ExecuteAndWait(cc, refs, std::nullopt, {}, 0, 0, &err);
  if (!a.keepTemps)
    llvm::sys::fs::remove(llPath);
  else
    llvm::errs() << "bessel: kept " << llPath << "\n";
  if (rc != 0) {
    llvm::errs() << "bessel: clang failed" << (err.empty() ? "" : ": ") << err << "\n";
    return kBackend;
  }
  return kOk;
}

} // namespace

int main(int argc, char **argv) {
  llvm::install_fatal_error_handler(fatalHandler, nullptr);
  Args a;
  if (!parseArgs(argc, argv, a)) {
    usage();
    return kUsage;
  }
  return run(a);
}