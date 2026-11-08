#include "Bessel/BesselDialect.h"
#include "Bessel/EquationCodegen.h"
#include "Bessel/LowerToAffine.h"
#include "Bessel/Optimize.h"
#include "MLIRGen.h"
#include "bessel_frontend.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
namespace {

struct EmitArgs {
  enum Mode { Bessel, Affine } mode = Bessel;
  std::string input;
  std::string output = "-";
  bool stubSolvers = false;
};
 
bool parseEmitArgs(int argc, char **argv, EmitArgs &out) {
  bool sawEmit = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--emit-bessel") {
      out.mode = EmitArgs::Bessel;
      sawEmit = true;
    } else if (a == "--emit-affine") {
      out.mode = EmitArgs::Affine;
      sawEmit = true;
    } else if (a == "--stub-solvers") {
      out.stubSolvers = true;
    } else if (a == "-o" && i + 1 < argc) {
      out.output = argv[++i];
    } else if (!a.empty() && a[0] != '-') {
      out.input = a;
    }
  }
  return sawEmit;
}
 
bool endsWith(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
 
int runEmit(const EmitArgs &args) {
  if (args.input.empty()) {
    llvm::errs() << "usage: bessel-opt --emit-bessel|--emit-affine "
                    "<file.bessel|file.mlir> [-o out]\n";
    return 1;
  }
 
  MLIRContext context;
  context.loadDialect<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                      complex::ComplexDialect, memref::MemRefDialect,
                      scf::SCFDialect, affine::AffineDialect, bessel::BesselDialect>();
 
  OwningOpRef<ModuleOp> mod;
  if (endsWith(args.input, ".mlir")) {
    mod = parseSourceFile<ModuleOp>(args.input, &context);
    if (!mod)
      return 1;
  } else {
    int status = 0;
    BesselFrontend *fe = bessel_frontend_open(args.input.c_str(), &status);
    if (!fe) {
      llvm::errs() << "Frontend failed with status " << status << "\n";
      return status != 0 ? status : 1;
    }
    bessel::MLIRGen generator(context);
    mod = OwningOpRef<ModuleOp>(generator.generate(fe));
    bessel_frontend_close(fe);
  }
 
  if (failed(verify(*mod))) {
    llvm::errs() << "Bessel module failed verification\n";
    return 1;
  }
 
  if (args.mode == EmitArgs::Affine) {
    PassManager pm(&context);
    // Equation-class code generation (TDSE / GPE time loop) comes first; with
    // --stub-solvers the solver placeholders are kept for a structural test.
    if (!args.stubSolvers)
      pm.addPass(bessel::createEquationCodegenPass());
    pm.addPass(bessel::createLowerBesselToAffinePass(args.stubSolvers));
    if (failed(pm.run(*mod))) {
      llvm::errs() << "Lowering to affine failed\n";
      return 1;
    }
    if (failed(verify(*mod))) {
      llvm::errs() << "Affine module failed verification\n";
      return 1;
    }
  }
 
  std::error_code ec;
  llvm::raw_fd_ostream out(args.output, ec);
  if (ec) {
    llvm::errs() << "Could not open output file: " << ec.message() << "\n";
    return 1;
  }
  mod->print(out);
  return 0;
}
 
} // namespace

int main(int argc, char **argv) {
  bessel::registerBesselLoweringPasses();
  bessel::registerEquationCodegenPasses();
  bessel::registerOptimizationPasses();
  mlir::registerTransformsPasses(); // canonicalize, cse, ...
 
  EmitArgs args;
  if (parseEmitArgs(argc, argv, args))
    return runEmit(args);
 
  DialectRegistry registry;
  registry.insert<bessel::BesselDialect, affine::AffineDialect, arith::ArithDialect,
                  complex::ComplexDialect, func::FuncDialect, math::MathDialect,
                  memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect>();
  return asMainReturnCode(
      MlirOptMain(argc, argv, "Bessel optimizer driver\n", registry));
}