#include "Bessel/BesselDialect.h"
#include "MLIRGen.h"
#include "bessel_frontend.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace mlir;

static cl::opt<bool> emitBessel("emit-bessel", cl::desc("Emit Bessel dialect IR from AST"), cl::init(false));
static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<input.bessel>"), cl::init("-"));
static cl::opt<std::string> outputFile("o", cl::desc("Output filename"), cl::value_desc("filename"), cl::init("-"));

int main(int argc, char **argv) {
  registerAsmPrinterCLOptions();
  registerMLIRContextCLOptions();
  cl::ParseCommandLineOptions(argc, argv, "Bessel optimizer driver\n");

  if (emitBessel) {
    int status = 0;
    BesselFrontend *fe = bessel_frontend_open(inputFile.c_str(), &status);
    if (!fe) {
      llvm::errs() << "Frontend failed with status " << status << "\n";
      return 1;
    }

    MLIRContext context;
    context.loadDialect<func::FuncDialect>();
    context.loadDialect<arith::ArithDialect>();
    context.loadDialect<math::MathDialect>();
    context.loadDialect<complex::ComplexDialect>();
    context.loadDialect<memref::MemRefDialect>();
    context.loadDialect<scf::SCFDialect>();
    context.loadDialect<bessel::BesselDialect>();

    bessel::MLIRGen generator(context);
    ModuleOp mod = generator.generate(fe);
    bessel_frontend_close(fe);

    if (failed(verify(mod))) {
      llvm::errs() << "Generated Bessel module failed verification\n";
      return 1;
    }

    std::error_code ec;
    raw_fd_ostream out(outputFile, ec);
    if (ec) {
      llvm::errs() << "Could not open output file: " << ec.message() << "\n";
      return 1;
    }
    mod.print(out);
    return 0;
  }

  DialectRegistry registry;
  registry.insert<bessel::BesselDialect, mlir::arith::ArithDialect, mlir::complex::ComplexDialect, mlir::func::FuncDialect, mlir::math::MathDialect, mlir::memref::MemRefDialect, mlir::scf::SCFDialect>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Bessel optimizer driver\n", registry));
}