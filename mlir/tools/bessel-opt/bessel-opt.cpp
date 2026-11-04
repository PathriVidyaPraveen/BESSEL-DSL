#include "Bessel/BesselDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<bessel::BesselDialect, mlir::arith::ArithDialect, mlir::complex::ComplexDialect, mlir::func::FuncDialect, mlir::math::MathDialect>();
  return mlir::asMainReturnCode( mlir::MlirOptMain(argc, argv, "Bessel optimizer driver\n", registry));
}
