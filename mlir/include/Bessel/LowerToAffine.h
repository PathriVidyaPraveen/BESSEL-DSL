#ifndef BESSEL_LOWERTOAFFINE_H
#define BESSEL_LOWERTOAFFINE_H


#include "Bessel/BesselOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <complex>
#include <memory>
#include <optional>

namespace bessel {

using cd = std::complex<double>;

struct BoundarySpec {
  enum Kind { None, Periodic, Dirichlet, Absorbing } kind = None;
  double value = 0.0;     
  double width = 0.0;     
  double strength = 0.0; 
};


struct GridSpec {
  llvm::SmallVector<double, 3> lo;
  llvm::SmallVector<double, 3> step;
  std::optional<double> hbar;
  BoundarySpec boundary;
};

GridSpec readGridSpec(mlir::ModuleOp module);

mlir::MemRefType fieldToMemRef(FieldType type);


class AffineEmitter {
public:
  struct AxisWeights {
    cd wm, w0, wp;
  };

  AffineEmitter(mlir::OpBuilder &b, mlir::Location loc, const GridSpec &grid,
                llvm::DenseMap<mlir::Value, mlir::Value> &fieldMem)
      : b(b), loc(loc), grid(grid), fieldMem(fieldMem) {}

  mlir::Value allocField(FieldType ty, bool zeroFill);


  mlir::LogicalResult stencilInto(mlir::Value src, mlir::Value dst, FieldType ty,
                                  llvm::ArrayRef<AxisWeights> weights);


  mlir::LogicalResult laplacianInto(mlir::Value src, mlir::Value dst, FieldType ty,
                                    llvm::ArrayRef<double> spacing);

  mlir::LogicalResult addAbsorbingTerm(mlir::Value src, mlir::Value dst, FieldType ty);

  mlir::Value applyOperator(mlir::Value opValue, mlir::Value src, FieldType ty);

  mlir::Value integrate(mlir::Value field, FieldType ty, double cellVolume);

  mlir::Value expectation(mlir::Value opValue, mlir::Value field, FieldType ty,
                          double cellVolume);

  mlir::LogicalResult clampBoundary(mlir::Value field, FieldType ty, double value);

private:
  mlir::Value applyTree(mlir::Value opValue, mlir::Value src, FieldType ty,
                        llvm::SmallVectorImpl<mlir::Value> &temps);

  mlir::OpBuilder &b;
  mlir::Location loc;
  const GridSpec &grid;
  llvm::DenseMap<mlir::Value, mlir::Value> &fieldMem;
};

std::unique_ptr<mlir::Pass> createLowerBesselToAffinePass(bool stubSolvers = false);
void registerBesselLoweringPasses();

} // namespace bessel

#endif 