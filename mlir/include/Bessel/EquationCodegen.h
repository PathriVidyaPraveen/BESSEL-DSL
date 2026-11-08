#ifndef BESSEL_EQUATIONCODEGEN_H
#define BESSEL_EQUATIONCODEGEN_H

// Equation-class code generation (spec 5.2, Person 5).
//
// Runs on the bessel dialect, before --lower-bessel-to-affine:
//   bessel.evolve (TDSE / GPE) -> time loop + Crank-Nicolson steps
//       1D    : Thomas (periodic: cyclic Thomas with Sherman-Morrison)
//       2D/3D : ADI, one Thomas line solve per grid line, sweep order
//               reversed on alternate steps
//       GPE   : the same step inside a Picard iteration (scf.while)
//   bessel.eigensolve (TISE) -> left untouched here (Person 6 adds the
//       sparse assembly + eigensolver path in generateEigensolve()).
//
// The generated code works on memrefs: stencil and pointwise nests are
// affine (the right-hand side uses AffineEmitter::stencilInto from
// LowerToAffine), the time loop is scf.for and the Picard loop scf.while.
// The evolved field enters and leaves through unrealized_conversion_cast
// bridges (!bessel.field <-> memref), which --lower-bessel-to-affine
// resolves.

#include "Bessel/BesselOps.h"
#include "Bessel/LowerToAffine.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"

#include <memory>

namespace bessel {

// Expand one TDSE / GPE evolve op in place. `grid` comes from readGridSpec().
mlir::LogicalResult generateTimeEvolution(EvolveOp op, const GridSpec &grid);

// TISE dispatch point (spec 5.2.2). Currently a stub that leaves the op for
// --lower-bessel-to-affine (which accepts it only with stub-solvers=true).
mlir::LogicalResult generateEigensolve(EigensolveOp op, const GridSpec &grid);

std::unique_ptr<mlir::Pass> createEquationCodegenPass();
void registerEquationCodegenPasses();

} // namespace bessel

#endif // BESSEL_EQUATIONCODEGEN_H