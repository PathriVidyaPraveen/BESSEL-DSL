#ifndef BESSEL_OPTIMIZE_H
#define BESSEL_OPTIMIZE_H

// Optimization pipeline on the affine level (spec 7.3, 7.4).
//
//   bessel-temporal-blocking   our pass (TemporalBlocking.cpp)
//   affine-loop-fusion         upstream MLIR
//   bessel-affine-vectorize    MLIR's super-vectorizer, legality-checked (SafeAffine.cpp)
//   bessel-affine-tile         MLIR's loop tiling, legality-checked (SafeAffine.cpp)
//   affine-parallelize         upstream MLIR
//
// Each one can be switched off. The pipeline runs after
// --bessel-equation-codegen and --lower-bessel-to-affine.

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"

#include <memory>

namespace bessel {

struct OptOptions {
  bool temporalBlocking = true;
  bool fusion = true;
  bool vectorize = true;
  bool tile = true;
  bool parallelize = true;
  unsigned tileSize = 32;    // bessel-affine-tile
  unsigned vectorSize = 4;   // bessel-affine-vectorize (4 x f64 = 256 bit)
  unsigned timeTile = 16;    // temporal blocking: time steps per block
  unsigned spaceTile = 64;   // temporal blocking: points per block and axis
  bool report = false;       // passes print why they did / did not fire
};

// Adds the passes selected in opts to pm (pm is anchored on the module).
// Returns failure if an upstream pass cannot be found.
mlir::LogicalResult addOptimizationPasses(mlir::OpPassManager &pm, const OptOptions &opts);

std::unique_ptr<mlir::Pass> createTemporalBlockingPass(unsigned timeTile = 16,
                                                       unsigned spaceTile = 64,
                                                       bool report = false);

std::unique_ptr<mlir::Pass> createSafeTilePass(unsigned tileSize = 32, bool report = false);
std::unique_ptr<mlir::Pass> createSafeVectorizePass(unsigned vectorSize = 4,
                                                    bool report = false);

// Registers --bessel-temporal-blocking, --bessel-affine-tile,
// --bessel-affine-vectorize and the pipeline --bessel-optimize.
void registerOptimizationPasses();

} // namespace bessel

#endif