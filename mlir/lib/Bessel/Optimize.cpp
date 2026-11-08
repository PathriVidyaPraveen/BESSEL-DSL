// The affine optimization pipeline (spec 7.3), with our temporal blocking
// pass (spec 7.4) in front.
//
// Order:  temporal blocking -> canonicalize -> loop fusion -> vectorize
//         -> tiling -> parallelize -> canonicalize, cse

#include "Bessel/Optimize.h"

#include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

#include <string>

using namespace mlir;

namespace bessel {

void registerTemporalBlockingPass(); // TemporalBlocking.cpp
void registerSafeAffinePasses();     // SafeAffine.cpp

namespace {

// make sure the upstream affine passes can be found by name
void ensureAffinePassesRegistered() {
  static bool done = false;
  if (!done) {
    mlir::affine::registerAffinePasses();
    done = true;
  }
}

LogicalResult addNamed(OpPassManager &fpm, const std::string &text) {
  if (failed(parsePassPipeline(text, fpm))) {
    llvm::errs() << "bessel: could not build pass '" << text << "'\n";
    return failure();
  }
  return success();
}

struct OptimizePipelineOptions : public PassPipelineOptions<OptimizePipelineOptions> {
  Option<bool> temporalBlocking{*this, "temporal-blocking",
                                llvm::cl::desc("run bessel-temporal-blocking"),
                                llvm::cl::init(true)};
  Option<bool> fusion{*this, "fusion", llvm::cl::desc("run affine-loop-fusion"),
                      llvm::cl::init(true)};
  Option<bool> vectorize{*this, "vectorize", llvm::cl::desc("run bessel-affine-vectorize"),
                         llvm::cl::init(true)};
  Option<bool> tile{*this, "tile", llvm::cl::desc("run bessel-affine-tile"),
                    llvm::cl::init(true)};
  Option<bool> parallelize{*this, "parallelize", llvm::cl::desc("run affine-parallelize"),
                           llvm::cl::init(true)};
  Option<unsigned> tileSize{*this, "tile-size", llvm::cl::desc("tile size"),
                            llvm::cl::init(32)};
  Option<unsigned> vectorSize{*this, "vector-size",
                              llvm::cl::desc("vector width"),
                              llvm::cl::init(4)};
  Option<unsigned> timeTile{*this, "time-tile",
                            llvm::cl::desc("temporal blocking: time steps per block"),
                            llvm::cl::init(16)};
  Option<unsigned> spaceTile{*this, "space-tile",
                             llvm::cl::desc("temporal blocking: points per block"),
                             llvm::cl::init(64)};
  Option<bool> report{*this, "report",
                      llvm::cl::desc("passes print their decisions"),
                      llvm::cl::init(false)};
};

} // namespace

LogicalResult addOptimizationPasses(OpPassManager &pm, const OptOptions &o) {
  ensureAffinePassesRegistered();
  OpPassManager &fpm = pm.nest<func::FuncOp>();

  if (o.temporalBlocking) {
    fpm.addPass(createTemporalBlockingPass(o.timeTile, o.spaceTile, o.report));
    fpm.addPass(createCanonicalizerPass()); // folds the i = j - s*t applies
  }
  if (o.fusion && failed(addNamed(fpm, "affine-loop-fusion")))
    return failure();
  if (o.vectorize)
    fpm.addPass(createSafeVectorizePass(o.vectorSize, o.report));
  if (o.tile)
    fpm.addPass(createSafeTilePass(o.tileSize, o.report));
  if (o.parallelize && failed(addNamed(fpm, "affine-parallelize")))
    return failure();

  fpm.addPass(createCanonicalizerPass());
  fpm.addPass(createCSEPass());
  return success();
}

void registerOptimizationPasses() {
  ensureAffinePassesRegistered();
  registerTemporalBlockingPass();
  registerSafeAffinePasses();
  PassPipelineRegistration<OptimizePipelineOptions>(
      "bessel-optimize",
      "BESSEL affine optimizations: temporal blocking, fusion, vectorize, tile, "
      "parallelize (each can be switched off)",
      [](OpPassManager &pm, const OptimizePipelineOptions &po) {
        OptOptions o;
        o.temporalBlocking = po.temporalBlocking;
        o.fusion = po.fusion;
        o.vectorize = po.vectorize;
        o.tile = po.tile;
        o.parallelize = po.parallelize;
        o.tileSize = po.tileSize;
        o.vectorSize = po.vectorSize;
        o.timeTile = po.timeTile;
        o.spaceTile = po.spaceTile;
        o.report = po.report;
        (void)addOptimizationPasses(pm, o);
      });
}

} // namespace bessel