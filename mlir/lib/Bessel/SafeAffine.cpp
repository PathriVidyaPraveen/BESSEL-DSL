// Legality-checked tiling and vectorization (spec 7.3).
//
// We use the same MLIR utilities as the upstream passes affine-loop-tile
// (tilePerfectlyNested) and affine-super-vectorize (vectorizeAffineLoops),
// but we only hand them loops that are proven safe. // both upstream passes change the results of a plain explicit heat stencil

#include "BandDeps.h"
#include "Bessel/Optimize.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;
using namespace mlir::affine;

namespace bessel {

std::string distString(ArrayRef<int64_t> d) {
  std::string s = "(";
  for (size_t k = 0; k < d.size(); ++k)
    s += (k ? "," : "") + std::to_string(d[k]);
  return s + ")";
}

BandDeps collectBandDeps(MutableArrayRef<AffineForOp> band) {
  BandDeps r;
  unsigned n = band.size();

  // memory accesses of the innermost body, and the first op we cannot
  // reason about (a call, a non-affine load/store, an op with a region)
  SmallVector<Operation *, 16> accesses;
  for (Operation &op : band.back().getBody()->without_terminator()) {
    if (isa<AffineReadOpInterface, AffineWriteOpInterface>(op))
      accesses.push_back(&op);
    else if (r.badOp.empty() && (op.getNumRegions() != 0 || !isMemoryEffectFree(&op)))
      r.badOp = op.getName().getStringRef().str();
  }

  // every pair with at least one write, at depth d = 1..n (carried by loop
  // d-1) and n+1 (same iteration)
  for (unsigned d = 1; d <= n + 1; ++d) {
    for (Operation *a : accesses) {
      for (Operation *c : accesses) {
        if (!isa<AffineWriteOpInterface>(a) && !isa<AffineWriteOpInterface>(c))
          continue;
        MemRefAccess src(a), dst(c);
        if (src.memref != dst.memref)
          continue;
        SmallVector<DependenceComponent, 2> comps;
        DependenceResult res = checkMemrefAccessDependence(src, dst, d, nullptr, &comps);
        if (res.value == DependenceResult::Failure) {
          r.analysisFailed = true;
          continue;
        }
        if (!hasDependence(res))
          continue;
        if (d == 1)
          r.outerCarried = true;
        SmallVector<int64_t, 4> dist;
        bool constant = true;
        for (unsigned k = 0; k < n; ++k) {
          if (k >= comps.size() || !comps[k].lb || !comps[k].ub ||
              *comps[k].lb != *comps[k].ub) {
            constant = false;
            break;
          }
          dist.push_back(*comps[k].lb);
        }
        if (constant)
          r.dists.push_back(dist);
        else
          r.nonConstant = true;
      }
    }
  }
  return r;
}

namespace {

// ---------------------------------------------------------------------------
// bessel-affine-tile
// ---------------------------------------------------------------------------
struct SafeTilePass : public PassWrapper<SafeTilePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SafeTilePass)

  SafeTilePass() = default;
  SafeTilePass(const SafeTilePass &other) : PassWrapper(other) {}
  SafeTilePass(unsigned size, bool rep) {
    tileSize = size;
    report = rep;
  }

  StringRef getArgument() const final { return "bessel-affine-tile"; }
  StringRef getDescription() const final {
    return "affine-loop-tile, but only for bands whose dependences prove that "
           "rectangular tiling is legal";
  }

  Option<unsigned> tileSize{*this, "tile-size", llvm::cl::desc("tile size"),
                            llvm::cl::init(32)};
  Option<bool> report{*this, "report", llvm::cl::desc("print a remark per band"),
                      llvm::cl::init(false)};

  void runOnOperation() override {
    if (tileSize < 1)
      return;
    SmallVector<SmallVector<AffineForOp, 4>, 8> bands;
    getOperation().walk([&](AffineForOp f) {
      if (f->getParentOfType<AffineForOp>() || f->hasAttr("bessel.temporal_blocked"))
        return;
      SmallVector<AffineForOp, 4> band;
      getPerfectlyNestedLoops(band, f);
      if (band.size() >= 2)
        bands.push_back(band);
    });

    for (auto &band : bands) {
      bool simple = true;
      for (AffineForOp f : band)
        if (f.getNumResults() != 0 || !f.hasConstantLowerBound() ||
            !f.hasConstantUpperBound())
          simple = false;
      BandDeps deps = collectBandDeps(band);
      if (!simple || !deps.fullyPermutable()) {
        if (report)
          band[0].emitRemark() << "tiling not applied: "
                               << (!simple ? "non-constant bounds or iter_args"
                                           : "dependences do not prove that "
                                             "rectangular tiles are legal");
        continue;
      }
      SmallVector<unsigned, 4> sizes(band.size(), (unsigned)tileSize);
      if (failed(tilePerfectlyNested(band, sizes))) {
        if (report)
          band[0].emitRemark() << "tiling not applied: MLIR could not tile this band";
        continue;
      }
      if (report)
        band[0].emitRemark() << "tiling applied: " << band.size() << " loops, size "
                             << (unsigned)tileSize;
    }
  }
};

// ---------------------------------------------------------------------------
// bessel-affine-vectorize
// ---------------------------------------------------------------------------
struct SafeVectorizePass
    : public PassWrapper<SafeVectorizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SafeVectorizePass)

  SafeVectorizePass() = default;
  SafeVectorizePass(const SafeVectorizePass &other) : PassWrapper(other) {}
  SafeVectorizePass(unsigned width, bool rep) {
    vectorSize = width;
    report = rep;
  }

  StringRef getArgument() const final { return "bessel-affine-vectorize"; }
  StringRef getDescription() const final {
    return "affine-super-vectorize, but only for parallel innermost loops whose "
           "trip count is a multiple of the vector width";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<vector::VectorDialect>();
  }

  Option<unsigned> vectorSize{*this, "vector-size", llvm::cl::desc("vector width"),
                              llvm::cl::init(4)};
  Option<bool> report{*this, "report", llvm::cl::desc("print a remark per loop"),
                      llvm::cl::init(false)};

  void runOnOperation() override {
    if (vectorSize < 2)
      return;
    func::FuncOp fn = getOperation();
    llvm::DenseSet<Operation *> loops;
    unsigned skipped = 0;
    fn.walk([&](AffineForOp f) {
      bool innermost = true;
      f.getBody()->walk([&](AffineForOp) { innermost = false; });
      if (!innermost)
        return;
      if (f.getNumResults() != 0 || f.getStep() != 1 || !f.hasConstantLowerBound() ||
          !f.hasConstantUpperBound()) {
        ++skipped;
        return;
      }
      int64_t trip = f.getConstantUpperBound() - f.getConstantLowerBound();
      if (trip < (int64_t)vectorSize || trip % (int64_t)vectorSize != 0 ||
          !isLoopParallel(f)) {
        ++skipped;
        return;
      }
      loops.insert(f.getOperation());
    });
    if (report && (loops.size() + skipped) > 0)
      fn.emitRemark() << "vectorization: " << loops.size()
                      << " candidate loops, " << skipped
                      << " innermost loops left scalar (not parallel, trip count "
                         "not a multiple of "
                      << (unsigned)vectorSize << ", or non-constant bounds)";
    if (loops.empty())
      return;
    SmallVector<int64_t, 1> sizes = {(int64_t)vectorSize};
    vectorizeAffineLoops(fn, loops, sizes, /*fastestVaryingPattern=*/{});
  }
};

} // namespace

std::unique_ptr<Pass> createSafeTilePass(unsigned tileSize, bool report) {
  return std::make_unique<SafeTilePass>(tileSize, report);
}
std::unique_ptr<Pass> createSafeVectorizePass(unsigned vectorSize, bool report) {
  return std::make_unique<SafeVectorizePass>(vectorSize, report);
}
void registerSafeAffinePasses() {
  PassRegistration<SafeTilePass>();
  PassRegistration<SafeVectorizePass>();
}

} // namespace bessel