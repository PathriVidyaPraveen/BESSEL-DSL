// Temporal blocking (spec 7.4).

#include "Bessel/Optimize.h"
#include "BandDeps.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassRegistry.h"

#include <string>

using namespace mlir;
using namespace mlir::affine;

namespace bessel {
namespace {

// largest skew we accept; bigger skews make tiles very slanted
constexpr int64_t kMaxSkew = 4;

struct Plan {
  bool candidate = false;          // false: not a time-stepping nest, stay quiet
  bool legal = false;
  SmallVector<int64_t, 4> skew;    // skew[0] = 0 (time), skew[k] for loop k
  SmallVector<SmallVector<int64_t, 4>, 8> dists; // for the report
  std::string why;                 // reason when not legal
};

// The dependences are collected
// first (collectBandDeps, SafeAffine.cpp), so that in report mode we only
// talk about nests whose outer loop really carries a dependence, i.e. nests
// that look like a time loop.
Plan analyze(MutableArrayRef<AffineForOp> band) {
  Plan p;
  unsigned n = band.size();

  // dependence distances (needed first to decide if this is a time loop)
  BandDeps deps = collectBandDeps(band);
  p.dists = deps.dists;
  p.candidate = deps.outerCarried || deps.analysisFailed;
  if (!p.candidate)
    return p; // the outer loop is not a time loop: stay quiet
  std::string badOp = deps.badOp;
  bool analysisFailed = deps.analysisFailed, nonConstant = deps.nonConstant;

  // loop shape
  for (AffineForOp f : band) {
    if (f.getNumResults() != 0) {
      p.why = "a loop carries values (iter_args / reduction)";
      return p;
    }
    if (!f.hasConstantLowerBound() || !f.hasConstantUpperBound()) {
      p.why = "loop bounds are not constants";
      return p;
    }
    if (f.getStep() != 1) {
      p.why = "loop step is not 1";
      return p;
    }
  }
  if (band[0].getConstantUpperBound() - band[0].getConstantLowerBound() < 2) {
    p.candidate = false; // a single time step: nothing to block
    return p;
  }

  // body contents
  if (!badOp.empty()) {
    p.why = "the loop body has an op with side effects or regions (" + badOp + ")";
    return p;
  }

  // (continued)
  if (analysisFailed) {
    p.why = "dependence analysis could not handle an access pair";
    return p;
  }
  if (nonConstant) {
    p.why = "a dependence distance is not a constant (it changes from one "
            "iteration to the next, e.g. an access like A[2*i], or an in-place "
            "update whose element is read again in every later time step)";
    return p;
  }

  // does the time loop carry a dependence that spreads in space?
  bool spread = false;
  for (auto &dv : p.dists) {
    if (dv[0] < 1)
      continue;
    for (unsigned k = 1; k < n; ++k)
      if (dv[k] != 0)
        spread = true;
  }
  if (!spread) {
    p.why = "the outer loop carries only dependences like (1,0,..) with no "
            "spread in space, so it is a line sweep, not a time-stepping "
            "stencil (nothing to gain)";
    return p;
  }

  // skew factors and the final check
  p.skew.assign(n, 0);
  for (auto &dv : p.dists) {
    for (unsigned k = 1; k < n; ++k) {
      if (dv[0] == 0) {
        if (dv[k] < 0) {
          p.why = "a dependence inside one time step has a negative component " +
                  distString(dv) + ", skewing in time cannot fix it";
          return p;
        }
        continue;
      }
      if (dv[k] < 0) {
        int64_t need = (-dv[k] + dv[0] - 1) / dv[0]; // ceil(-d_k / d_t)
        p.skew[k] = std::max(p.skew[k], need);
      }
    }
  }
  for (unsigned k = 1; k < n; ++k)
    if (p.skew[k] > kMaxSkew) {
      p.why = "the needed skew " + std::to_string(p.skew[k]) + " is too large";
      return p;
    }
  for (auto &dv : p.dists)
    for (unsigned k = 1; k < n; ++k)
      if (dv[k] + p.skew[k] * dv[0] < 0) { // cannot happen, but check anyway
        p.why = "a distance stays negative after skewing";
        return p;
      }
  p.legal = true;
  return p;
}

// Builds the skewed and tiled nest in front of band[0] and erases the old one.
void transform(MutableArrayRef<AffineForOp> band, ArrayRef<int64_t> skew, int64_t BT,
               int64_t BS) {
  unsigned n = band.size();
  AffineForOp root = band[0];
  MLIRContext *ctx = root.getContext();
  Location loc = root.getLoc();
  OpBuilder b(root);

  SmallVector<int64_t, 4> L(n), U(n);
  for (unsigned k = 0; k < n; ++k) {
    L[k] = band[k].getConstantLowerBound();
    U[k] = band[k].getConstantUpperBound();
  }
  AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);

  // tile loops: time first, then one per spatial axis (in the skewed space)
  AffineForOp tt = b.create<AffineForOp>(loc, L[0], U[0], BT);
  tt->setAttr("bessel.temporal_blocked", b.getDenseI64ArrayAttr(skew));
  b.setInsertionPointToStart(tt.getBody());
  SmallVector<Value, 4> tileIv = {tt.getInductionVar()};
  for (unsigned k = 1; k < n; ++k) {
    int64_t lo = L[k] + skew[k] * L[0];
    int64_t hi = U[k] + skew[k] * (U[0] - 1);
    AffineForOp f = b.create<AffineForOp>(loc, lo, hi, BS);
    b.setInsertionPointToStart(f.getBody());
    tileIv.push_back(f.getInductionVar());
  }

  // time loop inside the tile: tt <= t < min(tt + BT, Ut)
  AffineMap tLb = AffineMap::get(1, 0, {d0}, ctx);
  AffineMap tUb = AffineMap::get(1, 0, {d0 + BT, getAffineConstantExpr(U[0], ctx)}, ctx);
  AffineForOp tl = b.create<AffineForOp>(loc, ValueRange{tileIv[0]}, tLb,
                                         ValueRange{tileIv[0]}, tUb, 1);
  b.setInsertionPointToStart(tl.getBody());
  Value t = tl.getInductionVar();

  // space loops inside the tile:
  //   max(jj, Lk + s*t) <= j < min(jj + BS, Uk + s*t)
  SmallVector<Value, 4> jIv;
  for (unsigned k = 1; k < n; ++k) {
    AffineMap lb = AffineMap::get(2, 0, {d0, d1 * skew[k] + L[k]}, ctx);
    AffineMap ub = AffineMap::get(2, 0, {d0 + BS, d1 * skew[k] + U[k]}, ctx);
    AffineForOp f = b.create<AffineForOp>(loc, ValueRange{tileIv[k], t}, lb,
                                          ValueRange{tileIv[k], t}, ub, 1);
    b.setInsertionPointToStart(f.getBody());
    jIv.push_back(f.getInductionVar());
  }

  // old induction variables: t stays t, i_k = j_k - s_k * t
  IRMapping map;
  map.map(band[0].getInductionVar(), t);
  for (unsigned k = 1; k < n; ++k) {
    Value ik = jIv[k - 1];
    if (skew[k] != 0) {
      AffineMap m = AffineMap::get(2, 0, {d0 - d1 * skew[k]}, ctx);
      ik = b.create<AffineApplyOp>(loc, m, ValueRange{jIv[k - 1], t}).getResult();
    }
    map.map(band[k].getInductionVar(), ik);
  }
  for (Operation &op : band.back().getBody()->without_terminator())
    b.clone(op, map);

  root.erase();
}

struct TemporalBlockingPass
    : public PassWrapper<TemporalBlockingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TemporalBlockingPass)

  TemporalBlockingPass() = default;
  TemporalBlockingPass(const TemporalBlockingPass &other) : PassWrapper(other) {}
  TemporalBlockingPass(unsigned bt, unsigned bs, bool rep) {
    timeTile = bt;
    spaceTile = bs;
    report = rep;
  }

  StringRef getArgument() const final { return "bessel-temporal-blocking"; }
  StringRef getDescription() const final {
    return "Skew and tile explicit time-stepping stencil nests (spec 7.4); "
           "fires only when dependence analysis proves it legal";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AffineDialect>();
  }

  Option<unsigned> timeTile{*this, "time-tile",
                            llvm::cl::desc("time steps per block"), llvm::cl::init(16)};
  Option<unsigned> spaceTile{*this, "space-tile",
                             llvm::cl::desc("grid points per block and axis"),
                             llvm::cl::init(64)};
  Option<bool> report{*this, "report",
                      llvm::cl::desc("print a remark for every decision"),
                      llvm::cl::init(false)};

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    if (timeTile < 1 || spaceTile < 1) {
      fn.emitError("bessel-temporal-blocking: tile sizes must be at least 1");
      return signalPassFailure();
    }

    // time loops made by the equation codegen (scf.for / scf.while around
    // several affine nests): say why they are left alone
    if (report) {
      fn.walk([&](Operation *op) {
        if (!isa<scf::ForOp, scf::WhileOp>(op) || op->getParentOfType<scf::ForOp>())
          return;
        unsigned nests = 0;
        op->walk([&](AffineForOp f) {
          if (!f->getParentOfType<AffineForOp>())
            ++nests;
        });
        if (nests == 0)
          return;
        bool picard = false;
        op->walk([&](scf::WhileOp) { picard = true; });
        op->emitRemark() << "temporal blocking not applied: this time loop is "
                         << op->getName() << " with " << nests
                         << " separate loop nests in its body"
                         << (picard ? " and a Picard scf.while" : "")
                         << " (an implicit solver step), not one perfect affine "
                            "nest, so no constant dependence distances exist";
      });
    }

    // outermost affine loops that head a perfect nest of depth >= 2
    SmallVector<SmallVector<AffineForOp, 4>, 4> bands;
    fn.walk([&](AffineForOp f) {
      if (f->getParentOfType<AffineForOp>())
        return;
      SmallVector<AffineForOp, 4> band;
      getPerfectlyNestedLoops(band, f);
      if (band.size() >= 2 && band.size() <= 4)
        bands.push_back(band);
    });

    for (auto &band : bands) {
      Plan p = analyze(band);
      if (!p.candidate)
        continue;
      if (!p.legal) {
        if (report)
          band[0].emitRemark() << "temporal blocking not applied: " << p.why;
        continue;
      }
      if (report) {
        std::string ds;
        for (auto &dv : p.dists)
          if (dv[0] >= 1)
            ds += " " + distString(dv);
        band[0].emitRemark() << "temporal blocking applied: time-carried distances"
                             << ds << ", skew " << distString(p.skew)
                             << ", tiles " << (unsigned)timeTile << " steps x "
                             << (unsigned)spaceTile << " points";
      }
      transform(band, p.skew, timeTile, spaceTile);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTemporalBlockingPass(unsigned timeTile, unsigned spaceTile,
                                                 bool report) {
  return std::make_unique<TemporalBlockingPass>(timeTile, spaceTile, report);
}

void registerTemporalBlockingPass() { PassRegistration<TemporalBlockingPass>(); }

} // namespace bessel