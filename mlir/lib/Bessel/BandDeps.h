#ifndef BESSEL_BANDDEPS_H
#define BESSEL_BANDDEPS_H

// Dependence distances of a perfect affine loop nest ("band"). Shared by
// TemporalBlocking.cpp and SafeAffine.cpp. Internal to lib/Bessel.

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <string>

namespace bessel {

struct BandDeps {
  // one constant distance vector per dependence (size = band depth)
  llvm::SmallVector<llvm::SmallVector<int64_t, 4>, 8> dists;
  bool analysisFailed = false; // checkMemrefAccessDependence gave up on a pair
  bool nonConstant = false;    // some dependence has a distance that varies
  bool outerCarried = false;   // the outermost loop carries a dependence
  std::string badOp;           // first body op with side effects or regions

  // true if every dependence is known, constant and has all components >= 0
  // (then any rectangular tiling of the band is legal)
  bool fullyPermutable() const {
    if (analysisFailed || nonConstant || !badOp.empty())
      return false;
    for (auto &d : dists)
      for (int64_t c : d)
        if (c < 0)
          return false;
    return true;
  }
};

// Looks at every pair of accesses (at least one write) in the innermost body
// of the band, at every loop depth.
BandDeps collectBandDeps(llvm::MutableArrayRef<mlir::affine::AffineForOp> band);

std::string distString(llvm::ArrayRef<int64_t> d);

} // namespace bessel

#endif