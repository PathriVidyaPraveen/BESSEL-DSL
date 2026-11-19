// Equation-class code generation for TDSE and GPE (spec 3.5, 5.2.1).
//
// Notation (spec 3.5.3 - 3.5.6). The equation is
//     i hbar ddt(psi) = H psi,   H = c * laplacian + U,   U = V - iW (+ g rho)
// with c the kinetic coefficient, V the real potential field, W >= 0 the
// absorbing damping profile and rho the GPE density. With beta = dt / (2 hbar)
// one Crank-Nicolson step is
//     (I + i beta H) psi(n+1) = (I - i beta H) psi(n).
// ADI (spec 3.5.5) splits H = sum_a H_a, H_a = c * D2_a + U / d, and applies
//     C_a = (I + i beta H_a)^-1 (I - i beta H_a)
// for a = x, y, z (reversed on odd steps); in 1D this is plain CN.
//
// Along one grid line of axis a the left-hand matrix is tridiagonal with
//     off-diagonal  o   = i beta c / h_a^2         (same above and below)
//     diagonal      b_j = (1 - 2 o) + P_j,   P_j = i beta U_j / d
// and the right-hand side is
//     r_j = -o psi(j-1) + (1 + 2 o) psi(j) - o psi(j+1) - P_j psi(j).
// (Check against spec (3.12): o = -r with r = i hbar dt / (4 m dx^2).)
//
// Boundaries:
//   periodic  : all N points are unknowns; the matrix has corner entries o,
//               solved by the cyclic Thomas algorithm (Sherman-Morrison,
//               gamma = -b_0).
//   dirichlet : the end points are fixed at the boundary value g and removed
//               from the system; unknowns j = 1 .. N-2; the known neighbours
//               move to the right-hand side (r_1 -= o g, r_{N-2} -= o g).
//   absorbing : like dirichlet with g = 0, plus the damping -iW in U
//               (spec 3.5.1), W = strength * (depth / width)^2 in the layer.
//
// Thomas (spec 3.5.4) is factorized as
//     cp_s = o / b_s,  cp_j = o / (b_j - o cp_{j-1})          (m_j = cp_j / o)
//     forward : d'_s = r_s m_s,  d'_j = (r_j - o d'_{j-1}) m_j
//     backward: x_e = d'_e,      x_j = d'_j - cp_j x_{j+1}
// For the TDSE the matrix does not change in time, so cp (and the cyclic
// correction vector) is computed once before the time loop. For the GPE it
// depends on the frozen density and is recomputed in every Picard iteration.
//
// Every grid sweep is an affine loop nest. In a line solve the loop along the
// line carries the recurrence; the loops over the other axes (the lines)
// carry no dependence (spec 7.2).

#include "Bessel/EquationCodegen.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/IR/Matchers.h"

#include <cmath>
#include <complex>
#include <string>

using namespace mlir;
using namespace mlir::affine;

namespace bessel {
namespace {

using cd = std::complex<double>;
using PointFn = llvm::function_ref<void(OpBuilder &, Location, ArrayRef<Value>)>;
using ReduceFn =
    llvm::function_ref<Value(OpBuilder &, Location, ArrayRef<Value>, Value)>;

// ---------------------------------------------------------------------------
// Loop nests and memory access
//
// Layout (same as LowerToAffine): a field point (i0 .. i(d-1), comp) lives at
// memref[i(d-1), ..., i0, comp]. Nests put axis d-1 outermost and axis 0
// innermost; ivs[axis] is the induction variable of that axis and the affine
// maps of loads/stores have one dim per axis (dim k = ivs[k]).
// ---------------------------------------------------------------------------

void buildNest(OpBuilder &b, Location loc, ArrayRef<int64_t> lb, ArrayRef<int64_t> ub,
               int axis, SmallVectorImpl<Value> &ivs, PointFn body) {
  b.create<AffineForOp>(loc, lb[axis], ub[axis], /*step=*/1, ValueRange{},
                        [&](OpBuilder &nb, Location nl, Value iv, ValueRange) {
                          ivs[axis] = iv;
                          if (axis == 0)
                            body(nb, nl, ivs);
                          else
                            buildNest(nb, nl, lb, ub, axis - 1, ivs, body);
                          nb.create<AffineYieldOp>(nl);
                        });
}

// Loop over the box lb <= i < ub (per axis). Nothing is emitted if empty.
void forBox(OpBuilder &b, Location loc, ArrayRef<int64_t> lb, ArrayRef<int64_t> ub,
            PointFn body) {
  for (size_t k = 0; k < lb.size(); ++k)
    if (ub[k] <= lb[k])
      return;
  SmallVector<Value> ivs(lb.size());
  buildNest(b, loc, lb, ub, (int)lb.size() - 1, ivs, body);
}

Value reduceNest(OpBuilder &b, Location loc, ArrayRef<int64_t> lb, ArrayRef<int64_t> ub,
                 int axis, SmallVectorImpl<Value> &ivs, Value init, ReduceFn body) {
  auto loop = b.create<AffineForOp>(
      loc, lb[axis], ub[axis], /*step=*/1, ValueRange(init),
      [&](OpBuilder &nb, Location nl, Value iv, ValueRange iter) {
        ivs[axis] = iv;
        Value next = axis == 0 ? body(nb, nl, ivs, iter[0])
                               : reduceNest(nb, nl, lb, ub, axis - 1, ivs, iter[0], body);
        nb.create<AffineYieldOp>(nl, ValueRange(next));
      });
  return loop.getResult(0);
}

// Per-axis index expressions. idx[k] is the index of axis k as an affine
// expression of the loop dims; by default idx[k] = dim k.
SmallVector<AffineExpr, 3> pointIdx(MLIRContext *ctx, unsigned rank) {
  SmallVector<AffineExpr, 3> e;
  for (unsigned k = 0; k < rank; ++k)
    e.push_back(getAffineDimExpr(k, ctx));
  return e;
}

AffineMap accessMap(MLIRContext *ctx, ArrayRef<AffineExpr> idx, int64_t comp) {
  SmallVector<AffineExpr> res;
  for (int k = (int)idx.size() - 1; k >= 0; --k)
    res.push_back(idx[k]);
  res.push_back(getAffineConstantExpr(comp, ctx));
  return AffineMap::get(idx.size(), 0, res, ctx);
}

Value ld(OpBuilder &b, Location loc, Value mem, ArrayRef<AffineExpr> idx, int64_t comp,
         ArrayRef<Value> ivs) {
  return b.create<AffineLoadOp>(loc, mem, accessMap(b.getContext(), idx, comp), ivs)
      .getResult();
}

void st(OpBuilder &b, Location loc, Value v, Value mem, ArrayRef<AffineExpr> idx,
        int64_t comp, ArrayRef<Value> ivs) {
  b.create<AffineStoreOp>(loc, v, mem, accessMap(b.getContext(), idx, comp), ivs);
}

// memref<N(d-1) x ... x N0 x ncomp x elem>
MemRefType gridMemRef(ArrayRef<int64_t> ext, int64_t ncomp, Type elem) {
  SmallVector<int64_t> dims(ext.rbegin(), ext.rend());
  dims.push_back(ncomp);
  return MemRefType::get(dims, elem);
}

// ---------------------------------------------------------------------------
// Scalar arithmetic on f64 / complex<f64>
// ---------------------------------------------------------------------------
struct Arith {
  OpBuilder &b;
  Location loc;
  Type f64, c64;

  Arith(OpBuilder &b, Location loc)
      : b(b), loc(loc), f64(b.getF64Type()), c64(ComplexType::get(b.getF64Type())) {}

  Value r(double v) const {
    return b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(v)).getResult();
  }
  Value c(cd v) const {
    return b.create<complex::CreateOp>(loc, c64, r(v.real()), r(v.imag())).getResult();
  }
  Value cplx(Value re, Value im) const {
    return b.create<complex::CreateOp>(loc, c64, re, im).getResult();
  }
  Value add(Value x, Value y) const { return b.create<complex::AddOp>(loc, x, y).getResult(); }
  Value sub(Value x, Value y) const { return b.create<complex::SubOp>(loc, x, y).getResult(); }
  Value mul(Value x, Value y) const { return b.create<complex::MulOp>(loc, x, y).getResult(); }
  Value div(Value x, Value y) const { return b.create<complex::DivOp>(loc, x, y).getResult(); }
  Value neg(Value x) const { return b.create<complex::NegOp>(loc, x).getResult(); }
  Value re(Value z) const { return b.create<complex::ReOp>(loc, f64, z).getResult(); }
  Value im(Value z) const { return b.create<complex::ImOp>(loc, f64, z).getResult(); }

  Value fadd(Value x, Value y) const { return b.create<arith::AddFOp>(loc, x, y).getResult(); }
  Value fsub(Value x, Value y) const { return b.create<arith::SubFOp>(loc, x, y).getResult(); }
  Value fmul(Value x, Value y) const { return b.create<arith::MulFOp>(loc, x, y).getResult(); }
  // |z|^2 = re^2 + im^2
  Value norm2(Value z) const {
    Value a = re(z), bb = im(z);
    return fadd(fmul(a, a), fmul(bb, bb));
  }
  // max(x, y) via compare + select (arith.maxf was renamed across LLVM versions)
  Value fmax(Value x, Value y) const {
    Value gt = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, x, y).getResult();
    return b.create<arith::SelectOp>(loc, gt, x, y).getResult();
  }
  // max(v, 0)
  Value relu(Value v) const { return fmax(v, r(0.0)); }
};

LogicalResult fail(Operation *op, const Twine &msg) {
  op->emitError(msg);
  return failure();
}

// ---------------------------------------------------------------------------
// TDSE / GPE generator
// ---------------------------------------------------------------------------
class TimeEvolutionGen {
public:
  TimeEvolutionGen(EvolveOp op, const GridSpec &grid)
      : op(op), grid(grid), b(op), loc(op.getLoc()) {}

  LogicalResult run();

private:
  // Per-axis solver data. CP: cp of the Thomas factorization (one value per
  // grid point, shared by all components). Periodic only: Z = correction
  // vector, K = beta/gamma and Q = 1 / (1 + z_0 + K z_{N-1}) per line, F =
  // per-line, per-component Sherman-Morrison factor.
  struct AxisSolver {
    unsigned axis = 0;
    cd o;          // off-diagonal of (I + i beta H_a)
    Value CP, Z, K, Q, F;
  };

  LogicalResult readConfig();
  Value alloc(ArrayRef<int64_t> ext, int64_t ncomp, Type elem);
  SmallVector<int64_t> lineExtent(unsigned a) const;

  // [s, e] = unknowns along an axis; lines run over the unknowns of the
  // other axes.
  int64_t first(unsigned) const { return periodic ? 0 : 1; }
  int64_t last(unsigned a) const { return periodic ? shape[a] - 1 : shape[a] - 2; }
  void linesBox(unsigned a, int64_t jlo, int64_t jhi, SmallVectorImpl<int64_t> &lb,
                SmallVectorImpl<int64_t> &ub) const;
  void allBox(SmallVectorImpl<int64_t> &lb, SmallVectorImpl<int64_t> &ub) const;

  void emitCopy(Value src, Value dst, int64_t ncomp);
  void emitDamping();                      // W
  void emitPotentialFactor(Value Ugpe);    // P (Ugpe: current Picard iterate)
  void emitFactor(AxisSolver &A);          // CP (+ Z, K, Q)
  LogicalResult emitSweep(AxisSolver &A, Value X); // X <- C_a X
  LogicalResult emitSweeps(Value parityEven, Value X, bool refactor);
  Value emitMaxDiff2(Value X, Value Y);
  LogicalResult emitTDSE();
  LogicalResult emitGPE();

  // b_j = (1 - 2 o) + P_j at the point idx
  Value diagAt(Arith &A, OpBuilder &nb, Location nl, const AxisSolver &S,
               ArrayRef<AffineExpr> idx, ArrayRef<Value> ivs);

  EvolveOp op;
  const GridSpec &grid;
  OpBuilder b;
  Location loc;

  // configuration
  FieldType fty;
  SmallVector<int64_t, 3> shape;
  unsigned rank = 0;
  int64_t arity = 1;
  bool isGPE = false, periodic = false, absorbing = false;
  double hbar = 1.0, kinetic = 0.0, dt = 0.0, beta = 0.0, nonlinear = 0.0;
  double edgeValue = 0.0, picardTol = 0.0;
  int64_t nsteps = 0, picardMaxIter = 0;

  // buffers
  Value psiIn, potIn;        // bridged input field and potential (or null)
  Value S;                   // state psi(n)
  Value R;                   // right-hand side / forward-sweep scratch
  Value P;                   // i beta U / d (complex, one per point)
  Value W;                   // damping profile (absorbing only)
  Value X, Uit;              // GPE: sweep target and current Picard iterate
  SmallVector<AxisSolver, 3> solvers;
  SmallVector<Value> temps;  // freed after the time loop
};

LogicalResult TimeEvolutionGen::readConfig() {
  fty = llvm::cast<FieldType>(op.getField().getType());
  auto ce = llvm::dyn_cast<ComplexType>(fty.getElementType());
  if (!ce || !ce.getElementType().isF64())
    return fail(op, "the evolved field must have element type complex<f64>");
  shape.assign(fty.getShape().begin(), fty.getShape().end());
  rank = shape.size();
  arity = fty.getArity();
  if (rank < 1)
    return fail(op, "the evolved field needs at least one spatial axis");

  StringRef eq = op.getEquation();
  if (eq != "TDSE" && eq != "GPE")
    return fail(op, "equation must be TDSE or GPE");
  isGPE = eq == "GPE";

  DictionaryAttr st = op.getStencil();
  auto k = st.getAs<FloatAttr>("kinetic");
  if (!k || k.getValueAsDouble() == 0.0)
    return fail(op, "stencil.kinetic (the non-zero coefficient of laplacian(psi)) "
                    "is required to generate the time evolution");
  kinetic = k.getValueAsDouble();

  if (auto h = st.getAs<FloatAttr>("hbar"))
    hbar = h.getValueAsDouble();
  else if (grid.hbar)
    hbar = *grid.hbar;
  else
    return fail(op, "hbar is unknown: give stencil.hbar or the module attribute "
                    "bessel.hbar");
  if (!(hbar > 0.0) || !std::isfinite(hbar))
    return fail(op, "hbar must be positive and finite");

  dt = op.getStep().convertToDouble();
  beta = dt / (2.0 * hbar);
  double steps = (op.getTo().convertToDouble() - op.getFrom().convertToDouble()) / dt;
  nsteps = (int64_t)std::llround(steps);
  if (auto ns = st.getAs<IntegerAttr>("nsteps"))
    nsteps = ns.getInt();
  if (nsteps <= 0)
    return fail(op, "the time interval must contain at least one step");

  if (isGPE) {
    auto g = st.getAs<FloatAttr>("nonlinear");
    if (!g)
      return fail(op, "a GPE needs stencil.nonlinear (the coefficient g)");
    nonlinear = g.getValueAsDouble();
    auto tol = st.getAs<FloatAttr>("picard_tol");
    auto mi = st.getAs<IntegerAttr>("picard_max_iter");
    if (!tol || !mi)
      return fail(op, "a GPE needs stencil.picard_tol and stencil.picard_max_iter");
    picardTol = tol.getValueAsDouble();
    picardMaxIter = mi.getInt();
    if (!(picardTol > 0.0) || picardMaxIter <= 0)
      return fail(op, "picard_tol must be positive and picard_max_iter at least 1");
  }

  if (grid.step.size() != rank || grid.lo.size() != rank)
    return fail(op, "module attributes bessel.lo and bessel.step need one entry "
                    "per axis of the evolved field");

  switch (grid.boundary.kind) {
  case BoundarySpec::Periodic:
    periodic = true;
    break;
  case BoundarySpec::Dirichlet:
    edgeValue = grid.boundary.value;
    break;
  case BoundarySpec::Absorbing:
    absorbing = true;
    edgeValue = 0.0;
    if (!(grid.boundary.width > 0.0) || !(grid.boundary.strength > 0.0))
      return fail(op, "absorbing boundary needs positive width and strength");
    break;
  case BoundarySpec::None:
    return fail(op, "the evolved field has no boundary condition (expected a "
                    "bessel.periodic / bessel.dirichlet / bessel.absorbing op)");
  }

  for (unsigned a = 0; a < rank; ++a) {
    if (periodic && shape[a] < 3)
      return fail(op, "a periodic axis needs at least 3 grid points");
    if (!periodic && shape[a] < 3)
      return fail(op, "a non-periodic axis needs at least 3 grid points (one unknown "
                      "between the two boundary points)");
    double h = grid.step[a];
    if (!(h > 0.0) || !std::isfinite(h))
      return fail(op, "grid spacing must be positive and finite");
    AxisSolver S;
    S.axis = a;
    S.o = cd(0.0, beta * kinetic / (h * h));
    solvers.push_back(S);
  }
  return success();
}

Value TimeEvolutionGen::alloc(ArrayRef<int64_t> ext, int64_t ncomp, Type elem) {
  Value m = b.create<memref::AllocOp>(loc, gridMemRef(ext, ncomp, elem)).getResult();
  temps.push_back(m);
  return m;
}

SmallVector<int64_t> TimeEvolutionGen::lineExtent(unsigned a) const {
  SmallVector<int64_t> ext(shape.begin(), shape.end());
  ext[a] = 1;
  return ext;
}

void TimeEvolutionGen::linesBox(unsigned a, int64_t jlo, int64_t jhi,
                                SmallVectorImpl<int64_t> &lb,
                                SmallVectorImpl<int64_t> &ub) const {
  lb.clear();
  ub.clear();
  for (unsigned k = 0; k < rank; ++k) {
    if (k == a) {
      lb.push_back(jlo);
      ub.push_back(jhi);
    } else {
      lb.push_back(first(k));
      ub.push_back(last(k) + 1);
    }
  }
}

void TimeEvolutionGen::allBox(SmallVectorImpl<int64_t> &lb,
                              SmallVectorImpl<int64_t> &ub) const {
  lb.assign(rank, 0);
  ub.assign(shape.begin(), shape.end());
}

void TimeEvolutionGen::emitCopy(Value src, Value dst, int64_t ncomp) {
  SmallVector<int64_t> lb, ub;
  allBox(lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    auto idx = pointIdx(nb.getContext(), rank);
    for (int64_t c = 0; c < ncomp; ++c)
      st(nb, nl, ld(nb, nl, src, idx, c, ivs), dst, idx, c, ivs);
  });
}

// W(x) = strength / width^2 * sum_a [ max(lo_a + width - x_a, 0)^2
//                                     + max(x_a - (hi_a - width), 0)^2 ]
// (the same profile as the absorbing term of LowerToAffine).
void TimeEvolutionGen::emitDamping() {
  SmallVector<int64_t> lb, ub;
  allBox(lb, ub);
  W = alloc(shape, 1, b.getF64Type());
  double width = grid.boundary.width, strength = grid.boundary.strength;
  double coef = strength / (width * width);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    Value w;
    for (unsigned a = 0; a < rank; ++a) {
      double lo = grid.lo[a], h = grid.step[a];
      double hi = lo + (double)(shape[a] - 1) * h;
      Value i64 = nb.create<arith::IndexCastOp>(nl, nb.getI64Type(), ivs[a]).getResult();
      Value fi = nb.create<arith::SIToFPOp>(nl, nb.getF64Type(), i64).getResult();
      Value x = A.fadd(A.fmul(fi, A.r(h)), A.r(lo));
      Value dLow = A.relu(A.fsub(A.r(lo + width), x));
      Value dHigh = A.relu(A.fsub(x, A.r(hi - width)));
      Value wa = A.fmul(A.fadd(A.fmul(dLow, dLow), A.fmul(dHigh, dHigh)), A.r(coef));
      w = w ? A.fadd(w, wa) : wa;
    }
    st(nb, nl, w, W, pointIdx(nb.getContext(), rank), 0, ivs);
  });
}

// P = i beta U / d with U = V - iW (+ g rho):
//     P = (beta W / d) + i (beta (V + g rho) / d)
// GPE: rho = (|u(k)|^2 + |psi(n)|^2) / 2, summed over components (spec 3.17).
void TimeEvolutionGen::emitPotentialFactor(Value Ugpe) {
  SmallVector<int64_t> lb, ub;
  allBox(lb, ub);
  double sc = beta / (double)rank;
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(nb.getContext(), rank);
    Value v = potIn ? ld(nb, nl, potIn, idx, 0, ivs) : A.r(0.0);
    if (Ugpe) {
      Value rho;
      for (int64_t c = 0; c < arity; ++c) {
        Value t = A.fadd(A.norm2(ld(nb, nl, Ugpe, idx, c, ivs)),
                         A.norm2(ld(nb, nl, S, idx, c, ivs)));
        rho = rho ? A.fadd(rho, t) : t;
      }
      v = A.fadd(v, A.fmul(A.r(0.5 * nonlinear), rho));
    }
    Value imPart = A.fmul(v, A.r(sc));
    Value rePart = W ? A.fmul(ld(nb, nl, W, idx, 0, ivs), A.r(sc)) : A.r(0.0);
    st(nb, nl, A.cplx(rePart, imPart), P, idx, 0, ivs);
  });
}

Value TimeEvolutionGen::diagAt(Arith &A, OpBuilder &nb, Location nl,
                               const AxisSolver &Sv, ArrayRef<AffineExpr> idx,
                               ArrayRef<Value> ivs) {
  return A.add(A.c(cd(1.0, 0.0) - 2.0 * Sv.o), ld(nb, nl, P, idx, 0, ivs));
}

// Thomas factorization of (I + i beta H_a) along every line of axis a.
void TimeEvolutionGen::emitFactor(AxisSolver &Sv) {
  unsigned a = Sv.axis;
  int64_t s = first(a), e = last(a), N = shape[a];
  MLIRContext *ctx = b.getContext();
  SmallVector<int64_t> lb, ub;
  cd o = Sv.o;
  cd invO = 1.0 / o;

  if (!periodic) {
    // cp_s = o / b_s
    linesBox(a, s, s + 1, lb, ub);
    forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
      Arith A(nb, nl);
      auto idx = pointIdx(ctx, rank);
      st(nb, nl, A.div(A.c(o), diagAt(A, nb, nl, Sv, idx, ivs)), Sv.CP, idx, 0, ivs);
    });
    // cp_j = o / (b_j - o cp_{j-1}),  j = s+1 .. e   (recurrence along axis a)
    linesBox(a, s + 1, e + 1, lb, ub);
    forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
      Arith A(nb, nl);
      auto idx = pointIdx(ctx, rank);
      auto prev = idx;
      prev[a] = prev[a] - 1;
      Value den = A.sub(diagAt(A, nb, nl, Sv, idx, ivs),
                        A.mul(A.c(o), ld(nb, nl, Sv.CP, prev, 0, ivs)));
      st(nb, nl, A.div(A.c(o), den), Sv.CP, idx, 0, ivs);
    });
    return;
  }

  // Periodic: cyclic tridiagonal with corners A[0][N-1] = A[N-1][0] = o.
  // Sherman-Morrison (gamma = -b_0): modified matrix T with
  //   bb_0 = b_0 - gamma = 2 b_0,  bb_{N-1} = b_{N-1} - o*o/gamma
  // u = (gamma, 0, ..., 0, o)^T,  T z = u,  K = o / gamma,
  // Q = 1 / (1 + z_0 + K z_{N-1}).
  auto at0 = [&](SmallVector<AffineExpr, 3> idx) {
    idx[a] = getAffineConstantExpr(0, ctx);
    return idx;
  };
  auto atLast = [&](SmallVector<AffineExpr, 3> idx) {
    idx[a] = getAffineConstantExpr(N - 1, ctx);
    return idx;
  };

  // j = 0
  linesBox(a, 0, 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    Value b0 = diagAt(A, nb, nl, Sv, idx, ivs);
    st(nb, nl, A.div(A.c(o), A.mul(A.c(cd(2.0, 0.0)), b0)), Sv.CP, idx, 0, ivs);
  });
  // j = 1 .. N-2
  linesBox(a, 1, N - 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    auto prev = idx;
    prev[a] = prev[a] - 1;
    Value den = A.sub(diagAt(A, nb, nl, Sv, idx, ivs),
                      A.mul(A.c(o), ld(nb, nl, Sv.CP, prev, 0, ivs)));
    st(nb, nl, A.div(A.c(o), den), Sv.CP, idx, 0, ivs);
  });
  // j = N-1: bb = b_{N-1} - o*o/gamma = b_{N-1} + o*o/b_0
  linesBox(a, N - 1, N, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    auto prev = idx;
    prev[a] = prev[a] - 1;
    Value b0 = diagAt(A, nb, nl, Sv, at0(idx), ivs);
    Value bb = A.add(diagAt(A, nb, nl, Sv, idx, ivs), A.div(A.c(o * o), b0));
    Value den = A.sub(bb, A.mul(A.c(o), ld(nb, nl, Sv.CP, prev, 0, ivs)));
    st(nb, nl, A.div(A.c(o), den), Sv.CP, idx, 0, ivs);
  });

  // T z = u, forward (stored in Z):  zd_0 = gamma m_0,
  // zd_j = (u_j - o zd_{j-1}) m_j  with u_j = 0 (0 < j < N-1), u_{N-1} = o.
  linesBox(a, 0, 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    Value gamma = A.neg(diagAt(A, nb, nl, Sv, idx, ivs));
    Value m = A.mul(ld(nb, nl, Sv.CP, idx, 0, ivs), A.c(invO));
    st(nb, nl, A.mul(gamma, m), Sv.Z, idx, 0, ivs);
  });
  for (int part = 0; part < 2; ++part) { // part 0: j = 1..N-2, part 1: j = N-1
    if (part == 0)
      linesBox(a, 1, N - 1, lb, ub);
    else
      linesBox(a, N - 1, N, lb, ub);
    forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
      Arith A(nb, nl);
      auto idx = pointIdx(ctx, rank);
      auto prev = idx;
      prev[a] = prev[a] - 1;
      Value m = A.mul(ld(nb, nl, Sv.CP, idx, 0, ivs), A.c(invO));
      Value t = A.neg(A.mul(A.c(o), ld(nb, nl, Sv.Z, prev, 0, ivs)));
      if (part == 1)
        t = A.add(A.c(o), t);
      st(nb, nl, A.mul(t, m), Sv.Z, idx, 0, ivs);
    });
  }
  // backward: z_j = zd_j - cp_j z_{j+1},  j = N-2 down to 0
  linesBox(a, 0, N - 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    idx[a] = getAffineConstantExpr(N - 2, ctx) - getAffineDimExpr(a, ctx);
    auto next = idx;
    next[a] = next[a] + 1;
    Value z = A.sub(ld(nb, nl, Sv.Z, idx, 0, ivs),
                    A.mul(ld(nb, nl, Sv.CP, idx, 0, ivs), ld(nb, nl, Sv.Z, next, 0, ivs)));
    st(nb, nl, z, Sv.Z, idx, 0, ivs);
  });
  // per line: K = o / gamma = -o / b_0,  Q = 1 / (1 + z_0 + K z_{N-1})
  linesBox(a, 0, 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank); // idx[a] = dim a, which is always 0 here
    auto lineIdx = at0(idx);
    Value K = A.div(A.c(o), A.neg(diagAt(A, nb, nl, Sv, lineIdx, ivs)));
    Value den = A.add(A.add(A.c(cd(1.0, 0.0)), ld(nb, nl, Sv.Z, lineIdx, 0, ivs)),
                      A.mul(K, ld(nb, nl, Sv.Z, atLast(idx), 0, ivs)));
    st(nb, nl, K, Sv.K, lineIdx, 0, ivs);
    st(nb, nl, A.div(A.c(cd(1.0, 0.0)), den), Sv.Q, lineIdx, 0, ivs);
  });
}

// X <- (I + i beta H_a)^-1 (I - i beta H_a) X  along every line of axis a.
LogicalResult TimeEvolutionGen::emitSweep(AxisSolver &Sv, Value X) {
  unsigned a = Sv.axis;
  int64_t s = first(a), e = last(a), N = shape[a];
  MLIRContext *ctx = b.getContext();
  SmallVector<int64_t> lb, ub;
  cd o = Sv.o;
  cd invO = 1.0 / o;

  // 1. R = (I - i beta c D2_a) X   via the shared stencil lowering
  //    (weights only on axis a; periodic wrap / boundary ghosts by GridSpec).
  {
    llvm::DenseMap<Value, Value> unusedFieldMap;
    AffineEmitter em(b, loc, grid, unusedFieldMap);
    using AW = AffineEmitter::AxisWeights;
    SmallVector<AW> w(rank, AW{cd(0, 0), cd(0, 0), cd(0, 0)});
    w[a] = AW{-o, cd(1.0, 0.0) + 2.0 * o, -o};
    if (failed(em.stencilInto(X, R, fty, w)))
      return failure();
  }
  // 2. R -= P X   (the potential part of (I - i beta H_a))
  allBox(lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    Value p = ld(nb, nl, P, idx, 0, ivs);
    for (int64_t c = 0; c < arity; ++c) {
      Value r = A.sub(ld(nb, nl, R, idx, c, ivs), A.mul(p, ld(nb, nl, X, idx, c, ivs)));
      st(nb, nl, r, R, idx, c, ivs);
    }
  });
  // 3. Known boundary neighbours move to the right-hand side: r -= o g
  //    (row s has the fixed point s-1, row e the fixed point e+1; with a
  //    single unknown, s == e, both apply to the same row).
  if (!periodic && edgeValue != 0.0) {
    for (int64_t j : {s, e}) {
      linesBox(a, j, j + 1, lb, ub);
      forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
        Arith A(nb, nl);
        auto idx = pointIdx(ctx, rank);
        Value k = A.c(o * edgeValue);
        for (int64_t c = 0; c < arity; ++c)
          st(nb, nl, A.sub(ld(nb, nl, R, idx, c, ivs), k), R, idx, c, ivs);
      });
    }
  }
  // 4. Forward sweep (in place in R): d'_s = r_s m_s, d'_j = (r_j - o d'_{j-1}) m_j
  linesBox(a, s, s + 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    Value m = A.mul(ld(nb, nl, Sv.CP, idx, 0, ivs), A.c(invO));
    for (int64_t c = 0; c < arity; ++c)
      st(nb, nl, A.mul(ld(nb, nl, R, idx, c, ivs), m), R, idx, c, ivs);
  });
  linesBox(a, s + 1, e + 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    auto prev = idx;
    prev[a] = prev[a] - 1;
    Value m = A.mul(ld(nb, nl, Sv.CP, idx, 0, ivs), A.c(invO));
    for (int64_t c = 0; c < arity; ++c) {
      Value t = A.sub(ld(nb, nl, R, idx, c, ivs),
                      A.mul(A.c(o), ld(nb, nl, R, prev, c, ivs)));
      st(nb, nl, A.mul(t, m), R, idx, c, ivs);
    }
  });
  // 5. Back substitution into X: x_e = d'_e, x_j = d'_j - cp_j x_{j+1}
  linesBox(a, e, e + 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    auto idx = pointIdx(ctx, rank);
    for (int64_t c = 0; c < arity; ++c)
      st(nb, nl, ld(nb, nl, R, idx, c, ivs), X, idx, c, ivs);
  });
  // loop k = 0 .. e-s-1 visits j = e-1-k (descending)
  linesBox(a, 0, e - s, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    idx[a] = getAffineConstantExpr(e - 1, ctx) - getAffineDimExpr(a, ctx);
    auto next = idx;
    next[a] = next[a] + 1;
    Value cp = ld(nb, nl, Sv.CP, idx, 0, ivs);
    for (int64_t c = 0; c < arity; ++c) {
      Value x = A.sub(ld(nb, nl, R, idx, c, ivs), A.mul(cp, ld(nb, nl, X, next, c, ivs)));
      st(nb, nl, x, X, idx, c, ivs);
    }
  });
  if (!periodic)
    return success();

  // 6. Sherman-Morrison correction: x <- y - F z,
  //    F = (y_0 + K y_{N-1}) Q   per line and component.
  linesBox(a, 0, 1, lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    auto i0 = idx, iN = idx;
    i0[a] = getAffineConstantExpr(0, ctx);
    iN[a] = getAffineConstantExpr(N - 1, ctx);
    Value K = ld(nb, nl, Sv.K, i0, 0, ivs);
    Value Q = ld(nb, nl, Sv.Q, i0, 0, ivs);
    for (int64_t c = 0; c < arity; ++c) {
      Value f = A.mul(A.add(ld(nb, nl, X, i0, c, ivs), A.mul(K, ld(nb, nl, X, iN, c, ivs))), Q);
      st(nb, nl, f, Sv.F, i0, c, ivs);
    }
  });
  allBox(lb, ub);
  forBox(b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith A(nb, nl);
    auto idx = pointIdx(ctx, rank);
    auto line = idx;
    line[a] = getAffineConstantExpr(0, ctx);
    Value z = ld(nb, nl, Sv.Z, idx, 0, ivs);
    for (int64_t c = 0; c < arity; ++c) {
      Value x = A.sub(ld(nb, nl, X, idx, c, ivs), A.mul(ld(nb, nl, Sv.F, line, c, ivs), z));
      st(nb, nl, x, X, idx, c, ivs);
    }
  });
  return success();
}

// One ADI step on X: axes 0,1,..,d-1 when parityEven is true, else d-1,..,0
// (spec 3.5.5). refactor: recompute the Thomas factors first (GPE).
LogicalResult TimeEvolutionGen::emitSweeps(Value parityEven, Value X, bool refactor) {
  auto emitOrder = [&](bool forward) -> LogicalResult {
    for (unsigned k = 0; k < rank; ++k) {
      AxisSolver &Sv = solvers[forward ? k : rank - 1 - k];
      if (refactor)
        emitFactor(Sv);
      if (failed(emitSweep(Sv, X)))
        return failure();
    }
    return success();
  };
  if (rank == 1)
    return emitOrder(true);

  auto ifOp = b.create<scf::IfOp>(loc, parityEven, /*withElseRegion=*/true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(ifOp.thenBlock()->getTerminator());
  if (failed(emitOrder(true)))
    return failure();
  b.setInsertionPoint(ifOp.elseBlock()->getTerminator());
  return emitOrder(false);
}

// max over grid and components of |X - Y|^2
Value TimeEvolutionGen::emitMaxDiff2(Value Xv, Value Yv) {
  SmallVector<int64_t> lb, ub;
  allBox(lb, ub);
  SmallVector<Value> ivs(rank);
  Value init = b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(0.0)).getResult();
  return reduceNest(b, loc, lb, ub, (int)rank - 1, ivs, init,
                    [&](OpBuilder &nb, Location nl, ArrayRef<Value> pivs, Value acc) {
                      Arith A(nb, nl);
                      auto idx = pointIdx(nb.getContext(), rank);
                      for (int64_t c = 0; c < arity; ++c)
                        acc = A.fmax(acc, A.norm2(A.sub(ld(nb, nl, Xv, idx, c, pivs),
                                                        ld(nb, nl, Yv, idx, c, pivs))));
                      return acc;
                    });
}

Value parityIsEven(OpBuilder &b, Location loc, Value n) {
  Value two = b.create<arith::ConstantIndexOp>(loc, 2).getResult();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0).getResult();
  Value r = b.create<arith::RemUIOp>(loc, n, two).getResult();
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, r, zero).getResult();
}

// TDSE: the matrices are constant in time -> factorize once.
LogicalResult TimeEvolutionGen::emitTDSE() {
  emitPotentialFactor(Value());
  for (AxisSolver &Sv : solvers)
    emitFactor(Sv);

  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0).getResult();
  Value cN = b.create<arith::ConstantIndexOp>(loc, nsteps).getResult();
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1).getResult();
  auto loop = b.create<scf::ForOp>(loc, c0, cN, c1);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(loop.getBody()->getTerminator());
  Value even = rank > 1 ? parityIsEven(b, loc, loop.getInductionVar()) : Value();
  return emitSweeps(even, S, /*refactor=*/false);
}

// GPE: per time step, Picard iteration (spec 3.5.6):
//   u(0) = psi(n)
//   repeat: rho = (|u(k)|^2 + |psi(n)|^2) / 2;  u(k+1) = CN/ADI step of psi(n)
//           with potential V + g rho;  stop when max |u(k+1) - u(k)| < tol or
//           after picard_max_iter iterations.
//   psi(n+1) = u(k+1)
LogicalResult TimeEvolutionGen::emitGPE() {
  X = alloc(shape, arity, fty.getElementType());
  Uit = alloc(shape, arity, fty.getElementType());

  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0).getResult();
  Value cN = b.create<arith::ConstantIndexOp>(loc, nsteps).getResult();
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1).getResult();
  auto loop = b.create<scf::ForOp>(loc, c0, cN, c1);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(loop.getBody()->getTerminator());

  Value even = rank > 1 ? parityIsEven(b, loc, loop.getInductionVar()) : Value();
  emitCopy(S, Uit, arity); // u(0) = psi(n)

  Type idxTy = b.getIndexType(), i1 = b.getI1Type(), f64 = b.getF64Type();
  Value start = b.create<arith::ConstantIndexOp>(loc, 0).getResult();
  Value goOn = b.create<arith::ConstantOp>(loc, b.getBoolAttr(true)).getResult();
  Value zeroD = b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(0.0)).getResult();
  double tol2 = picardTol * picardTol;
  bool ok = true;

  // carries (k, continue, last max |u(k+1) - u(k)|^2)
  auto picard = b.create<scf::WhileOp>(
      loc, TypeRange{idxTy, i1, f64}, ValueRange{start, goOn, zeroD},
      [&](OpBuilder &nb, Location nl, ValueRange args) {
        nb.create<scf::ConditionOp>(nl, args[1], args);
      },
      [&](OpBuilder &nb, Location nl, ValueRange args) {
        OpBuilder::InsertionGuard g2(b);
        b.setInsertionPoint(nb.getInsertionBlock(), nb.getInsertionPoint());
        emitPotentialFactor(Uit);   // frozen density from u(k) and psi(n)
        emitCopy(S, X, arity);      // the step starts from psi(n)
        if (failed(emitSweeps(even, X, /*refactor=*/true)))
          ok = false;
        Value d2 = emitMaxDiff2(X, Uit);
        emitCopy(X, Uit, arity);    // u(k+1)
        Value k1 = b.create<arith::AddIOp>(loc, args[0],
                                           b.create<arith::ConstantIndexOp>(loc, 1))
                       .getResult();
        // unordered: a NaN residual (a diverging iteration) is not converged
        Value notConverged =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UGE, d2,
                                    b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(tol2)))
                .getResult();
        Value more = b.create<arith::CmpIOp>(
                          loc, arith::CmpIPredicate::ult, k1,
                          b.create<arith::ConstantIndexOp>(loc, picardMaxIter))
                         .getResult();
        Value cont = b.create<arith::AndIOp>(loc, notConverged, more).getResult();
        b.create<scf::YieldOp>(loc, ValueRange{k1, cont, d2});
      });
  if (!ok)
    return failure();

  // The iteration limit was reached before the tolerance: tell the user
  // (once, from the runtime) instead of continuing silently.
  {
    Value lastD2 = picard.getResult(2);
    Value failedConv =
        b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UGE, lastD2,
                                b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(tol2)))
            .getResult();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    FunctionType warnTy = b.getFunctionType({b.getI64Type(), f64}, TypeRange{});
    func::FuncOp warn = module.lookupSymbol<func::FuncOp>("bessel_picard_not_converged");
    if (!warn) {
      OpBuilder mb(module.getContext());
      mb.setInsertionPointToStart(module.getBody());
      warn = mb.create<func::FuncOp>(module.getLoc(), "bessel_picard_not_converged", warnTy);
      warn.setPrivate();
    }
    auto ifOp = b.create<scf::IfOp>(loc, failedConv, /*withElse=*/false);
    OpBuilder::InsertionGuard g3(b);
    b.setInsertionPointToStart(&ifOp.getThenRegion().front());
    Value step = b.create<arith::IndexCastOp>(loc, b.getI64Type(), loop.getInductionVar()).getResult();
    b.create<func::CallOp>(loc, warn, ValueRange{step, lastD2}); // squared residual
  }
  emitCopy(Uit, S, arity); // psi(n+1) = u(k+1)
  return success();
}

LogicalResult TimeEvolutionGen::run() {
  if (failed(readConfig()))
    return failure();

  Type c64 = fty.getElementType();
  b.setInsertionPoint(op);

  // Bridge the input field (and potential) to their memrefs.
  MemRefType fieldMem = fieldToMemRef(fty);
  psiIn = b.create<UnrealizedConversionCastOp>(loc, TypeRange{fieldMem},
                                               ValueRange{op.getField()})
              .getResult(0);
  if (Value pot = op.getPotential()) {
    auto pty = llvm::cast<FieldType>(pot.getType());
    potIn = b.create<UnrealizedConversionCastOp>(loc, TypeRange{fieldToMemRef(pty)},
                                                 ValueRange{pot})
                .getResult(0);
  }

  // State psi(n): a private copy, so the input field is never modified.
  S = b.create<memref::AllocOp>(loc, fieldMem).getResult();
  emitCopy(psiIn, S, arity);
  if (!periodic) { // the end points hold the boundary value for all time
    llvm::DenseMap<Value, Value> unusedFieldMap;
    AffineEmitter em(b, loc, grid, unusedFieldMap);
    if (failed(em.clampBoundary(S, fty, edgeValue)))
      return failure();
  }

  R = alloc(shape, arity, c64);
  P = alloc(shape, 1, c64);
  if (absorbing)
    emitDamping();
  for (AxisSolver &Sv : solvers) {
    Sv.CP = alloc(shape, 1, c64);
    if (periodic) {
      SmallVector<int64_t> le = lineExtent(Sv.axis);
      Sv.Z = alloc(shape, 1, c64);
      Sv.K = alloc(le, 1, c64);
      Sv.Q = alloc(le, 1, c64);
      Sv.F = alloc(le, arity, c64);
    }
  }

  if (failed(isGPE ? emitGPE() : emitTDSE()))
    return failure();

  for (Value t : temps)
    b.create<memref::DeallocOp>(loc, t);

  // Bridge the final state back to a field and replace the evolve op.
  Value result =
      b.create<UnrealizedConversionCastOp>(loc, TypeRange{fty}, ValueRange{S}).getResult(0);
  op.getResult().replaceAllUsesWith(result);
  op.erase();
  return success();
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------
struct EquationCodegenPass
    : public PassWrapper<EquationCodegenPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EquationCodegenPass)

  StringRef getArgument() const final { return "bessel-equation-codegen"; }
  StringRef getDescription() const final {
    return "Equation-class code generation: expand bessel.evolve (TDSE / GPE) "
           "into a Crank-Nicolson time loop (Thomas / cyclic Thomas / ADI, "
           "Picard for the GPE); bessel.eigensolve (TISE) is dispatched to "
           "the TISE path";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AffineDialect, arith::ArithDialect, complex::ComplexDialect,
                    func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    GridSpec grid = readGridSpec(module);

    SmallVector<EvolveOp> evolves;
    SmallVector<EigensolveOp> eigens;
    module.walk([&](Operation *op) {
      if (auto e = llvm::dyn_cast<EvolveOp>(op))
        evolves.push_back(e);
      else if (auto s = llvm::dyn_cast<EigensolveOp>(op))
        eigens.push_back(s);
    });
    for (EvolveOp e : evolves)
      if (failed(generateTimeEvolution(e, grid)))
        return signalPassFailure();
    for (EigensolveOp s : eigens)
      if (failed(generateEigensolve(s, grid)))
        return signalPassFailure();
  }
};

} // namespace

LogicalResult generateTimeEvolution(EvolveOp op, const GridSpec &grid) {
  TimeEvolutionGen gen(op, grid);
  return gen.run();
}

namespace {

struct TiseParts {
  double kinetic = 0.0;                             // c
  SmallVector<std::pair<Value, double>, 2> pots;    // (V field, factor)
};

bool realConstant(Value v, double &out) {
  Attribute a;
  if (!matchPattern(v, m_Constant(&a)))
    return false;
  if (auto f = llvm::dyn_cast<FloatAttr>(a)) {
    out = f.getValueAsDouble();
    return true;
  }
  if (auto i = llvm::dyn_cast<IntegerAttr>(a)) {
    out = (double)i.getInt();
    return true;
  }
  return false;
}

// Walk the operator tree. factor is the product of the constant factors
// (and minus signs) above this node.
LogicalResult collectTise(Operation *where, Value opv, double factor, double hbar,
                          TiseParts &out) {
  Operation *def = opv.getDefiningOp();
  if (!def)
    return fail(where, "TISE: the Hamiltonian must be built from bessel operator ops");

  if (auto k = llvm::dyn_cast<KineticOp>(def)) {
    double m = 0.0;
    if (!realConstant(k.getMass(), m) || !(m > 0.0))
      return fail(where, "TISE: kinetic mass must be a positive compile-time constant");
    out.kinetic += factor * (-(hbar * hbar) / (2.0 * m));
    return success();
  }
  if (auto p = llvm::dyn_cast<PotentialOp>(def)) {
    out.pots.push_back({p.getPotential(), factor});
    return success();
  }
  if (auto a = llvm::dyn_cast<AddOperatorOp>(def)) {
    if (failed(collectTise(where, a.getA(), factor, hbar, out)))
      return failure();
    return collectTise(where, a.getB(), factor, hbar, out);
  }
  if (auto s = llvm::dyn_cast<SubOperatorOp>(def)) {
    if (failed(collectTise(where, s.getA(), factor, hbar, out)))
      return failure();
    return collectTise(where, s.getB(), -factor, hbar, out);
  }
  if (auto sl = llvm::dyn_cast<ScaleLeftOp>(def)) {
    double s = 0.0;
    if (!realConstant(sl.getScalar(), s))
      return fail(where, "TISE: an operator may only be scaled by a real constant");
    return collectTise(where, sl.getOp(), factor * s, hbar, out);
  }
  if (auto sr = llvm::dyn_cast<ScaleRightOp>(def)) {
    double s = 0.0;
    if (!realConstant(sr.getScalar(), s))
      return fail(where, "TISE: an operator may only be scaled by a real constant");
    return collectTise(where, sr.getOp(), factor * s, hbar, out);
  }
  return fail(where, "TISE: the Hamiltonian may only contain kinetic, potential, "
                     "+, - and real constant factors (found " +
                         def->getName().getStringRef() + ")");
}

func::FuncOp getOrInsertRuntimeFunc(ModuleOp module, StringRef name, FunctionType type) {
  if (auto f = module.lookupSymbol<func::FuncOp>(name))
    return f;
  OpBuilder b(module.getContext());
  b.setInsertionPointToStart(module.getBody());
  auto f = b.create<func::FuncOp>(module.getLoc(), name, type);
  f.setPrivate();
  return f;
}

} // namespace

LogicalResult generateEigensolve(EigensolveOp op, const GridSpec &grid) {
  Location loc = op.getLoc();
  auto fty = llvm::cast<FieldType>(op.getField().getType());
  Type elem = fty.getElementType();
  bool isComplex = llvm::isa<ComplexType>(elem);
  SmallVector<int64_t, 3> shape(fty.getShape().begin(), fty.getShape().end());
  unsigned rank = shape.size();

  // ---- checks ----
  if (op.getEquation() != "TISE")
    return fail(op, "bessel.eigensolve: equation must be TISE");
  if (fty.getArity() != 1)
    return fail(op, "TISE: the field must have one component (spinor TISE is "
                    "not supported)");
  if (rank < 1 || rank > 3)
    return fail(op, "TISE: the field needs 1 to 3 axes");
  if (!op.getEigenvalue().getType().isF64())
    return fail(op, "TISE: the eigenvalue must be f64");
  if (grid.step.size() != rank)
    return fail(op, "TISE: module attribute bessel.step needs one entry per axis");
  for (unsigned a = 0; a < rank; ++a) {
    if (shape[a] < 3)
      return fail(op, "TISE: every axis needs at least 3 grid points");
    if (!(grid.step[a] > 0.0) || !std::isfinite(grid.step[a]))
      return fail(op, "TISE: grid spacing must be positive and finite");
  }

  int64_t bndKind = 0; // same numbers as bessel_frontend.h: 1 periodic, 2 dirichlet
  switch (grid.boundary.kind) {
  case BoundarySpec::Periodic:
    bndKind = 1;
    break;
  case BoundarySpec::Dirichlet:
    if (grid.boundary.value != 0.0)
      return fail(op, "TISE: a dirichlet boundary must have value 0");
    bndKind = 2;
    break;
  case BoundarySpec::Absorbing:
    return fail(op, "TISE: an absorbing boundary makes H non-Hermitian and is "
                    "not allowed");
  case BoundarySpec::None:
    return fail(op, "TISE: the field has no boundary condition (expected "
                    "bessel.periodic or bessel.dirichlet)");
  }

  double hbar = 0.0;
  if (auto h = op.getStencil().getAs<FloatAttr>("hbar"))
    hbar = h.getValueAsDouble();
  else if (grid.hbar)
    hbar = *grid.hbar;
  else
    return fail(op, "TISE: hbar is unknown (give stencil.hbar or the module "
                    "attribute bessel.hbar)");

  TiseParts parts;
  if (failed(collectTise(op, op.getOp(), 1.0, hbar, parts)))
    return failure();
  if (!(parts.kinetic < 0.0))
    return fail(op, "TISE: the kinetic coefficient must be negative "
                    "(H = -hbar^2/2m laplacian + V); otherwise H has no lowest "
                    "eigenvalue");
  for (auto &pv : parts.pots) {
    auto pty = llvm::cast<FieldType>(pv.first.getType());
    if (!pty.getElementType().isF64() || pty.getArity() != 1 ||
        pty.getShape() != fty.getShape())
      return fail(op, "TISE: a potential must be a real one-component field on "
                      "the same grid as the eigenstate");
  }

  // ---- code ----
  OpBuilder b(op);
  Arith A(b, loc);
  MLIRContext *ctx = b.getContext();
  Type f64 = b.getF64Type();
  SmallVector<int64_t> lb(rank, 0);
  SmallVector<AffineExpr, 3> idx = pointIdx(ctx, rank);

  // V = sum of factor * potential field (zero if there is no potential)
  Value V = b.create<memref::AllocOp>(loc, gridMemRef(shape, 1, f64)).getResult();
  forBox(b, loc, lb, shape, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Arith NA(nb, nl);
    st(nb, nl, NA.r(0.0), V, idx, 0, ivs);
  });
  for (auto &pv : parts.pots) {
    auto pty = llvm::cast<FieldType>(pv.first.getType());
    Value pm = b.create<UnrealizedConversionCastOp>(loc, TypeRange{fieldToMemRef(pty)},
                                                    ValueRange{pv.first})
                   .getResult(0);
    double f = pv.second;
    forBox(b, loc, lb, shape, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
      Arith NA(nb, nl);
      Value term = NA.fmul(NA.r(f), ld(nb, nl, pm, idx, 0, ivs));
      st(nb, nl, NA.fadd(ld(nb, nl, V, idx, 0, ivs), term), V, idx, 0, ivs);
    });
  }

  // S = the eigenstate (filled by the runtime, including the boundary points)
  MemRefType sty = fieldToMemRef(fty);
  Value S = b.create<memref::AllocOp>(loc, sty).getResult();

  // grid steps, axis a at index a (declared order)
  Value H = b.create<memref::AllocaOp>(loc, MemRefType::get({(int64_t)rank}, f64))
                .getResult();
  for (unsigned a = 0; a < rank; ++a) {
    Value i = b.create<arith::ConstantIndexOp>(loc, a).getResult();
    b.create<memref::StoreOp>(loc, A.r(grid.step[a]), H, ValueRange{i});
  }

  // unranked memref ABI, like the other runtime calls
  Type uF64 = UnrankedMemRefType::get(f64, Attribute{});
  Type uElem = UnrankedMemRefType::get(elem, Attribute{});
  Value uV = b.create<memref::CastOp>(loc, uF64, V).getResult();
  Value uS = b.create<memref::CastOp>(loc, uElem, S).getResult();
  Value uH = b.create<memref::CastOp>(loc, uF64, H).getResult();

  Type i64 = b.getI64Type();
  SmallVector<Type> ins = {uF64, uElem, uF64, f64, i64, i64};
  FunctionType fnTy = b.getFunctionType(ins, TypeRange{f64});
  ModuleOp module = op->getParentOfType<ModuleOp>();
  func::FuncOp fn = getOrInsertRuntimeFunc(module, "bessel_tise_lowest_mr", fnTy);
  if (fn.getFunctionType() != fnTy)
    return fail(op, "TISE: @bessel_tise_lowest_mr is already declared with another "
                    "type (only one TISE per program is supported)");

  Value cKin = A.r(parts.kinetic);
  Value cBnd = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(bndKind)).getResult();
  Value cCpx =
      b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(isComplex ? 1 : 0)).getResult();
  Value e0 = b.create<func::CallOp>(loc, fn, ValueRange{uV, uS, uH, cKin, cBnd, cCpx})
                 .getResult(0);
  b.create<memref::DeallocOp>(loc, V);

  // bridge S back to a field and replace the op
  Value state =
      b.create<UnrealizedConversionCastOp>(loc, TypeRange{fty}, ValueRange{S}).getResult(0);
  op.getEigenstate().replaceAllUsesWith(state);
  op.getEigenvalue().replaceAllUsesWith(e0);
  op.erase();
  return success();
}

std::unique_ptr<Pass> createEquationCodegenPass() {
  return std::make_unique<EquationCodegenPass>();
}

void registerEquationCodegenPasses() { PassRegistration<EquationCodegenPass>(); }

} // namespace bessel