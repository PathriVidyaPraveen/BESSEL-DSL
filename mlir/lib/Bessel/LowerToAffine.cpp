#include "Bessel/LowerToAffine.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/STLExtras.h"

#include <string>

using namespace mlir;
using namespace mlir::affine;

namespace bessel {

// Small helpers
namespace {

using PointFn = llvm::function_ref<void(OpBuilder &, Location, ArrayRef<Value>)>;
using ReduceFn =
    llvm::function_ref<Value(OpBuilder &, Location, ArrayRef<Value>, Value)>;

LogicalResult fail(Location loc, const Twine &msg) {
  emitError(loc, msg);
  return failure();
}
Value failV(Location loc, const Twine &msg) {
  emitError(loc, msg);
  return Value();
}

bool isSupportedElem(Type t) {
  if (t.isF64())
    return true;
  if (auto c = llvm::dyn_cast<ComplexType>(t))
    return c.getElementType().isF64();
  return false;
}

Value f64Const(OpBuilder &b, Location loc, double v) {
  return b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(v)).getResult();
}

bool constantF64(Value v, double &out) {
  Attribute a;
  if (!matchPattern(v, m_Constant(&a)))
    return false;
  auto fa = llvm::dyn_cast<FloatAttr>(a);
  if (!fa)
    return false;
  out = fa.getValueAsDouble();
  return true;
}

// Element-type generic arithmetic (f64 or complex<f64>).
struct Elem {
  OpBuilder &b;
  Location loc;
  Type ty;
  bool isC;

  Elem(OpBuilder &b, Location loc, Type ty)
      : b(b), loc(loc), ty(ty), isC(llvm::isa<ComplexType>(ty)) {}

  Value f64c(double v) const { return f64Const(b, loc, v); }
  Value cst(double re, double im = 0.0) const {
    if (!isC)
      return f64c(re);
    return b.create<complex::CreateOp>(loc, ty, f64c(re), f64c(im)).getResult();
  }
  Value zero() const { return cst(0.0, 0.0); }
  Value add(Value x, Value y) const {
    if (isC)
      return b.create<complex::AddOp>(loc, x, y).getResult();
    return b.create<arith::AddFOp>(loc, x, y).getResult();
  }
  Value sub(Value x, Value y) const {
    if (isC)
      return b.create<complex::SubOp>(loc, x, y).getResult();
    return b.create<arith::SubFOp>(loc, x, y).getResult();
  }
  Value mul(Value x, Value y) const {
    if (isC)
      return b.create<complex::MulOp>(loc, x, y).getResult();
    return b.create<arith::MulFOp>(loc, x, y).getResult();
  }
  Value neg(Value x) const {
    if (isC)
      return b.create<complex::NegOp>(loc, x).getResult();
    return b.create<arith::NegFOp>(loc, x).getResult();
  }
  Value conj(Value x) const {
    if (isC)
      return b.create<complex::ConjOp>(loc, x).getResult();
    return x;
  }
  // x (element type) times r (an f64 value).
  Value mulReal(Value x, Value r) const {
    if (!isC)
      return b.create<arith::MulFOp>(loc, x, r).getResult();
    Value c = b.create<complex::CreateOp>(loc, ty, r, f64c(0.0)).getResult();
    return b.create<complex::MulOp>(loc, x, c).getResult();
  }
  // Convert a scalar (int / f64 / complex) to the element type; null if impossible.
  Value coerce(Value s) const {
    Type st = s.getType();
    if (st == ty)
      return s;
    Type f64 = b.getF64Type();
    if (st.isIndex()) {
      s = b.create<arith::IndexCastOp>(loc, b.getI64Type(), s).getResult();
      st = s.getType();
    }
    if (llvm::isa<IntegerType>(st)) {
      s = b.create<arith::SIToFPOp>(loc, f64, s).getResult();
      st = f64;
    }
    if (st == f64) {
      if (!isC)
        return s;
      return b.create<complex::CreateOp>(loc, ty, s, f64c(0.0)).getResult();
    }
    return Value();
  }
};

// x coordinate of grid index iv along one axis: lo + iv*step.
Value coordF64(OpBuilder &b, Location loc, Value iv, double lo, double step) {
  Value i64 = b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv).getResult();
  Value f = b.create<arith::SIToFPOp>(loc, b.getF64Type(), i64).getResult();
  Value scaled = b.create<arith::MulFOp>(loc, f, f64Const(b, loc, step)).getResult();
  return b.create<arith::AddFOp>(loc, scaled, f64Const(b, loc, lo)).getResult();
}

// max(v, 0) without relying on arith.maxf (renamed between LLVM versions).
Value relu(OpBuilder &b, Location loc, Value v) {
  Value zero = f64Const(b, loc, 0.0);
  Value pos =
      b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, v, zero).getResult();
  return b.create<arith::SelectOp>(loc, pos, v, zero).getResult();
}

// Loop nests. Axis (d-1) is the OUTERMOST loop, axis 0 the innermost, so the
// fastest-varying memory index is the innermost loop. ivs[axis] is the
// induction variable of that axis.


void buildPointLoops(OpBuilder &b, Location loc, ArrayRef<int64_t> lb,
                     ArrayRef<int64_t> ub, int axis, SmallVectorImpl<Value> &ivs,
                     PointFn body) {
  b.create<AffineForOp>(
      loc, lb[axis], ub[axis], /*step=*/1, ValueRange{},
      [&](OpBuilder &nb, Location nl, Value iv, ValueRange) {
        ivs[axis] = iv;
        if (axis == 0)
          body(nb, nl, ivs);
        else
          buildPointLoops(nb, nl, lb, ub, axis - 1, ivs, body);
        nb.create<AffineYieldOp>(nl);
      });
}

void forEachPoint(OpBuilder &b, Location loc, ArrayRef<int64_t> lb,
                  ArrayRef<int64_t> ub, PointFn body) {
  for (size_t i = 0; i < lb.size(); ++i)
    if (ub[i] <= lb[i])
      return;
  SmallVector<Value> ivs(lb.size());
  buildPointLoops(b, loc, lb, ub, (int)lb.size() - 1, ivs, body);
}

Value reduceLevel(OpBuilder &b, Location loc, ArrayRef<int64_t> ub, int axis,
                  SmallVectorImpl<Value> &ivs, Value init, ReduceFn body) {
  auto loop = b.create<AffineForOp>(
      loc, 0, ub[axis], /*step=*/1, ValueRange(init),
      [&](OpBuilder &nb, Location nl, Value iv, ValueRange iter) {
        ivs[axis] = iv;
        Value acc = iter[0];
        Value next = axis == 0 ? body(nb, nl, ivs, acc)
                               : reduceLevel(nb, nl, ub, axis - 1, ivs, acc, body);
        nb.create<AffineYieldOp>(nl, ValueRange(next));
      });
  return loop.getResult(0);
}

// Memory access. A field point (i0..i(d-1), comp) lives at
// memref[i(d-1), ..., i0, comp]. The map takes all d induction variables

AffineMap makeMap(MLIRContext *ctx, ArrayRef<int64_t> shape, int shiftAxis,
                  int64_t off, bool wrap, int64_t comp) {
  unsigned d = shape.size();
  SmallVector<AffineExpr> exprs;
  for (int axis = (int)d - 1; axis >= 0; --axis) {
    AffineExpr e = getAffineDimExpr(axis, ctx);
    if (axis == shiftAxis && off != 0) {
      if (wrap)
        e = (e + (off + shape[axis])) % shape[axis];
      else
        e = e + off;
    }
    exprs.push_back(e);
  }
  exprs.push_back(getAffineConstantExpr(comp, ctx));
  return AffineMap::get(d, 0, exprs, ctx);
}

// Load point + 'off' along 'shiftAxis' (-1 = no shift), component 'comp'.
Value loadAt(OpBuilder &b, Location loc, Value mem, ArrayRef<Value> ivs,
             ArrayRef<int64_t> shape, int shiftAxis, int64_t off, bool wrap,
             int64_t comp) {
  AffineMap map = makeMap(b.getContext(), shape, shiftAxis, off, wrap, comp);
  return b.create<AffineLoadOp>(loc, mem, map, ivs).getResult();
}

void storeAt(OpBuilder &b, Location loc, Value v, Value mem, ArrayRef<Value> ivs,
             ArrayRef<int64_t> shape, int64_t comp) {
  AffineMap map = makeMap(b.getContext(), shape, -1, 0, false, comp);
  b.create<AffineStoreOp>(loc, v, mem, map, ivs);
}

} // namespace


MemRefType fieldToMemRef(FieldType t) {
  SmallVector<int64_t> dims(t.getShape().rbegin(), t.getShape().rend());
  dims.push_back(t.getArity());
  return MemRefType::get(dims, t.getElementType());
}

GridSpec readGridSpec(ModuleOp module) {
  GridSpec g;
  auto readArray = [&](StringRef name, SmallVectorImpl<double> &out) {
    if (auto arr = module->getAttrOfType<ArrayAttr>(name))
      for (Attribute a : arr)
        if (auto f = llvm::dyn_cast<FloatAttr>(a))
          out.push_back(f.getValueAsDouble());
  };
  readArray("bessel.lo", g.lo);
  readArray("bessel.step", g.step);
  if (auto h = module->getAttrOfType<FloatAttr>("bessel.hbar"))
    g.hbar = h.getValueAsDouble();


  module.walk([&](Operation *op) {
    if (g.boundary.kind != BoundarySpec::None)
      return;
    if (llvm::isa<PeriodicOp>(op)) {
      g.boundary.kind = BoundarySpec::Periodic;
    } else if (auto d = llvm::dyn_cast<DirichletOp>(op)) {
      g.boundary.kind = BoundarySpec::Dirichlet;
      if (auto f = llvm::dyn_cast<FloatAttr>(d.getValue()))
        g.boundary.value = f.getValueAsDouble();
    } else if (auto a = llvm::dyn_cast<AbsorbingOp>(op)) {
      g.boundary.kind = BoundarySpec::Absorbing;
      g.boundary.width = a.getWidth().convertToDouble();
      g.boundary.strength = a.getStrength().convertToDouble();
    }
  });
  return g;
}

Value AffineEmitter::allocField(FieldType ty, bool zeroFill) {
  Value m = b.create<memref::AllocOp>(loc, fieldToMemRef(ty)).getResult();
  if (zeroFill) {
    ArrayRef<int64_t> shape = ty.getShape();
    SmallVector<int64_t> lb(shape.size(), 0);
    Type et = ty.getElementType();
    forEachPoint(b, loc, lb, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   for (int64_t c = 0; c < ty.getArity(); ++c)
                     storeAt(nb, nl, E.zero(), m, ivs, shape, c);
                 });
  }
  return m;
}

LogicalResult AffineEmitter::stencilInto(Value src, Value dst, FieldType ty,
                                         ArrayRef<AxisWeights> weights) {
  ArrayRef<int64_t> shape = ty.getShape();
  unsigned rank = shape.size();
  Type et = ty.getElementType();
  if (!isSupportedElem(et))
    return fail(loc, "only f64 and complex<f64> fields are supported");
  if (weights.size() != rank)
    return fail(loc, "stencil needs one set of weights per axis");

  const BoundarySpec &bc = grid.boundary;
  if (bc.kind == BoundarySpec::None)
    return fail(loc, "no boundary condition found: the module needs a "
                     "bessel.periodic / bessel.dirichlet / bessel.absorbing op");
  bool wrap = bc.kind == BoundarySpec::Periodic;
  double ghost = bc.kind == BoundarySpec::Dirichlet ? bc.value : 0.0;

  bool isC = llvm::isa<ComplexType>(et);
  for (const AxisWeights &w : weights)
    if (!isC && (w.wm.imag() != 0.0 || w.w0.imag() != 0.0 || w.wp.imag() != 0.0))
      return fail(loc, "this operator has imaginary coefficients and needs a "
                       "complex<f64> field");

  // Axes whose three weights are all zero contribute nothing and are skipped
  // (a one-axis stencil, e.g. an ADI factor, then costs one loop nest only).
  // The first axis that is emitted assigns dst, later axes add to it.
  auto isZeroAxis = [](const AxisWeights &w) {
    return w.wm == cd(0.0, 0.0) && w.w0 == cd(0.0, 0.0) && w.wp == cd(0.0, 0.0);
  };
  bool wroteAny = false;
  for (unsigned a = 0; a < rank; ++a) {
    const AxisWeights &w = weights[a];
    if (isZeroAxis(w))
      continue;
    bool accumulate = wroteAny;
    wroteAny = true;

    // One loop nest over [lo, hi) along axis a (all other axes full range).
    auto emitRegion = [&](int64_t lo, int64_t hi, bool ghostLow, bool ghostHigh) {
      SmallVector<int64_t> lb(rank, 0);
      SmallVector<int64_t> ub(shape.begin(), shape.end());
      lb[a] = lo;
      ub[a] = hi;
      forEachPoint(
          b, loc, lb, ub, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
            Elem E(nb, nl, et);
            for (int64_t c = 0; c < ty.getArity(); ++c) {
              Value acc;
              auto addTerm = [&](Value t) { acc = acc ? E.add(acc, t) : t; };
              auto term = [&](cd wgt, int64_t off, bool isGhost) {
                if (wgt == cd(0.0, 0.0))
                  return;
                if (isGhost) {
                  if (ghost != 0.0)
                    addTerm(E.cst(wgt.real() * ghost, wgt.imag() * ghost));
                  return;
                }
                Value v = loadAt(nb, nl, src, ivs, shape, (int)a, off, wrap, c);
                addTerm(E.mul(E.cst(wgt.real(), wgt.imag()), v));
              };
              term(w.wm, -1, ghostLow);
              term(w.w0, 0, false);
              term(w.wp, +1, ghostHigh);
              Value val = acc ? acc : E.zero();
              if (accumulate)
                val = E.add(val, loadAt(nb, nl, dst, ivs, shape, -1, 0, false, c));
              storeAt(nb, nl, val, dst, ivs, shape, c);
            }
          });
    };

    if (wrap) {
      emitRegion(0, shape[a], false, false);
    } else {
      if (shape[a] < 2)
        return fail(loc, "a non-periodic axis needs at least 2 grid points");
      if (shape[a] >= 3)
        emitRegion(1, shape[a] - 1, false, false); // interior
      emitRegion(0, 1, true, false);               // low face
      emitRegion(shape[a] - 1, shape[a], false, true); // high face
    }
  }
  if (!wroteAny) { // every weight is zero: dst = 0
    SmallVector<int64_t> lb(rank, 0);
    forEachPoint(b, loc, lb, shape, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
      Elem E(nb, nl, et);
      for (int64_t c = 0; c < ty.getArity(); ++c)
        storeAt(nb, nl, E.zero(), dst, ivs, shape, c);
    });
  }
  return success();
}

LogicalResult AffineEmitter::laplacianInto(Value src, Value dst, FieldType ty,
                                           ArrayRef<double> spacing) {
  if (spacing.size() != (size_t)ty.getRank())
    return fail(loc, "laplacian needs one spacing per axis");
  SmallVector<AxisWeights> w;
  for (double h : spacing) {
    double k = 1.0 / (h * h);
    w.push_back(AxisWeights{cd(k, 0.0), cd(-2.0 * k, 0.0), cd(k, 0.0)});
  }
  return stencilInto(src, dst, ty, w);
}

LogicalResult AffineEmitter::addAbsorbingTerm(Value src, Value dst, FieldType ty) {
  const BoundarySpec &bc = grid.boundary;
  Type et = ty.getElementType();
  ArrayRef<int64_t> shape = ty.getShape();
  unsigned rank = shape.size();
  if (!llvm::isa<ComplexType>(et))
    return fail(loc, "an absorbing boundary needs a complex<f64> field");
  if (grid.lo.size() != rank || grid.step.size() != rank)
    return fail(loc, "absorbing boundary needs module attributes bessel.lo and "
                     "bessel.step with one entry per axis");
  if (!(bc.width > 0.0) || !(bc.strength > 0.0))
    return fail(loc, "absorbing boundary needs positive width and strength");

  SmallVector<int64_t> lb(rank, 0);
  forEachPoint(b, loc, lb, shape, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
    Elem E(nb, nl, et);
    // W(x) = strength * (depth into the layer / width)^2, summed over axes.
    Value W;
    double coef = bc.strength / (bc.width * bc.width);
    for (unsigned a = 0; a < rank; ++a) {
      double lo = grid.lo[a];
      double hi = lo + (double)(shape[a] - 1) * grid.step[a];
      Value x = coordF64(nb, nl, ivs[a], lo, grid.step[a]);
      Value dLow = relu(nb, nl,
                        nb.create<arith::SubFOp>(nl, f64Const(nb, nl, lo + bc.width), x)
                            .getResult());
      Value dHigh = relu(nb, nl,
                         nb.create<arith::SubFOp>(nl, x, f64Const(nb, nl, hi - bc.width))
                             .getResult());
      Value sq = nb.create<arith::AddFOp>(
                       nl, nb.create<arith::MulFOp>(nl, dLow, dLow).getResult(),
                       nb.create<arith::MulFOp>(nl, dHigh, dHigh).getResult())
                     .getResult();
      Value wa =
          nb.create<arith::MulFOp>(nl, sq, f64Const(nb, nl, coef)).getResult();
      W = W ? nb.create<arith::AddFOp>(nl, W, wa).getResult() : wa;
    }
    
    Value negW = nb.create<arith::NegFOp>(nl, W).getResult();
    Value factor =
        nb.create<complex::CreateOp>(nl, et, f64Const(nb, nl, 0.0), negW).getResult();
    for (int64_t c = 0; c < ty.getArity(); ++c) {
      Value u = loadAt(nb, nl, src, ivs, shape, -1, 0, false, c);
      Value d = loadAt(nb, nl, dst, ivs, shape, -1, 0, false, c);
      storeAt(nb, nl, E.add(d, E.mul(u, factor)), dst, ivs, shape, c);
    }
  });
  return success();
}

LogicalResult AffineEmitter::clampBoundary(Value field, FieldType ty, double value) {
  ArrayRef<int64_t> shape = ty.getShape();
  unsigned rank = shape.size();
  Type et = ty.getElementType();
  if (!isSupportedElem(et))
    return fail(loc, "only f64 and complex<f64> fields are supported");
  for (unsigned a = 0; a < rank; ++a) {
    for (int face = 0; face < 2; ++face) {
      int64_t idx = face == 0 ? 0 : shape[a] - 1;
      if (face == 1 && shape[a] == 1)
        continue;
      SmallVector<int64_t> lb(rank, 0);
      SmallVector<int64_t> ub(shape.begin(), shape.end());
      lb[a] = idx;
      ub[a] = idx + 1;
      forEachPoint(b, loc, lb, ub,
                   [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                     Elem E(nb, nl, et);
                     for (int64_t c = 0; c < ty.getArity(); ++c)
                       storeAt(nb, nl, E.cst(value, 0.0), field, ivs, shape, c);
                   });
    }
  }
  return success();
}

Value AffineEmitter::integrate(Value mem, FieldType ty, double cellVolume) {
  Type et = ty.getElementType();
  ArrayRef<int64_t> shape = ty.getShape();
  if (!isSupportedElem(et))
    return failV(loc, "only f64 and complex<f64> fields are supported");
  Elem E(b, loc, et);
  SmallVector<Value> ivs(shape.size());
  Value sum = reduceLevel(
      b, loc, shape, (int)shape.size() - 1, ivs, E.zero(),
      [&](OpBuilder &nb, Location nl, ArrayRef<Value> pivs, Value acc) {
        Elem En(nb, nl, et);
        // a multi-component field integrates to the sum over its components
        for (int64_t c = 0; c < ty.getArity(); ++c)
          acc = En.add(acc, loadAt(nb, nl, mem, pivs, shape, -1, 0, false, c));
        return acc;
      });
  return E.mul(sum, E.cst(cellVolume, 0.0));
}

Value AffineEmitter::applyOperator(Value opv, Value src, FieldType ty) {
  SmallVector<Value> temps;
  Value r = applyTree(opv, src, ty, temps);
  if (!r)
    return Value();
  for (Value t : temps)
    if (t != r)
      b.create<memref::DeallocOp>(loc, t);
  return r;
}

Value AffineEmitter::expectation(Value opv, Value field, FieldType ty,
                                 double cellVolume) {
  Type et = ty.getElementType();
  ArrayRef<int64_t> shape = ty.getShape();
  SmallVector<int64_t> zeros(shape.size(), 0);

  Value apsi = applyOperator(opv, field, ty);
  if (!apsi)
    return Value();

  FieldType dty = FieldType::get(b.getContext(), et, 1, shape);
  Value dens = allocField(dty, /*zeroFill=*/false);
  forEachPoint(b, loc, zeros, shape,
               [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                 Elem E(nb, nl, et);
                 Value acc;
                 for (int64_t c = 0; c < ty.getArity(); ++c) {
                   Value p = loadAt(nb, nl, field, ivs, shape, -1, 0, false, c);
                   Value q = loadAt(nb, nl, apsi, ivs, shape, -1, 0, false, c);
                   Value t = E.mul(E.conj(p), q);
                   acc = acc ? E.add(acc, t) : t;
                 }
                 storeAt(nb, nl, acc, dens, ivs, shape, 0);
               });

  Value r = integrate(dens, dty, cellVolume);
  b.create<memref::DeallocOp>(loc, dens);
  b.create<memref::DeallocOp>(loc, apsi);
  return r;
}

Value AffineEmitter::applyTree(Value opv, Value src, FieldType ty,
                               SmallVectorImpl<Value> &temps) {
  Operation *def = opv.getDefiningOp();
  if (!def)
    return failV(loc, "an operator must be defined by a bessel operator op "
                      "(operator function arguments are not supported)");
  Type et = ty.getElementType();
  if (!isSupportedElem(et))
    return failV(loc, "only f64 and complex<f64> fields are supported");
  ArrayRef<int64_t> shape = ty.getShape();
  unsigned rank = shape.size();
  int64_t arity = ty.getArity();
  SmallVector<int64_t> zeros(rank, 0);

  auto newTemp = [&]() {
    Value t = allocField(ty, false);
    temps.push_back(t);
    return t;
  };

  // dst = x (+|-) y, pointwise
  auto combine = [&](Value x, Value y, bool subtract) {
    Value dst = newTemp();
    forEachPoint(b, loc, zeros, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   for (int64_t c = 0; c < arity; ++c) {
                     Value u = loadAt(nb, nl, x, ivs, shape, -1, 0, false, c);
                     Value v = loadAt(nb, nl, y, ivs, shape, -1, 0, false, c);
                     storeAt(nb, nl, subtract ? E.sub(u, v) : E.add(u, v), dst, ivs,
                             shape, c);
                   }
                 });
    return dst;
  };

  // dst = s * x, pointwise 
  auto scale = [&](Value s, Value x) {
    Value dst = newTemp();
    forEachPoint(b, loc, zeros, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   for (int64_t c = 0; c < arity; ++c)
                     storeAt(nb, nl,
                             E.mul(s, loadAt(nb, nl, x, ivs, shape, -1, 0, false, c)),
                             dst, ivs, shape, c);
                 });
    return dst;
  };

  // kinetic: -(hbar^2 / 2m) laplacian  (+ -iW psi for an absorbing boundary)
  if (auto k = llvm::dyn_cast<KineticOp>(def)) {
    if (!grid.hbar)
      return failV(loc, "module attribute bessel.hbar is required to lower "
                        "bessel.kinetic");
    double m = 0.0;
    if (!constantF64(k.getMass(), m))
      return failV(loc, "kinetic mass must be a compile-time constant");
    if (grid.step.size() != rank)
      return failV(loc, "module attribute bessel.step (one spacing per axis) is "
                        "required to lower bessel.kinetic");
    double c = -((*grid.hbar) * (*grid.hbar)) / (2.0 * m);
    SmallVector<AxisWeights> w;
    for (double h : grid.step) {
      double kk = c / (h * h);
      w.push_back(AxisWeights{cd(kk, 0.0), cd(-2.0 * kk, 0.0), cd(kk, 0.0)});
    }
    Value dst = newTemp();
    if (failed(stencilInto(src, dst, ty, w)))
      return Value();
    if (grid.boundary.kind == BoundarySpec::Absorbing &&
        failed(addAbsorbingTerm(src, dst, ty)))
      return Value();
    return dst;
  }

  // potential: (V psi)_c = V * psi_c for every component c
  if (auto p = llvm::dyn_cast<PotentialOp>(def)) {
    auto it = fieldMem.find(p.getPotential());
    if (it == fieldMem.end())
      return failV(loc, "potential field was not produced by a bessel op that "
                        "this pass lowers");
    Value vmem = it->second;
    auto vty = llvm::cast<FieldType>(p.getPotential().getType());
    if (vty.getShape() != ty.getShape())
      return failV(loc, "potential and field must have the same grid shape");
    Value dst = newTemp();
    forEachPoint(b, loc, zeros, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   Value v = loadAt(nb, nl, vmem, ivs, shape, -1, 0, false, 0);
                   for (int64_t c = 0; c < arity; ++c)
                     storeAt(nb, nl,
                             E.mulReal(loadAt(nb, nl, src, ivs, shape, -1, 0, false, c), v),
                             dst, ivs, shape, c);
                 });
    return dst;
  }

  // Pauli matrices: per-point 2x2 matrix-vector product
  if (llvm::isa<SigmaXOp, SigmaYOp, SigmaZOp>(def)) {
    if (arity != 2)
      return failV(loc, "Pauli operators need a field with 2 components");
    bool isY = llvm::isa<SigmaYOp>(def);
    bool isX = llvm::isa<SigmaXOp>(def);
    if (isY && !llvm::isa<ComplexType>(et))
      return failV(loc, "sigma_y needs a complex<f64> field");
    Value dst = newTemp();
    forEachPoint(b, loc, zeros, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   Value s0 = loadAt(nb, nl, src, ivs, shape, -1, 0, false, 0);
                   Value s1 = loadAt(nb, nl, src, ivs, shape, -1, 0, false, 1);
                   Value o0, o1;
                   if (isX) {          // (s1, s0)
                     o0 = s1;
                     o1 = s0;
                   } else if (isY) {   // (-i s1, i s0)
                     o0 = E.mul(s1, E.cst(0.0, -1.0));
                     o1 = E.mul(s0, E.cst(0.0, 1.0));
                   } else {            // (s0, -s1)
                     o0 = s0;
                     o1 = E.neg(s1);
                   }
                   storeAt(nb, nl, o0, dst, ivs, shape, 0);
                   storeAt(nb, nl, o1, dst, ivs, shape, 1);
                 });
    return dst;
  }

  // user matrix (k x k): (U psi)_c = sum_d U[c][d] psi_d, per grid point
  if (auto m = llvm::dyn_cast<MatrixOp>(def)) {
    int64_t k = llvm::cast<OperatorType>(m.getResult().getType()).getArity();
    if (arity != k)
      return failV(loc, "a k x k matrix operator needs a field with k components");
    ArrayRef<double> re = m.getRe(), im = m.getIm();
    bool isC = llvm::isa<ComplexType>(et);
    for (double v : im)
      if (v != 0.0 && !isC)
        return failV(loc, "a matrix with complex entries needs a complex<f64> field");
    Value dst = newTemp();
    forEachPoint(b, loc, zeros, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   SmallVector<Value> in;
                   for (int64_t d = 0; d < k; ++d)
                     in.push_back(loadAt(nb, nl, src, ivs, shape, -1, 0, false, d));
                   for (int64_t c = 0; c < k; ++c) {
                     Value acc;
                     for (int64_t d = 0; d < k; ++d) {
                       double r = re[c * k + d], i = im[c * k + d];
                       if (r == 0.0 && i == 0.0)
                         continue;
                       Value t = E.mul(E.cst(r, i), in[d]);
                       acc = acc ? E.add(acc, t) : t;
                     }
                     storeAt(nb, nl, acc ? acc : E.zero(), dst, ivs, shape, c);
                   }
                 });
    return dst;
  }

  // momentum (1D): -i hbar d/dx, central difference
  if (llvm::isa<MomentumOp>(def)) {
    if (rank != 1)
      return failV(loc, "the momentum operator is only supported in 1D");
    if (!grid.hbar || grid.step.size() != 1)
      return failV(loc, "bessel.momentum needs module attributes bessel.hbar and "
                        "bessel.step");
    double s = (*grid.hbar) / (2.0 * grid.step[0]);
    SmallVector<AxisWeights> w;
    // (-i hbar) * (-1/2h) = +i s ;  (-i hbar) * (+1/2h) = -i s
    w.push_back(AxisWeights{cd(0.0, s), cd(0.0, 0.0), cd(0.0, -s)});
    Value dst = newTemp();
    if (failed(stencilInto(src, dst, ty, w)))
      return Value();
    return dst;
  }

  // position (1D): x * psi
  if (llvm::isa<PositionOp>(def)) {
    if (rank != 1)
      return failV(loc, "the position operator is only supported in 1D");
    if (grid.lo.size() != 1 || grid.step.size() != 1)
      return failV(loc, "bessel.position needs module attributes bessel.lo and "
                        "bessel.step");
    Value dst = newTemp();
    forEachPoint(b, loc, zeros, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   Elem E(nb, nl, et);
                   Value x = coordF64(nb, nl, ivs[0], grid.lo[0], grid.step[0]);
                   for (int64_t c = 0; c < arity; ++c)
                     storeAt(nb, nl,
                             E.mulReal(loadAt(nb, nl, src, ivs, shape, -1, 0, false, c), x),
                             dst, ivs, shape, c);
                 });
    return dst;
  }

  // sums
  if (auto a = llvm::dyn_cast<AddOperatorOp>(def)) {
    Value x = applyTree(a.getA(), src, ty, temps);
    if (!x)
      return Value();
    Value y = applyTree(a.getB(), src, ty, temps);
    if (!y)
      return Value();
    return combine(x, y, /*subtract=*/false);
  }
  if (auto s = llvm::dyn_cast<SubOperatorOp>(def)) {
    Value x = applyTree(s.getA(), src, ty, temps);
    if (!x)
      return Value();
    Value y = applyTree(s.getB(), src, ty, temps);
    if (!y)
      return Value();
    return combine(x, y, /*subtract=*/true);
  }

  // composition: (A B) psi = A (B psi)  -- order preserved
  if (auto c = llvm::dyn_cast<ComposeOp>(def)) {
    Value inner = applyTree(c.getB(), src, ty, temps);
    if (!inner)
      return Value();
    return applyTree(c.getA(), inner, ty, temps);
  }

  // commutator: [A, B] psi = A (B psi) - B (A psi)
  if (auto c = llvm::dyn_cast<CommutatorOp>(def)) {
    Value bp = applyTree(c.getB(), src, ty, temps);
    if (!bp)
      return Value();
    Value ab = applyTree(c.getA(), bp, ty, temps);
    if (!ab)
      return Value();
    Value ap = applyTree(c.getA(), src, ty, temps);
    if (!ap)
      return Value();
    Value ba = applyTree(c.getB(), ap, ty, temps);
    if (!ba)
      return Value();
    return combine(ab, ba, /*subtract=*/true);
  }

  // scalar multiples (scalars commute, so left and right are the same)
  if (auto sl = llvm::dyn_cast<ScaleLeftOp>(def)) {
    Value inner = applyTree(sl.getOp(), src, ty, temps);
    if (!inner)
      return Value();
    Value s = Elem(b, loc, et).coerce(sl.getScalar());
    if (!s)
      return failV(loc, "cannot multiply an operator on a real field by a "
                        "complex scalar");
    return scale(s, inner);
  }
  if (auto sr = llvm::dyn_cast<ScaleRightOp>(def)) {
    Value inner = applyTree(sr.getOp(), src, ty, temps);
    if (!inner)
      return Value();
    Value s = Elem(b, loc, et).coerce(sr.getScalar());
    if (!s)
      return failV(loc, "cannot multiply an operator on a real field by a "
                        "complex scalar");
    return scale(s, inner);
  }

  return failV(loc, "unsupported operator op: " +
                        def->getName().getStringRef());
}


namespace {

Value lookupField(Operation *user, Value v, llvm::DenseMap<Value, Value> &fm) {
  auto it = fm.find(v);
  if (it == fm.end()) {
    user->emitError("field operand is not produced by a bessel op that this pass "
                    "lowers (function arguments and loop-carried fields are not "
                    "supported)");
    return Value();
  }
  return it->second;
}

func::FuncOp getOrInsertFunc(ModuleOp module, StringRef name, FunctionType type) {
  if (auto f = module.lookupSymbol<func::FuncOp>(name))
    return f;
  OpBuilder b(module.getContext());
  b.setInsertionPointToStart(module.getBody());
  auto f = b.create<func::FuncOp>(module.getLoc(), name, type);
  f.setPrivate();
  return f;
}

// The observable name as an unranked memref<*xi8> built on the stack.
Value makeNameMemref(OpBuilder &b, Location loc, StringRef name) {
  int64_t n = name.size();
  Type i8 = b.getI8Type();
  Value m = b.create<memref::AllocaOp>(loc, MemRefType::get({n}, i8)).getResult();
  for (int64_t i = 0; i < n; ++i) {
    Value idx = b.create<arith::ConstantIndexOp>(loc, i).getResult();
    Value ch = b.create<arith::ConstantOp>(loc, b.getI8IntegerAttr((int8_t)name[i]))
                   .getResult();
    b.create<memref::StoreOp>(loc, ch, m, ValueRange{idx});
  }
  return b.create<memref::CastOp>(loc, UnrankedMemRefType::get(i8, Attribute{}), m)
      .getResult();
}

LogicalResult lowerPointwise(PointwiseOp op, const GridSpec &grid,
                             llvm::DenseMap<Value, Value> &fm) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  auto resTy = llvm::cast<FieldType>(op.getResult().getType());
  ArrayRef<int64_t> shape = resTy.getShape();

  SmallVector<std::pair<Value, FieldType>> ins;
  for (Value in : op.getInputs()) {
    Value m = lookupField(op, in, fm);
    if (!m)
      return failure();
    ins.emplace_back(m, llvm::cast<FieldType>(in.getType()));
  }

  Value out = b.create<memref::AllocOp>(loc, fieldToMemRef(resTy)).getResult();
  bool bad = false;
  SmallVector<int64_t> lb(shape.size(), 0);
  forEachPoint(
      b, loc, lb, shape, [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
        IRMapping map;
        Block &body = op.getBody().front();
        unsigned arg = 0;
        for (auto &in : ins)
          for (int64_t c = 0; c < in.second.getArity(); ++c)
            map.map(body.getArgument(arg++),
                    loadAt(nb, nl, in.first, ivs, shape, -1, 0, false, c));
        for (Operation &inner : body) {
          if (auto y = llvm::dyn_cast<YieldOp>(&inner)) {
            for (auto it : llvm::enumerate(y.getValues()))
              storeAt(nb, nl, map.lookupOrDefault(it.value()), out, ivs, shape,
                      (int64_t)it.index());
            continue;
          }
          if (auto co = llvm::dyn_cast<CoordOp>(&inner)) {
            uint64_t axis = co.getAxis();
            if (axis >= grid.lo.size() || axis >= grid.step.size() ||
                axis >= shape.size()) {
              co.emitError("bessel.coord needs module attributes bessel.lo and "
                           "bessel.step with an entry for this axis");
              bad = true;
              continue;
            }
            map.map(co.getResult(),
                    coordF64(nb, nl, ivs[axis], grid.lo[axis], grid.step[axis]));
            continue;
          }
          nb.clone(inner, map);
        }
      });
  if (bad)
    return failure();
  fm[op.getResult()] = out;
  return success();
}

LogicalResult lowerOutput(OutputOp op, llvm::DenseMap<Value, Value> &fm) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  ModuleOp module = op->getParentOfType<ModuleOp>();
  MLIRContext *ctx = b.getContext();
  Type f64 = b.getF64Type();
  Type unrankedI8 = UnrankedMemRefType::get(b.getI8Type(), Attribute{});
  Type unrankedF64 = UnrankedMemRefType::get(f64, Attribute{});
  Value v = op.getValue();
  Type t = v.getType();
  Value name = makeNameMemref(b, loc, op.getObservable());

  if (t.isF64()) {
    SmallVector<Type> ins = {unrankedI8, f64};
    auto fn = getOrInsertFunc(module, "bessel_print_scalar_mr",
                              b.getFunctionType(ins, TypeRange{}));
    b.create<func::CallOp>(loc, fn, ValueRange{name, v});
    return success();
  }
  if (auto c = llvm::dyn_cast<ComplexType>(t)) {
    if (!c.getElementType().isF64())
      return fail(loc, "only complex<f64> scalars can be output");
    SmallVector<Type> ins = {unrankedI8, f64, f64};
    auto fn = getOrInsertFunc(module, "bessel_print_scalar_complex_mr",
                              b.getFunctionType(ins, TypeRange{}));
    Value re = b.create<complex::ReOp>(loc, f64, v).getResult();
    Value im = b.create<complex::ImOp>(loc, f64, v).getResult();
    b.create<func::CallOp>(loc, fn, ValueRange{name, re, im});
    return success();
  }
  if (auto ft = llvm::dyn_cast<FieldType>(t)) {
    Type et = ft.getElementType();
    if (!isSupportedElem(et))
      return fail(loc, "a field observable must have f64 or complex<f64> elements");
    Value mem = lookupField(op, v, fm);
    if (!mem)
      return failure();
    bool cplx = llvm::isa<ComplexType>(et);
    int64_t k = ft.getArity();
    if (!cplx && k == 1) {
      Value un = b.create<memref::CastOp>(loc, unrankedF64, mem).getResult();
      SmallVector<Type> ins = {unrankedI8, unrankedF64};
      auto fn = getOrInsertFunc(module, "bessel_write_field_mr",
                                b.getFunctionType(ins, TypeRange{}));
      b.create<func::CallOp>(loc, fn, ValueRange{name, un});
      return success();
    }
    // Complex and / or multi-component field: copy it into a real buffer
    // with k * (1 or 2) values per grid point (re, im of each component)
    // and let the runtime format one entry per grid point.
    ArrayRef<int64_t> shape = ft.getShape();
    int64_t w = cplx ? 2 : 1;
    FieldType bty = FieldType::get(ctx, f64, k * w, shape);
    Value buf = b.create<memref::AllocOp>(loc, fieldToMemRef(bty)).getResult();
    SmallVector<int64_t> lb(shape.size(), 0);
    forEachPoint(b, loc, lb, shape,
                 [&](OpBuilder &nb, Location nl, ArrayRef<Value> ivs) {
                   for (int64_t c = 0; c < k; ++c) {
                     Value x = loadAt(nb, nl, mem, ivs, shape, -1, 0, false, c);
                     if (cplx) {
                       storeAt(nb, nl, nb.create<complex::ReOp>(nl, f64, x).getResult(),
                               buf, ivs, shape, 2 * c);
                       storeAt(nb, nl, nb.create<complex::ImOp>(nl, f64, x).getResult(),
                               buf, ivs, shape, 2 * c + 1);
                     } else {
                       storeAt(nb, nl, x, buf, ivs, shape, c);
                     }
                   }
                 });
    Value un = b.create<memref::CastOp>(loc, unrankedF64, buf).getResult();
    Type i64 = b.getI64Type();
    SmallVector<Type> ins = {unrankedI8, unrankedF64, i64, i64};
    auto fn = getOrInsertFunc(module, "bessel_write_field_ext_mr",
                              b.getFunctionType(ins, TypeRange{}));
    Value kv = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(k)).getResult();
    Value cv = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(cplx ? 1 : 0)).getResult();
    b.create<func::CallOp>(loc, fn, ValueRange{name, un, kv, cv});
    b.create<memref::DeallocOp>(loc, buf);
    return success();
  }
  (void)ctx;
  return fail(loc, "unsupported observable type");
}

// The equation-class code generation (EquationCodegen.cpp) runs before this
// pass and works on memrefs. It connects to the bessel world with
//   %m = builtin.unrealized_conversion_cast %field : !bessel.field<...> to memref<...>
//   %f = builtin.unrealized_conversion_cast %m     : memref<...> to !bessel.field<...>
// Field -> memref: the memref is the field's storage. Memref -> field: the
// field now lives in that memref.
bool isFieldBridgeCast(Operation *op) {
  auto c = llvm::dyn_cast<UnrealizedConversionCastOp>(op);
  if (!c || c->getNumOperands() != 1 || c->getNumResults() != 1)
    return false;
  Type in = c->getOperand(0).getType(), out = c->getResult(0).getType();
  return (llvm::isa<FieldType>(in) && llvm::isa<MemRefType>(out)) ||
         (llvm::isa<MemRefType>(in) && llvm::isa<FieldType>(out));
}

LogicalResult lowerBridgeCast(UnrealizedConversionCastOp c,
                              llvm::DenseMap<Value, Value> &fm) {
  Value in = c->getOperand(0), out = c->getResult(0);
  if (auto ft = llvm::dyn_cast<FieldType>(in.getType())) {
    Value mem = lookupField(c, in, fm);
    if (!mem)
      return failure();
    if (mem.getType() != out.getType())
      return fail(c.getLoc(), "field/memref bridge cast has the wrong memref type");
    out.replaceAllUsesWith(mem);
    return success();
  }
  auto ft = llvm::cast<FieldType>(out.getType());
  if (in.getType() != fieldToMemRef(ft))
    return fail(c.getLoc(), "memref/field bridge cast has the wrong memref type");
  fm[out] = in;
  return success();
}

LogicalResult lowerOp(Operation *op, const GridSpec &grid,
                      llvm::DenseMap<Value, Value> &fm, bool stubSolvers) {
  Location loc = op->getLoc();

  if (auto c = llvm::dyn_cast<UnrealizedConversionCastOp>(op))
    return lowerBridgeCast(c, fm);

  if (auto a = llvm::dyn_cast<AllocOp>(op)) {
    OpBuilder b(op);
    AffineEmitter em(b, loc, grid, fm);
    fm[a.getResult()] = em.allocField(llvm::cast<FieldType>(a.getResult().getType()),
                                      /*zeroFill=*/true);
    return success();
  }
  if (auto p = llvm::dyn_cast<PointwiseOp>(op))
    return lowerPointwise(p, grid, fm);

  if (auto l = llvm::dyn_cast<LaplacianOp>(op)) {
    OpBuilder b(op);
    AffineEmitter em(b, loc, grid, fm);
    Value src = lookupField(op, l.getInput(), fm);
    if (!src)
      return failure();
    SmallVector<double> h;
    for (Attribute a : l.getSpacing())
      h.push_back(llvm::cast<FloatAttr>(a).getValueAsDouble());
    auto rty = llvm::cast<FieldType>(l.getResult().getType());
    Value dst = em.allocField(rty, /*zeroFill=*/false);
    if (failed(em.laplacianInto(src, dst, llvm::cast<FieldType>(l.getInput().getType()),
                                h)))
      return failure();
    fm[l.getResult()] = dst;
    return success();
  }

  if (auto a = llvm::dyn_cast<ApplyOp>(op)) {
    OpBuilder b(op);
    AffineEmitter em(b, loc, grid, fm);
    Value src = lookupField(op, a.getField(), fm);
    if (!src)
      return failure();
    Value r = em.applyOperator(a.getOp(), src,
                               llvm::cast<FieldType>(a.getField().getType()));
    if (!r)
      return failure();
    fm[a.getResult()] = r;
    return success();
  }

  if (auto i = llvm::dyn_cast<IntegrateOp>(op)) {
    OpBuilder b(op);
    AffineEmitter em(b, loc, grid, fm);
    Value src = lookupField(op, i.getInput(), fm);
    if (!src)
      return failure();
    Value r = em.integrate(src, llvm::cast<FieldType>(i.getInput().getType()),
                           i.getCellVolume().convertToDouble());
    if (!r)
      return failure();
    i.getResult().replaceAllUsesWith(r);
    return success();
  }

  if (auto e = llvm::dyn_cast<ExpectationOp>(op)) {
    OpBuilder b(op);
    AffineEmitter em(b, loc, grid, fm);
    Value src = lookupField(op, e.getField(), fm);
    if (!src)
      return failure();
    Value r = em.expectation(e.getOp(), src,
                             llvm::cast<FieldType>(e.getField().getType()),
                             e.getCellVolume().convertToDouble());
    if (!r)
      return failure();
    e.getResult().replaceAllUsesWith(r);
    return success();
  }

  if (auto o = llvm::dyn_cast<OutputOp>(op))
    return lowerOutput(o, fm);

  if (auto d = llvm::dyn_cast<DirichletOp>(op)) {
    auto f = llvm::dyn_cast<FloatAttr>(d.getValue());
    if (!f)
      return fail(loc, "dirichlet value must be an f64 attribute");
    OpBuilder b(op);
    AffineEmitter em(b, loc, grid, fm);
    Value mem = lookupField(op, d.getField(), fm);
    if (!mem)
      return failure();
    return em.clampBoundary(mem, llvm::cast<FieldType>(d.getField().getType()),
                            f.getValueAsDouble());
  }

  // Markers: periodic wrap and the absorbing term are applied inside the stencil
  // / operator lowering; the ops themselves just disappear.
  if (llvm::isa<PeriodicOp, AbsorbingOp>(op))
    return success();

  // Operator constructors are consumed when apply/expectation is lowered.
  if (llvm::isa<KineticOp, PotentialOp, SigmaXOp, SigmaYOp, SigmaZOp, CommutatorOp,
                ComposeOp, AddOperatorOp, SubOperatorOp, ScaleLeftOp, ScaleRightOp,
                MomentumOp, PositionOp, MatrixOp>(op))
    return success();

  if (auto co = llvm::dyn_cast<CoordOp>(op)) {
    if (co.getResult().use_empty())
      return success();
    return fail(loc, "bessel.coord is only supported inside a bessel.pointwise body");
  }

  if (auto ev = llvm::dyn_cast<EvolveOp>(op)) {
    if (!stubSolvers)
      return fail(loc, "bessel.evolve must be expanded by the equation-class "
                       "code generation before --lower-bessel-to-affine "
                       "(or use the option stub-solvers=true for a structural test)");
    Value src = lookupField(op, ev.getField(), fm);
    if (!src)
      return failure();
    fm[ev.getResult()] = src;
    return success();
  }
  if (auto es = llvm::dyn_cast<EigensolveOp>(op)) {
    if (!stubSolvers)
      return fail(loc, "bessel.eigensolve must be expanded by the TISE code "
                       "generation before --lower-bessel-to-affine "
                       "(or use the option stub-solvers=true for a structural test)");
    Value src = lookupField(op, es.getField(), fm);
    if (!src)
      return failure();
    fm[es.getEigenstate()] = src;
    Value eigenvalue = es.getEigenvalue();
    if (!eigenvalue.use_empty()) {
      if (!eigenvalue.getType().isF64())
        return fail(loc, "stub-solvers only supports an f64 eigenvalue");
      OpBuilder b(op);
      eigenvalue.replaceAllUsesWith(f64Const(b, loc, 0.0));
    }
    return success();
  }

  return fail(loc, "no lowering for this bessel op");
}


// The pass
struct LowerBesselToAffinePass
    : public PassWrapper<LowerBesselToAffinePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerBesselToAffinePass)

  bool stubSolvers = false;

  StringRef getArgument() const final { return "lower-bessel-to-affine"; }
  StringRef getDescription() const final {
    return "Lower bessel fields, stencils, reductions and observable output to "
           "affine loops on memrefs";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<AffineDialect, arith::ArithDialect, complex::ComplexDialect,
                    func::FuncDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    GridSpec grid = readGridSpec(module);

    // Program order; ops inside a pointwise body are handled with it.
    SmallVector<Operation *> ops;
    module.walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() != "bessel" && !isFieldBridgeCast(op))
        return;
      if (op->getParentOfType<PointwiseOp>())
        return;
      ops.push_back(op);
    });

    llvm::DenseMap<Value, Value> fieldMem;
    for (Operation *op : ops)
      if (failed(lowerOp(op, grid, fieldMem, stubSolvers)))
        return signalPassFailure();

    // Users come after definitions, so erase back to front.
    for (Operation *op : llvm::reverse(ops)) {
      if (!op->use_empty()) {
        op->emitError("cannot remove this op: its result is still used by an op "
                      "outside the bessel dialect");
        return signalPassFailure();
      }
      op->erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createLowerBesselToAffinePass(bool stubSolvers) {
  auto pass = std::make_unique<LowerBesselToAffinePass>();
  pass->stubSolvers = stubSolvers;
  return pass;
}

void registerBesselLoweringPasses() { PassRegistration<LowerBesselToAffinePass>(); }

} // namespace bessel