#include "MLIRGen.h"
#include "Bessel/BesselOps.h"
#include "Bessel/BesselTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/OpDefinition.h" // Needed for OpTrait::IsTerminator
#include "llvm/Support/ErrorHandling.h"

#include <cstdlib>

using namespace mlir;
using namespace bessel;

// Kinds matching the EXPR_* / STMT_* / PHYS_* values passed by the C API.
// NOTE: bessel_expr_kind / bessel_stmt_kind / bessel_phys_kind in
// bessel_frontend.c must RETURN these values (map from the parser's K_* kinds).
enum ExprKind { EXPR_INT = 0, EXPR_FLOAT = 1, EXPR_COMPLEX = 2, EXPR_VAR = 3, EXPR_CALL = 4, EXPR_BINARY = 5, EXPR_UNARY = 6 };

// Unary-operator accessors (defined in bessel_frontend.c). Declared here so
// bessel_frontend.h does not have to change; adding them there too is harmless.
extern "C" {
int bessel_expr_unop(const void *e);            // 0 = neg, 1 = plus, 2 = not, 3 = unsupported
const void *bessel_expr_operand(const void *e);
}
enum BinOpKind { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3, OP_POW = 4, OP_MOD = 5,
                 OP_LT = 6, OP_LE = 7, OP_GT = 8, OP_GE = 9, OP_EQ = 10, OP_NE = 11,
                 OP_AND = 12, OP_OR = 13 };
enum StmtKind { STMT_RETURN = 0, STMT_IF = 1, STMT_FOR = 2, STMT_WHILE = 3, STMT_ASSIGN = 4, STMT_PHYSICS = 5 };
enum PhysKind { PHYS_INITIAL = 0, PHYS_COORD = 1, PHYS_OPERATOR = 2, PHYS_OBSERVABLE = 3, PHYS_EVOLVE = 4, PHYS_EIGENSOLVE = 5 };

//===----------------------------------------------------------------------===//
// File-local helpers
//===----------------------------------------------------------------------===//
namespace {

// Rank-0 memref load/store. memref.load/store always need an index list.
Value loadScalar(OpBuilder &b, Location loc, Value slot) {
  return b.create<memref::LoadOp>(loc, slot, ValueRange{});
}
void storeScalar(OpBuilder &b, Location loc, Value v, Value slot) {
  b.create<memref::StoreOp>(loc, v, slot, ValueRange{});
}

Value constBool(OpBuilder &b, Location loc, bool v) {
  return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(b.getI1Type(), v ? 1 : 0));
}

Value zeroOf(OpBuilder &b, Location loc, Type ty) {
  if (auto ct = dyn_cast<ComplexType>(ty)) {
    Value z = b.create<arith::ConstantOp>(loc, b.getFloatAttr(ct.getElementType(), 0.0));
    return b.create<complex::CreateOp>(loc, ty, z, z);
  }
  if (isa<FloatType>(ty))
    return b.create<arith::ConstantOp>(loc, b.getFloatAttr(ty, 0.0));
  return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(ty, 0));
}

// int -> float -> complex promotion / demotion between scalar types.
Value coerce(OpBuilder &b, Location loc, Value v, Type to) {
  Type from = v.getType();
  if (from == to) return v;

  if (auto toC = dyn_cast<ComplexType>(to)) {
    if (isa<ComplexType>(from)) return v;
    Type et = toC.getElementType();
    Value re = coerce(b, loc, v, et);
    return b.create<complex::CreateOp>(loc, to, re, zeroOf(b, loc, et));
  }
  if (isa<FloatType>(to)) {
    if (auto fi = dyn_cast<IntegerType>(from)) {
      if (fi.getWidth() == 1) return b.create<arith::UIToFPOp>(loc, to, v);
      return b.create<arith::SIToFPOp>(loc, to, v);
    }
    return v;
  }
  if (auto ti = dyn_cast<IntegerType>(to)) {
    if (isa<FloatType>(from)) return b.create<arith::FPToSIOp>(loc, to, v);
    if (auto fi = dyn_cast<IntegerType>(from)) {
      if (fi.getWidth() < ti.getWidth()) {
        if (fi.getWidth() == 1) return b.create<arith::ExtUIOp>(loc, to, v);
        return b.create<arith::ExtSIOp>(loc, to, v);
      }
      return b.create<arith::TruncIOp>(loc, to, v);
    }
  }
  return v;
}

int typeRank(Type t) {
  if (isa<ComplexType>(t)) return 3;
  if (isa<FloatType>(t)) return 2;
  return 1;
}

Type commonType(Type a, Type b) {
  int ra = typeRank(a), rb = typeRank(b);
  if (ra != rb) return ra > rb ? a : b;
  if (ra == 1 && a.getIntOrFloatBitWidth() < b.getIntOrFloatBitWidth()) return b;
  return a;
}

Value toI64(OpBuilder &b, Location loc, Value v) {
  Type i64 = b.getI64Type();
  if (v.getType() == i64) return v;
  if (v.getType().isIndex()) return b.create<arith::IndexCastOp>(loc, i64, v);
  return coerce(b, loc, v, i64);
}

// scf.if / scf.while conditions must be i1.
Value toBool(OpBuilder &b, Location loc, Value v) {
  Type t = v.getType();
  if (t.isInteger(1)) return v;
  if (isa<IntegerType>(t))
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, v, zeroOf(b, loc, t));
  if (isa<FloatType>(t))
    return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, v, zeroOf(b, loc, t));
  return v;
}

void ensureYield(OpBuilder &b, Block *blk, Location loc) {
  if (blk->empty() || !blk->back().hasTrait<OpTrait::IsTerminator>()) {
    b.setInsertionPointToEnd(blk);
    b.create<scf::YieldOp>(loc);
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// MLIRGen
//===----------------------------------------------------------------------===//

MLIRGen::MLIRGen(MLIRContext &ctx) : builder(&ctx) {
  ctx.loadDialect<func::FuncDialect>();
  ctx.loadDialect<arith::ArithDialect>();
  ctx.loadDialect<math::MathDialect>();
  ctx.loadDialect<complex::ComplexDialect>();
  ctx.loadDialect<memref::MemRefDialect>();
  ctx.loadDialect<scf::SCFDialect>();
  ctx.loadDialect<BesselDialect>();
}

mlir::Type MLIRGen::convertTypeKind(int kind) {
  switch (kind) {
    case 0: return builder.getI64Type();
    case 1: return builder.getF64Type();
    case 2: return ComplexType::get(builder.getF64Type());
    case 3: return builder.getI1Type();
    default: llvm::report_fatal_error("Unsupported type kind");
  }
}

ModuleOp MLIRGen::generate(const BesselFrontend *fe) {
  module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToEnd(module.getBody());

  size_t numFuncs = bessel_module_num_functions(fe);
  for (size_t i = 0; i < numFuncs; ++i) {
    const void *fn = bessel_module_function_at(fe, i);
    SmallVector<Type> args;
    for (size_t p = 0; p < bessel_function_num_params(fn); ++p)
      args.push_back(convertTypeKind(bessel_function_param_kind(fn, p)));

    auto retTy = convertTypeKind(bessel_function_return_kind(fn));
    auto fnTy = builder.getFunctionType(args, retTy);
    auto f = builder.create<func::FuncOp>(builder.getUnknownLoc(), bessel_function_name(fn), fnTy);
    f.setPrivate();
    funcTable[bessel_function_name(fn)] = f;
  }

  for (size_t i = 0; i < numFuncs; ++i)
    emitFunction(bessel_module_function_at(fe, i));

  return module;
}

func::FuncOp MLIRGen::emitFunction(const void *fnNode) {
  Location loc = builder.getUnknownLoc();
  auto f = funcTable[bessel_function_name(fnNode)];
  Block &entry = *f.addEntryBlock();
  builder.setInsertionPointToStart(&entry);

  Type retTy = f.getFunctionType().getResult(0);
  Value resultSlot = builder.create<memref::AllocaOp>(loc, MemRefType::get({}, retTy)).getResult();
  Value doneFlag = builder.create<memref::AllocaOp>(loc, MemRefType::get({}, builder.getI1Type())).getResult();

  // Defined initial state: no result yet, return not taken.
  storeScalar(builder, loc, zeroOf(builder, loc, retTy), resultSlot);
  storeScalar(builder, loc, constBool(builder, loc, false), doneFlag);

  llvm::StringMap<Value> vars;
  for (size_t p = 0; p < bessel_function_num_params(fnNode); ++p)
    vars[bessel_function_param_name(fnNode, p)] = entry.getArgument(p);

  emitBlock(bessel_function_body(fnNode), vars, resultSlot, doneFlag);

  // emitBlock never emits a func.return, so the entry block always needs one.
  builder.setInsertionPointToEnd(&entry);
  Value rv = loadScalar(builder, loc, resultSlot);
  builder.create<func::ReturnOp>(loc, rv);
  return f;
}

void MLIRGen::emitBlock(const void *blockNode, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  if (!blockNode) return;
  for (size_t i = 0; i < bessel_block_num_stmts(blockNode); ++i) {
    const void *stmt = bessel_block_stmt_at(blockNode, i);
    if (!stmt) continue;
    switch (bessel_stmt_kind(stmt)) {
      case STMT_RETURN:  emitReturn(stmt, vars, resultSlot, doneFlag); break;
      case STMT_IF:      emitIf(stmt, vars, resultSlot, doneFlag); break;
      case STMT_FOR:     emitFor(stmt, vars, resultSlot, doneFlag); break;
      case STMT_WHILE:   emitWhile(stmt, vars, resultSlot, doneFlag); break;
      case STMT_ASSIGN:  emitAssign(stmt, vars); break;
      case STMT_PHYSICS: emitPhysics(stmt, vars); break;
      default: break;
    }
  }
}

void MLIRGen::emitReturn(const void *r, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  Location loc = builder.getUnknownLoc();
  Type slotTy = cast<MemRefType>(resultSlot.getType()).getElementType();

  Value v = bessel_return_has_expr(r) ? buildExpr(bessel_return_expr(r), vars)
                                      : zeroOf(builder, loc, slotTy);
  v = coerce(builder, loc, v, slotTy);

  // Only the FIRST executed return may write the result; later ones are no-ops.
  Value done = loadScalar(builder, loc, doneFlag);
  Value notDone = builder.create<arith::XOrIOp>(loc, done, constBool(builder, loc, true));
  auto guardIf = builder.create<scf::IfOp>(loc, notDone, false);

  OpBuilder::InsertionGuard guard(builder);
  Block *thenBlk = &guardIf.getThenRegion().front();
  builder.setInsertionPointToStart(thenBlk);
  storeScalar(builder, loc, v, resultSlot);
  storeScalar(builder, loc, constBool(builder, loc, true), doneFlag);
  ensureYield(builder, thenBlk, loc);
}

void MLIRGen::emitIf(const void *s, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  Location loc = builder.getUnknownLoc();
  Value cond = toBool(builder, loc, buildExpr(bessel_if_cond(s), vars));
  bool hasElse = bessel_if_has_else(s);
  auto ifOp = builder.create<scf::IfOp>(loc, cond, hasElse);

  {
    OpBuilder::InsertionGuard guard(builder);

    // Branch-local copy: SSA values created inside a region must not leak out.
    Block *thenBlk = &ifOp.getThenRegion().front();
    builder.setInsertionPointToStart(thenBlk);
    llvm::StringMap<Value> thenVars = vars;
    emitBlock(bessel_if_then(s), thenVars, resultSlot, doneFlag);
    ensureYield(builder, thenBlk, loc);

    if (hasElse) {
      Block *elseBlk = &ifOp.getElseRegion().front();
      builder.setInsertionPointToStart(elseBlk);
      llvm::StringMap<Value> elseVars = vars;
      emitBlock(bessel_if_else(s), elseVars, resultSlot, doneFlag);
      ensureYield(builder, elseBlk, loc);
    }
  }
  builder.setInsertionPointAfter(ifOp);
}

void MLIRGen::emitFor(const void *s, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  Location loc = builder.getUnknownLoc();

  Value lb = toI64(builder, loc, buildExpr(bessel_for_lower(s), vars));
  Value ub = toI64(builder, loc, buildExpr(bessel_for_upper(s), vars));
  const void *stepNode = bessel_for_step(s);
  Value st = stepNode ? toI64(builder, loc, buildExpr(stepNode, vars))
                      : (Value)builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(1));

  // No iter_args: the done flag lives in memory, so nothing is loop-carried.
  auto loop = builder.create<scf::ForOp>(loc, lb, ub, st);

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(loop.getBody()); // body already ends in scf.yield

    llvm::StringMap<Value> loopVars = vars;
    if (const char *ivName = bessel_for_ivar(s))
      loopVars[ivName] = loop.getInductionVar();

    // Skip the iteration if a return has already happened.
    Value done = loadScalar(builder, loc, doneFlag);
    Value notDone = builder.create<arith::XOrIOp>(loc, done, constBool(builder, loc, true));
    auto guardIf = builder.create<scf::IfOp>(loc, notDone, false);
    Block *thenBlk = &guardIf.getThenRegion().front();
    builder.setInsertionPointToStart(thenBlk);
    emitBlock(bessel_for_body(s), loopVars, resultSlot, doneFlag);
    ensureYield(builder, thenBlk, loc);
  }
  builder.setInsertionPointAfter(loop);
}

void MLIRGen::emitWhile(const void *s, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  Location loc = builder.getUnknownLoc();
  auto whileOp = builder.create<scf::WhileOp>(loc, TypeRange{}, ValueRange{});

  // "before" region: loop condition, and stop as soon as a return happened.
  builder.createBlock(&whileOp.getBefore());
  Value done = loadScalar(builder, loc, doneFlag);
  Value notDone = builder.create<arith::XOrIOp>(loc, done, constBool(builder, loc, true));
  Value cond = toBool(builder, loc, buildExpr(bessel_while_cond(s), vars));
  Value finalCond = builder.create<arith::AndIOp>(loc, cond, notDone);
  builder.create<scf::ConditionOp>(loc, finalCond, ValueRange{});

  // "after" region: loop body.
  builder.createBlock(&whileOp.getAfter());
  llvm::StringMap<Value> loopVars = vars;
  emitBlock(bessel_while_body(s), loopVars, resultSlot, doneFlag);
  builder.create<scf::YieldOp>(loc);

  builder.setInsertionPointAfter(whileOp);
}

void MLIRGen::emitAssign(const void *s, llvm::StringMap<Value> &vars) {
  const char *name = bessel_assign_name(s);
  if (!name) return;
  vars[name] = buildExpr(bessel_assign_rhs(s), vars);
}

Value MLIRGen::buildExpr(const void *e, llvm::StringMap<Value> &vars) {
  if (!e) llvm::report_fatal_error("buildExpr: null expression node");
  auto loc = builder.getUnknownLoc();
  switch (bessel_expr_kind(e)) {
    case EXPR_INT: return builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(bessel_expr_int(e)));
    case EXPR_FLOAT: return builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(bessel_expr_float(e)));
    case EXPR_COMPLEX: {
      auto re = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(bessel_expr_complex_re(e)));
      auto im = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(bessel_expr_complex_im(e)));
      return builder.create<complex::CreateOp>(loc, ComplexType::get(builder.getF64Type()), re, im);
    }
    case EXPR_VAR: {
      StringRef name = bessel_expr_var(e);
      if (auto it = vars.find(name); it != vars.end()) return it->second;
      llvm::report_fatal_error(llvm::Twine("Unknown variable: ") + name);
    }
    case EXPR_CALL: return buildCall(e, vars);
    case EXPR_BINARY: return buildBinary(e, vars);
    case EXPR_UNARY: {
      Value x = buildExpr(bessel_expr_operand(e), vars);
      Type t = x.getType();
      switch (bessel_expr_unop(e)) {
        case 0: // negate
          if (isa<ComplexType>(t)) return builder.create<complex::NegOp>(loc, x);
          if (isa<FloatType>(t)) return builder.create<arith::NegFOp>(loc, x);
          return builder.create<arith::SubIOp>(loc, zeroOf(builder, loc, t), x);
        case 1: // unary plus
          return x;
        case 2: { // logical not
          Value b = toBool(builder, loc, x);
          return builder.create<arith::XOrIOp>(loc, b, constBool(builder, loc, true));
        }
        default:
          llvm::report_fatal_error("buildExpr: unsupported unary operator");
      }
    }
    default: llvm::report_fatal_error("buildExpr: unhandled expression kind");
  }
}

Value MLIRGen::buildCall(const void *c, llvm::StringMap<Value> &vars) {
  auto loc = builder.getUnknownLoc();
  StringRef n = bessel_expr_call_name(c);
  Type f64 = builder.getF64Type();

  if (n == "exp" || n == "log" || n == "sqrt" || n == "pow" || n == "abs") {
    Value x = buildExpr(bessel_expr_call_arg(c, 0), vars);
    if (!isa<ComplexType>(x.getType())) x = coerce(builder, loc, x, f64); // math ops need floats
    bool isC = isa<ComplexType>(x.getType());

    if (n == "abs") return isC ? (Value)builder.create<complex::AbsOp>(loc, x) : (Value)builder.create<math::AbsFOp>(loc, x);
    if (n == "pow") {
      Value y = coerce(builder, loc, buildExpr(bessel_expr_call_arg(c, 1), vars), x.getType());
      return isC ? (Value)builder.create<complex::PowOp>(loc, x, y) : (Value)builder.create<math::PowFOp>(loc, x, y);
    }
    if (n == "exp") return isC ? (Value)builder.create<complex::ExpOp>(loc, x) : (Value)builder.create<math::ExpOp>(loc, x);
    if (n == "log") return isC ? (Value)builder.create<complex::LogOp>(loc, x) : (Value)builder.create<math::LogOp>(loc, x);
    if (n == "sqrt") return isC ? (Value)builder.create<complex::SqrtOp>(loc, x) : (Value)builder.create<math::SqrtOp>(loc, x);
  }

  auto it = funcTable.find(n);
  if (it == funcTable.end())
    llvm::report_fatal_error(llvm::Twine("Call to unknown function: ") + n);
  func::FuncOp f = it->second;
  FunctionType fnTy = f.getFunctionType();

  size_t nargs = bessel_expr_call_num_args(c);
  if (nargs != fnTy.getNumInputs())
    llvm::report_fatal_error(llvm::Twine("Wrong argument count in call to ") + n);

  SmallVector<Value> args;
  for (size_t i = 0; i < nargs; ++i)
    args.push_back(coerce(builder, loc, buildExpr(bessel_expr_call_arg(c, i), vars), fnTy.getInput(i)));
  return builder.create<func::CallOp>(loc, f, args).getResult(0);
}

Value MLIRGen::buildBinary(const void *b, llvm::StringMap<Value> &vars) {
  auto loc = builder.getUnknownLoc();
  Value lhs = buildExpr(bessel_expr_lhs(b), vars);
  Value rhs = buildExpr(bessel_expr_rhs(b), vars);
  int op = bessel_expr_binop(b);

  // Logical and/or (both sides are evaluated; no short-circuiting).
  if (op == OP_AND || op == OP_OR) {
    Value l = toBool(builder, loc, lhs);
    Value r = toBool(builder, loc, rhs);
    if (op == OP_AND) return builder.create<arith::AndIOp>(loc, l, r);
    return builder.create<arith::OrIOp>(loc, l, r);
  }

  // Operands must share a type: promote int -> float -> complex.
  Type ty = commonType(lhs.getType(), rhs.getType());
  if (op == OP_POW && !isa<ComplexType>(ty)) ty = builder.getF64Type(); // math.powf is float-only
  lhs = coerce(builder, loc, lhs, ty);
  rhs = coerce(builder, loc, rhs, ty);

  bool isC = isa<ComplexType>(ty);
  bool isInt = isa<IntegerType>(ty);

  switch (op) {
    case OP_ADD: return isC ? (Value)builder.create<complex::AddOp>(loc, lhs, rhs) : isInt ? (Value)builder.create<arith::AddIOp>(loc, lhs, rhs) : (Value)builder.create<arith::AddFOp>(loc, lhs, rhs);
    case OP_SUB: return isC ? (Value)builder.create<complex::SubOp>(loc, lhs, rhs) : isInt ? (Value)builder.create<arith::SubIOp>(loc, lhs, rhs) : (Value)builder.create<arith::SubFOp>(loc, lhs, rhs);
    case OP_MUL: return isC ? (Value)builder.create<complex::MulOp>(loc, lhs, rhs) : isInt ? (Value)builder.create<arith::MulIOp>(loc, lhs, rhs) : (Value)builder.create<arith::MulFOp>(loc, lhs, rhs);
    case OP_DIV: return isC ? (Value)builder.create<complex::DivOp>(loc, lhs, rhs) : isInt ? (Value)builder.create<arith::DivSIOp>(loc, lhs, rhs) : (Value)builder.create<arith::DivFOp>(loc, lhs, rhs);
    case OP_POW: return isC ? (Value)builder.create<complex::PowOp>(loc, lhs, rhs) : (Value)builder.create<math::PowFOp>(loc, lhs, rhs);
    case OP_MOD:
      if (isC) llvm::report_fatal_error("'%' is not defined for complex values");
      return isInt ? (Value)builder.create<arith::RemSIOp>(loc, lhs, rhs) : (Value)builder.create<arith::RemFOp>(loc, lhs, rhs);
    case OP_LT: case OP_LE: case OP_GT: case OP_GE: case OP_EQ: case OP_NE: {
      if (isC) {
        if (op == OP_EQ) return builder.create<complex::EqualOp>(loc, lhs, rhs);
        if (op == OP_NE) return builder.create<complex::NotEqualOp>(loc, lhs, rhs);
        llvm::report_fatal_error("ordering comparisons are not defined for complex values");
      }
      if (isInt) {
        arith::CmpIPredicate p =
            op == OP_LT ? arith::CmpIPredicate::slt : op == OP_LE ? arith::CmpIPredicate::sle :
            op == OP_GT ? arith::CmpIPredicate::sgt : op == OP_GE ? arith::CmpIPredicate::sge :
            op == OP_EQ ? arith::CmpIPredicate::eq  : arith::CmpIPredicate::ne;
        return builder.create<arith::CmpIOp>(loc, p, lhs, rhs);
      }
      arith::CmpFPredicate p =
          op == OP_LT ? arith::CmpFPredicate::OLT : op == OP_LE ? arith::CmpFPredicate::OLE :
          op == OP_GT ? arith::CmpFPredicate::OGT : op == OP_GE ? arith::CmpFPredicate::OGE :
          op == OP_EQ ? arith::CmpFPredicate::OEQ : arith::CmpFPredicate::UNE;
      return builder.create<arith::CmpFOp>(loc, p, lhs, rhs);
    }
    default: break;
  }
  llvm::report_fatal_error(llvm::Twine("unhandled binary operator code ") + llvm::Twine(op) +
                           " (see bessel_frontend messages above)");
}

Value MLIRGen::buildOperatorExpr(const void *e, llvm::StringMap<Value> &vars) {
  auto loc = builder.getUnknownLoc();
  if (bessel_expr_kind(e) == EXPR_CALL) {
    StringRef n = bessel_expr_call_name(e);
    auto opTy = OperatorType::get(builder.getContext(), builder.getF64Type(), 1);
    // EDIT 1: kinetic mass must be a constant f64 so KineticOp::verify's
    // matchPattern(m_Constant) succeeds and the FloatAttr check passes.
    if (n == "kinetic") {
      const void *arg = bessel_expr_call_arg(e, 0);
      Value mass;
      int k = bessel_expr_kind(arg);
      if (k == EXPR_INT)
        mass = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr((double)bessel_expr_int(arg)));
      else if (k == EXPR_FLOAT)
        mass = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(bessel_expr_float(arg)));
      else
        mass = coerce(builder, loc, buildExpr(arg, vars), builder.getF64Type());
      return builder.create<KineticOp>(loc, opTy, mass);
    }
    if (n == "potential") return builder.create<PotentialOp>(loc, opTy, buildExpr(bessel_expr_call_arg(e, 0), vars));
    if (n == "sigma_x") return builder.create<SigmaXOp>(loc, opTy);
    if (n == "sigma_y") return builder.create<SigmaYOp>(loc, OperatorType::get(builder.getContext(), ComplexType::get(builder.getF64Type()), 2));
    if (n == "sigma_z") return builder.create<SigmaZOp>(loc, opTy);
  }
  if (bessel_expr_kind(e) == EXPR_BINARY) {
    Value lhs = buildOperatorExpr(bessel_expr_lhs(e), vars);
    Value rhs = buildOperatorExpr(bessel_expr_rhs(e), vars);
    Type ty = lhs.getType();
    switch (bessel_expr_binop(e)) {
      case OP_ADD: return builder.create<AddOperatorOp>(loc, ty, lhs, rhs);
      case OP_SUB: return builder.create<SubOperatorOp>(loc, ty, lhs, rhs);
      case OP_MUL: return builder.create<ComposeOp>(loc, ty, lhs, rhs);
      default: break;
    }
  }
  return buildExpr(e, vars);
}

void MLIRGen::emitPhysics(const void *p, llvm::StringMap<Value> &vars) {
  auto loc = builder.getUnknownLoc();
  switch (bessel_phys_kind(p)) {
    case PHYS_INITIAL: {
      int64_t rank = bessel_phys_rank(p);
      int64_t *shape_raw = bessel_phys_shape(p);
      llvm::ArrayRef<int64_t> shape(shape_raw, rank);

      auto fieldTy = FieldType::get(builder.getContext(), convertTypeKind(bessel_phys_elem_kind(p)), bessel_phys_arity(p), shape);
      free(shape_raw);

      auto pw = builder.create<PointwiseOp>(loc, fieldTy, ValueRange{});
      Block &body = pw.getBody().front();
      builder.setInsertionPointToStart(&body);
      SmallVector<Value> yields;
      if (bessel_phys_is_list(p)) {
        for (size_t i = 0; i < bessel_phys_num_list_items(p); ++i)
          yields.push_back(buildExpr(bessel_phys_list_item(p, i), vars));
      } else {
        yields.push_back(buildExpr(bessel_phys_expr(p), vars));
      }
      builder.create<YieldOp>(loc, yields);
      builder.setInsertionPointAfter(pw);
      vars[bessel_phys_name(p)] = pw.getResult();
      break;
    }
    case PHYS_COORD: {
      for (int64_t axis = 0; axis < bessel_phys_rank(p); ++axis) {
        const char *cname = bessel_phys_coord_name(p, axis);
        if (!cname) continue;
        auto c = builder.create<CoordOp>(loc, builder.getF64Type(), builder.getI64IntegerAttr(axis));
        vars[cname] = c.getResult();
      }
      break;
    }
    case PHYS_OPERATOR: {
      vars[bessel_phys_name(p)] = buildOperatorExpr(bessel_phys_expr(p), vars);
      break;
    }
    case PHYS_OBSERVABLE: {
      Value v = buildExpr(bessel_phys_expr(p), vars);
      builder.create<OutputOp>(loc, v, builder.getStringAttr(bessel_phys_name(p)));
      break;
    }
    case PHYS_EVOLVE: {
      Value field = vars[bessel_phys_name(p)];
      // EDIT 2a: non-empty stencil dict; EvolveOp::verify only rejects empty.
      DictionaryAttr stencil = builder.getDictionaryAttr({
          builder.getNamedAttr("from", builder.getF64FloatAttr(bessel_phys_from(p))),
          builder.getNamedAttr("to",   builder.getF64FloatAttr(bessel_phys_to(p))),
          builder.getNamedAttr("step", builder.getF64FloatAttr(bessel_phys_step(p))),
      });
      auto evOp = builder.create<EvolveOp>(
          loc, cast<FieldType>(field.getType()), field,
          builder.getStringAttr(bessel_phys_equation(p)),
          builder.getF64FloatAttr(bessel_phys_from(p)),
          builder.getF64FloatAttr(bessel_phys_to(p)),
          builder.getF64FloatAttr(bessel_phys_step(p)),
          stencil);
      vars[bessel_phys_name(p)] = evOp.getResult();
      break;
    }
    case PHYS_EIGENSOLVE: {
      Value op = buildOperatorExpr(bessel_phys_op_expr(p), vars);
      Value field = vars[bessel_phys_name(p)];
      // EDIT 2b: non-empty stencil dict; EigensolveOp::verify only rejects empty.
      DictionaryAttr stencil = builder.getDictionaryAttr({
          builder.getNamedAttr("equation", builder.getStringAttr("TISE")),
      });
      auto es = builder.create<EigensolveOp>(
          loc, cast<FieldType>(field.getType()), builder.getF64Type(), op, field,
          builder.getStringAttr("TISE"), stencil);
      vars[bessel_phys_eigen_name(p)] = es.getEigenstate();
      vars[bessel_phys_eigenvalue_name(p)] = es.getEigenvalue();
      break;
    }
  }
}