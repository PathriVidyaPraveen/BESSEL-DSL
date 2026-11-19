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

#include <cmath>
#include <cstdlib>

using namespace mlir;
using namespace bessel;

// Kinds matching the EXPR_* / STMT_* values passed by the C API.
// NOTE: bessel_expr_kind / bessel_stmt_kind in bessel_frontend.c must RETURN
// these values (they map from the parser's K_* kinds). Top-level physics
// items use the BESSEL_ITEM_* enum from bessel_frontend.h.
enum ExprKind { EXPR_INT = 0, EXPR_FLOAT = 1, EXPR_COMPLEX = 2, EXPR_VAR = 3, EXPR_CALL = 4, EXPR_BINARY = 5, EXPR_UNARY = 6, EXPR_ANNOT = 7,
                EXPR_BOOL = 8, EXPR_INDEX = 9, EXPR_INITLIST = 10 };

enum BinOpKind { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3, OP_POW = 4, OP_MOD = 5,
                 OP_LT = 6, OP_LE = 7, OP_GT = 8, OP_GE = 9, OP_EQ = 10, OP_NE = 11,
                 OP_AND = 12, OP_OR = 13 };
enum StmtKind { STMT_RETURN = 0, STMT_IF = 1, STMT_FOR = 2, STMT_WHILE = 3, STMT_ASSIGN = 4,
                STMT_DECL = 5, STMT_BLOCK = 6, STMT_DOWHILE = 7 };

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

// A local scalar lives in a rank-0 memref; an array in a ranked memref.
bool isSlot(Value v) {
  auto m = dyn_cast<MemRefType>(v.getType());
  return m && m.getRank() == 0;
}
bool isArray(Value v) {
  auto m = dyn_cast<MemRefType>(v.getType());
  return m && m.getRank() > 0;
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
  if (auto fc = dyn_cast<ComplexType>(from)) // complex -> real part
    return coerce(b, loc, b.create<complex::ReOp>(loc, fc.getElementType(), v), to);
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

Value toIndex(OpBuilder &b, Location loc, Value v) {
  if (v.getType().isIndex()) return v;
  return b.create<arith::IndexCastOp>(loc, b.getIndexType(), toI64(b, loc, v));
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

// !done : no return has happened yet
Value notDone(OpBuilder &b, Location loc, Value doneFlag) {
  Value done = loadScalar(b, loc, doneFlag);
  return b.create<arith::XOrIOp>(loc, done, constBool(b, loc, true));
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
  this->fe = fe;
  module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToEnd(module.getBody());

  // Global `real x = <const>;` values, visible to every function (fixes
  // "Unknown variable: mass").
  globals.clear();
  for (size_t g = 0; g < bessel_num_globals(fe); ++g)
    if (const char *gn = bessel_global_name(fe, g))
      globals.push_back({gn, bessel_global_kind(fe, g), bessel_global_value(fe, g),
                         bessel_global_value_im(fe, g)});
  globalArrays.clear();
  for (size_t g = 0; g < bessel_num_global_arrays(fe); ++g)
    if (const void *d = bessel_global_array_at(fe, g))
      if (const char *n = bessel_assign_name(d)) globalArrays[n] = d;

  size_t numFuncs = bessel_module_num_functions(fe);
  for (size_t i = 0; i < numFuncs; ++i) {
    const void *fn = bessel_module_function_at(fe, i);
    SmallVector<Type> args;
    for (size_t p = 0; p < bessel_function_num_params(fn); ++p) {
      Type et = convertTypeKind(bessel_function_param_kind(fn, p));
      SmallVector<int64_t> shape; // array parameter: passed by reference
      for (int k = 0; k < bessel_function_param_rank(fn, p); ++k)
        shape.push_back(bessel_function_param_dim(fn, p, k));
      args.push_back(shape.empty() ? et : (Type)MemRefType::get(shape, et));
    }

    auto retTy = convertTypeKind(bessel_function_return_kind(fn));
    auto fnTy = builder.getFunctionType(args, retTy);
    auto f = builder.create<func::FuncOp>(builder.getUnknownLoc(), bessel_function_name(fn), fnTy);
    f.setPrivate();
    funcTable[bessel_function_name(fn)] = f;
  }

  for (size_t i = 0; i < numFuncs; ++i)
    emitFunction(bessel_module_function_at(fe, i));

  // Top-level physics lines (domain / initial / operator / ... ) go into @bessel_main.
  emitMain();
  emitModuleAttrs();

  return module;
}

func::FuncOp MLIRGen::emitFunction(const void *fnNode) {
  Location loc = builder.getUnknownLoc();
  auto f = funcTable[bessel_function_name(fnNode)];
  Block &entry = *f.addEntryBlock();
  entryBlock = &entry;
  builder.setInsertionPointToStart(&entry);

  Type retTy = f.getFunctionType().getResult(0);
  Value resultSlot = builder.create<memref::AllocaOp>(loc, MemRefType::get({}, retTy)).getResult();
  Value doneFlag = builder.create<memref::AllocaOp>(loc, MemRefType::get({}, builder.getI1Type())).getResult();

  // Defined initial state: no result yet, return not taken.
  storeScalar(builder, loc, zeroOf(builder, loc, retTy), resultSlot);
  storeScalar(builder, loc, constBool(builder, loc, false), doneFlag);

  llvm::StringMap<Value> vars;
  bindGlobals(vars); // parameters bound below shadow globals of the same name
  // Scalar parameters are copied into slots (locals live in memory so that
  // assignments inside if / loops are seen after them); arrays are by reference.
  for (size_t p = 0; p < bessel_function_num_params(fnNode); ++p) {
    Value arg = entry.getArgument(p);
    if (!isa<MemRefType>(arg.getType())) {
      Value slot = entryAlloca(MemRefType::get({}, arg.getType()));
      storeScalar(builder, loc, arg, slot);
      arg = slot;
    }
    vars[bessel_function_param_name(fnNode, p)] = arg;
  }

  emitBlock(bessel_function_body(fnNode), vars, resultSlot, doneFlag);

  // emitBlock never emits a func.return, so the entry block always needs one.
  builder.setInsertionPointToEnd(&entry);
  Value rv = loadScalar(builder, loc, resultSlot);
  builder.create<func::ReturnOp>(loc, rv);
  return f;
}

void MLIRGen::emitBlock(const void *blockNode, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  if (!blockNode) return;
  for (size_t i = 0; i < bessel_block_num_stmts(blockNode); ++i)
    emitStmt(bessel_block_stmt_at(blockNode, i), vars, resultSlot, doneFlag);
}

// One statement. if / for / while bodies are statements too (not always blocks).
void MLIRGen::emitStmt(const void *stmt, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  if (!stmt) return;
  switch (bessel_stmt_kind(stmt)) {
    case STMT_RETURN:  emitReturn(stmt, vars, resultSlot, doneFlag); break;
    case STMT_IF:      emitIf(stmt, vars, resultSlot, doneFlag); break;
    case STMT_FOR:     emitFor(stmt, vars, resultSlot, doneFlag); break;
    case STMT_WHILE:   emitWhile(stmt, vars, resultSlot, doneFlag); break;
    case STMT_DOWHILE: emitDoWhile(stmt, vars, resultSlot, doneFlag); break;
    case STMT_ASSIGN:  emitAssign(stmt, vars); break;
    case STMT_DECL:    emitDecl(stmt, vars); break;
    case STMT_BLOCK: {
      llvm::StringMap<Value> inner = vars; // declarations end with the block
      emitBlock(stmt, inner, resultSlot, doneFlag);
      break;
    }
    default: break;
  }
}

Value MLIRGen::entryAlloca(MemRefType ty) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(entryBlock); // once per function, not per loop iteration
  return builder.create<memref::AllocaOp>(builder.getUnknownLoc(), ty);
}

MemRefType MLIRGen::arrayType(const void *d) {
  SmallVector<int64_t> shape;
  for (int k = 0; k < bessel_decl_rank(d); ++k) shape.push_back(bessel_decl_dim(d, k));
  return MemRefType::get(shape, convertTypeKind(bessel_decl_kind(d)));
}

// {{a, b}, {c, d}} -> one store per element
void MLIRGen::storeInitList(Value mem, const void *list, SmallVectorImpl<int64_t> &prefix,
                            llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  auto ty = cast<MemRefType>(mem.getType());
  for (size_t i = 0; i < bessel_initlist_num(list); ++i) {
    const void *item = bessel_initlist_item(list, i);
    prefix.push_back((int64_t)i);
    if (bessel_expr_kind(item) == EXPR_INITLIST) {
      storeInitList(mem, item, prefix, vars);
    } else {
      SmallVector<Value> idx;
      for (int64_t k : prefix) idx.push_back(builder.create<arith::ConstantIndexOp>(loc, k));
      builder.create<memref::StoreOp>(loc, coerce(builder, loc, buildExpr(item, vars), ty.getElementType()),
                                      mem, idx);
    }
    prefix.pop_back();
  }
}

// `real x = e;` (slot) or `complex m[2][2] = {...};` (array)
void MLIRGen::emitDecl(const void *d, llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  const char *name = bessel_assign_name(d);
  const void *init = bessel_assign_rhs(d);
  if (!name) return;
  if (bessel_decl_rank(d) > 0) {
    Value mem = entryAlloca(arrayType(d));
    if (init && bessel_expr_kind(init) == EXPR_INITLIST) {
      SmallVector<int64_t> prefix;
      storeInitList(mem, init, prefix, vars);
    }
    vars[name] = mem;
    return;
  }
  Type et = convertTypeKind(bessel_decl_kind(d));
  Value slot = entryAlloca(MemRefType::get({}, et));
  storeScalar(builder, loc, init ? coerce(builder, loc, buildExpr(init, vars), et) : zeroOf(builder, loc, et), slot);
  vars[name] = slot;
}

// a[i][j] -> memref of a and the index values
Value MLIRGen::arrayAccess(const void *e, llvm::StringMap<Value> &vars, SmallVectorImpl<Value> &indices) {
  Location loc = builder.getUnknownLoc();
  SmallVector<const void *> idx;
  while (bessel_expr_kind(e) == EXPR_INDEX) {
    idx.push_back(bessel_expr_index_idx(e));
    e = bessel_expr_index_base(e);
  }
  const char *name = bessel_expr_var(e);
  auto it = name ? vars.find(name) : vars.end();
  if (it == vars.end() || !isArray(it->second))
    llvm::report_fatal_error(llvm::Twine("indexing a name that is not an array: ") + (name ? name : "?"));
  for (auto r = idx.rbegin(); r != idx.rend(); ++r)
    indices.push_back(toIndex(builder, loc, buildExpr(*r, vars)));
  return it->second;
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
    emitStmt(bessel_if_then(s), thenVars, resultSlot, doneFlag);
    ensureYield(builder, thenBlk, loc);

    if (hasElse) {
      Block *elseBlk = &ifOp.getElseRegion().front();
      builder.setInsertionPointToStart(elseBlk);
      llvm::StringMap<Value> elseVars = vars;
      emitStmt(bessel_if_else(s), elseVars, resultSlot, doneFlag);
      ensureYield(builder, elseBlk, loc);
    }
  }
  builder.setInsertionPointAfter(ifOp);
}

// Counted loops `for (int k = a; k < b; k = k + c)` (k not written in the body,
// b not changed by it) become scf.for; every other loop (real / complex loop
// variable, other conditions or updates) becomes scf.while.
void MLIRGen::emitFor(const void *s, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  Location loc = builder.getUnknownLoc();
  llvm::StringMap<Value> loopVars = vars; // the init declaration is local to the loop

  const char *ivName = nullptr;
  const void *lo = nullptr, *up = nullptr;
  int inclusive = 0;
  int64_t stepVal = 1;
  if (bessel_for_counted(s, &ivName, &lo, &up, &inclusive, &stepVal)) {
    Value lb = toI64(builder, loc, buildExpr(lo, loopVars));
    Value ub = toI64(builder, loc, buildExpr(up, loopVars));
    if (inclusive)
      ub = builder.create<arith::AddIOp>(loc, ub, builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(1)));
    Value st = builder.create<arith::ConstantIndexOp>(loc, stepVal);

    // No iter_args: the done flag lives in memory, so nothing is loop-carried.
    auto loop = builder.create<scf::ForOp>(loc, toIndex(builder, loc, lb), toIndex(builder, loc, ub), st);
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(loop.getBody()); // body already ends in scf.yield
      loopVars[ivName] = builder.create<arith::IndexCastOp>(loc, builder.getI64Type(), loop.getInductionVar());

      // Skip the iteration if a return has already happened.
      auto guardIf = builder.create<scf::IfOp>(loc, notDone(builder, loc, doneFlag), false);
      Block *thenBlk = &guardIf.getThenRegion().front();
      builder.setInsertionPointToStart(thenBlk);
      emitStmt(bessel_for_body(s), loopVars, resultSlot, doneFlag);
      ensureYield(builder, thenBlk, loc);
    }
    builder.setInsertionPointAfter(loop);
    return;
  }

  // init; while (cond && !done) { body; update; }
  emitStmt(bessel_for_init(s), loopVars, resultSlot, doneFlag);
  auto whileOp = builder.create<scf::WhileOp>(loc, TypeRange{}, ValueRange{});
  builder.createBlock(&whileOp.getBefore());
  Value cond = bessel_for_cond(s) ? toBool(builder, loc, buildExpr(bessel_for_cond(s), loopVars))
                                  : constBool(builder, loc, true);
  builder.create<scf::ConditionOp>(loc, builder.create<arith::AndIOp>(loc, cond, notDone(builder, loc, doneFlag)),
                                   ValueRange{});
  builder.createBlock(&whileOp.getAfter());
  llvm::StringMap<Value> bodyVars = loopVars;
  emitStmt(bessel_for_body(s), bodyVars, resultSlot, doneFlag);
  emitStmt(bessel_for_update(s), loopVars, resultSlot, doneFlag);
  builder.create<scf::YieldOp>(loc);
  builder.setInsertionPointAfter(whileOp);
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
  emitStmt(bessel_while_body(s), loopVars, resultSlot, doneFlag);
  builder.create<scf::YieldOp>(loc);

  builder.setInsertionPointAfter(whileOp);
}

// do body while (cond);  ->  scf.while whose "before" region runs the body,
// then evaluates the condition.
void MLIRGen::emitDoWhile(const void *s, llvm::StringMap<Value> &vars, Value resultSlot, Value doneFlag) {
  Location loc = builder.getUnknownLoc();
  auto whileOp = builder.create<scf::WhileOp>(loc, TypeRange{}, ValueRange{});
  builder.createBlock(&whileOp.getBefore());
  llvm::StringMap<Value> loopVars = vars;
  emitStmt(bessel_while_body(s), loopVars, resultSlot, doneFlag);
  Value cond = toBool(builder, loc, buildExpr(bessel_while_cond(s), vars));
  builder.create<scf::ConditionOp>(loc, builder.create<arith::AndIOp>(loc, cond, notDone(builder, loc, doneFlag)),
                                   ValueRange{});
  builder.createBlock(&whileOp.getAfter());
  builder.create<scf::YieldOp>(loc);
  builder.setInsertionPointAfter(whileOp);
}

// x = e;  x += e;  a[i][j] -= e;  ... : store into the variable's memory
void MLIRGen::emitAssign(const void *s, llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  const void *lv = bessel_assign_lvalue(s);
  StringRef op = bessel_assign_op(s);
  Value rhs = buildExpr(bessel_assign_rhs(s), vars);

  Value mem;
  SmallVector<Value> indices;
  if (bessel_expr_kind(lv) == EXPR_INDEX) {
    mem = arrayAccess(lv, vars, indices);
  } else {
    const char *name = bessel_assign_name(s);
    auto it = name ? vars.find(name) : vars.end();
    if (it == vars.end() || !isSlot(it->second))
      llvm::report_fatal_error(llvm::Twine("assignment to a name that is not a local variable: ") +
                               (name ? name : "?"));
    mem = it->second;
  }
  if (op != "=") {
    Value cur = builder.create<memref::LoadOp>(loc, mem, indices);
    rhs = arithBinary(op == "+=" ? OP_ADD : op == "-=" ? OP_SUB : op == "*=" ? OP_MUL : OP_DIV, cur, rhs);
  }
  Type et = cast<MemRefType>(mem.getType()).getElementType();
  builder.create<memref::StoreOp>(loc, coerce(builder, loc, rhs, et), mem, indices);
}


static bool mentionsField(const void *e, llvm::StringMap<Value> &vars) {
  if (!e) return false;
  switch (bessel_expr_kind(e)) {
    case EXPR_VAR: {
      const char *n = bessel_expr_var(e);
      if (!n) return false;
      auto it = vars.find(n);
      return it != vars.end() && isa<FieldType>(it->second.getType());
    }
    case EXPR_BINARY:
      return mentionsField(bessel_expr_lhs(e), vars) || mentionsField(bessel_expr_rhs(e), vars);
    case EXPR_UNARY:
      return mentionsField(bessel_expr_operand(e), vars);
    case EXPR_ANNOT:
      return mentionsField(bessel_expr_annot_inner(e), vars);
    case EXPR_CALL: {
      const char *cn = bessel_expr_call_name(e);
      StringRef n = cn ? cn : "";
      if (n == "expectation" || n == "integrate") return false;
      for (size_t i = 0; i < bessel_expr_call_num_args(e); ++i)
        if (mentionsField(bessel_expr_call_arg(e, i), vars)) return true;
      return false;
    }
    default:
      return false;
  }
}

static void collectFields(const void *e, llvm::StringMap<Value> &vars,
                          SmallVectorImpl<std::string> &names) {
  if (!e) return;
  switch (bessel_expr_kind(e)) {
    case EXPR_VAR: {
      const char *n = bessel_expr_var(e);
      if (!n || !mentionsField(e, vars)) return;
      for (const std::string &s : names)
        if (s == n) return;
      names.push_back(n);
      return;
    }
    case EXPR_BINARY:
      collectFields(bessel_expr_lhs(e), vars, names);
      collectFields(bessel_expr_rhs(e), vars, names);
      return;
    case EXPR_UNARY:
      collectFields(bessel_expr_operand(e), vars, names);
      return;
    case EXPR_ANNOT:
      collectFields(bessel_expr_annot_inner(e), vars, names);
      return;
    case EXPR_CALL:
      for (size_t i = 0; i < bessel_expr_call_num_args(e); ++i)
        collectFields(bessel_expr_call_arg(e, i), vars, names);
      return;
    default:
      return;
  }
}


Value MLIRGen::buildFieldExpr(const void *e, llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  SmallVector<std::string> names;
  collectFields(e, vars, names);
  if (names.empty()) llvm::report_fatal_error("internal error: field expression without a field");

  // Pointwise arithmetic is component-wise (spec 2.1.3, 6.2): with fields of
  // arity k (and possibly arity-1 fields broadcast over the components) the
  // expression is evaluated once per component and the result has arity k.
  SmallVector<Value> inputs;
  SmallVector<Type> argTypes;
  SmallVector<int64_t> arities, firstArg;
  ArrayRef<int64_t> shape;
  int64_t arity = 1;
  for (const std::string &nm : names) {
    Value f = vars[nm];
    auto ft = cast<FieldType>(f.getType());
    if (inputs.empty()) shape = ft.getShape();
    else if (ft.getShape() != shape)
      llvm::report_fatal_error("fields in one expression must have the same grid");
    if (ft.getArity() > 1) {
      if (arity > 1 && arity != ft.getArity())
        llvm::report_fatal_error("fields of different arity in one expression");
      arity = ft.getArity();
    }
    firstArg.push_back((int64_t)argTypes.size());
    arities.push_back(ft.getArity());
    inputs.push_back(f);
    for (int64_t c = 0; c < ft.getArity(); ++c) argTypes.push_back(ft.getElementType());
  }

  Type placeholder = FieldType::get(builder.getContext(), builder.getF64Type(), arity, shape);
  auto pw = builder.create<PointwiseOp>(loc, placeholder, ValueRange(inputs));
  Type resultElem;
  {
    OpBuilder::InsertionGuard guard(builder);
    Region &region = pw.getBody();
    SmallVector<Location> locs(argTypes.size(), loc);
    Block *blk = region.empty() ? builder.createBlock(&region, region.end(), argTypes, locs)
                                : &region.front();
    builder.setInsertionPointToStart(blk);

    SmallVector<Value> results;
    for (int64_t c = 0; c < arity; ++c) {
      llvm::StringMap<Value> bodyVars = vars;
      for (size_t i = 0; i < names.size(); ++i) // now scalars -> no recursion
        bodyVars[names[i]] = blk->getArgument(firstArg[i] + (arities[i] > 1 ? c : 0));
      results.push_back(buildExpr(e, bodyVars));
    }
    resultElem = results.front().getType();
    for (Value r : results) resultElem = commonType(resultElem, r.getType());
    for (Value &r : results) r = coerce(builder, loc, r, resultElem);
    builder.create<YieldOp>(loc, ValueRange(results));
  }
  pw.getResult().setType(FieldType::get(builder.getContext(), resultElem, arity, shape));
  return pw.getResult();
}


Value MLIRGen::buildExpr(const void *e, llvm::StringMap<Value> &vars) {
  if (!e) llvm::report_fatal_error("buildExpr: null expression node");
  auto loc = builder.getUnknownLoc();
    // Whole-field arithmetic (e.g. abs(psi)^2) is evaluated point by point.
  // A bare field variable is NOT lifted: it is the field itself.
  if (bessel_expr_kind(e) != EXPR_VAR && mentionsField(e, vars))
    return buildFieldExpr(e, vars);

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
      if (auto it = vars.find(name); it != vars.end())
        return isSlot(it->second) ? loadScalar(builder, loc, it->second) : it->second;
      // Predefined names: the imaginary unit and named physical constants.
      if (name == "i") {
        auto re = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(0.0));
        auto im = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(1.0));
        return builder.create<complex::CreateOp>(loc, ComplexType::get(builder.getF64Type()), re, im);
      }
      double cv = 0.0;
      if (bessel_const_lookup(name.str().c_str(), &cv))
        return builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(cv));
      llvm::report_fatal_error(llvm::Twine("Unknown variable: ") + name);
    }
    case EXPR_ANNOT: { // `expr [unit]`: scale to SI
      Value x = buildExpr(bessel_expr_annot_inner(e), vars);
      double s = bessel_expr_annot_scale(e);
      if (s == 1.0) return x;
      Value k = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(s));
      Type ty = commonType(x.getType(), k.getType());
      x = coerce(builder, loc, x, ty);
      k = coerce(builder, loc, k, ty);
      if (isa<ComplexType>(ty)) return builder.create<complex::MulOp>(loc, x, k);
      return builder.create<arith::MulFOp>(loc, x, k);
    }
    case EXPR_BOOL: return constBool(builder, loc, bessel_expr_bool(e) != 0);
    case EXPR_INDEX: {
      SmallVector<Value> indices;
      Value mem = arrayAccess(e, vars, indices);
      return builder.create<memref::LoadOp>(loc, mem, indices);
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

  // expectation(H, psi) -> bessel.expectation %H, %psi {cell_volume = dV : f64}
  // Built generically (by op name) so it does not depend on the ODS builder signature.
  if (n == "expectation" && bessel_expr_call_num_args(c) == 2) {
     Value op = buildOperatorExpr(bessel_expr_call_arg(c, 0), vars);
    Value fld = buildExpr(bessel_expr_call_arg(c, 1), vars);

    Type resultType = cast<FieldType>(fld.getType()).getElementType();

    OperationState st(loc, "bessel.expectation");
    st.addOperands(ArrayRef<Value>{op, fld});
    st.addTypes(resultType);
    st.addAttribute(
        "cell_volume",
        builder.getF64FloatAttr(bessel_cell_volume(fe))
    );

    return builder.create(st)->getResult(0);
  }

    // integrate(<field expression>) -> bessel.integrate %f {cell_volume = dV : f64}
  if (n == "integrate" && bessel_expr_call_num_args(c) == 1) {
    Value fld = buildExpr(bessel_expr_call_arg(c, 0), vars);
    auto ft = dyn_cast<FieldType>(fld.getType());
    if (!ft) llvm::report_fatal_error("integrate(...) needs a field-valued argument");
    OperationState st(loc, "bessel.integrate");
    st.addOperands(fld);
    st.addTypes(ft.getElementType());
    st.addAttribute("cell_volume", builder.getF64FloatAttr(bessel_cell_volume(fe)));
    return builder.create(st)->getResult(0);
  }


  if (n == "exp" || n == "log" || n == "sqrt" || n == "pow" || n == "abs") {
    Value x = buildExpr(bessel_expr_call_arg(c, 0), vars);
    if (isa<FieldType>(x.getType()))
      llvm::report_fatal_error(llvm::Twine("'") + n + "(<field>)' needs a bessel.pointwise op, which is not generated yet");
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

  // The other predefined functions of spec 2.1.8.
  if (!funcTable.count(n) && bessel_expr_call_num_args(c) >= 1) {
    Value x = buildExpr(bessel_expr_call_arg(c, 0), vars);
    bool isC = isa<ComplexType>(x.getType());
    Value xr = isC ? x : coerce(builder, loc, x, f64);
    Type c64 = ComplexType::get(f64);
    if (bessel_expr_call_num_args(c) == 2) {
      Value y = coerce(builder, loc, buildExpr(bessel_expr_call_arg(c, 1), vars), f64);
      if (n == "atan2") return builder.create<math::Atan2Op>(loc, xr, y);
      if (n == "min" || n == "max") {
        Value lt = builder.create<arith::CmpFOp>(loc, n == "min" ? arith::CmpFPredicate::OLT : arith::CmpFPredicate::OGT, xr, y);
        return builder.create<arith::SelectOp>(loc, lt, xr, y);
      }
    }
    if (n == "floor") return builder.create<math::FloorOp>(loc, xr);
    if (n == "ceil") return builder.create<math::CeilOp>(loc, xr);
    if (n == "log10") return builder.create<math::Log10Op>(loc, xr);
    if (n == "sin") return isC ? (Value)builder.create<complex::SinOp>(loc, x) : (Value)builder.create<math::SinOp>(loc, xr);
    if (n == "cos") return isC ? (Value)builder.create<complex::CosOp>(loc, x) : (Value)builder.create<math::CosOp>(loc, xr);
    if (n == "tan") return isC ? (Value)builder.create<complex::TanOp>(loc, x) : (Value)builder.create<math::TanOp>(loc, xr);
    if (n == "tanh") return isC ? (Value)builder.create<complex::TanhOp>(loc, x) : (Value)builder.create<math::TanhOp>(loc, xr);
    if (n == "atan") return builder.create<math::AtanOp>(loc, xr);
    if (n == "real") return isC ? (Value)builder.create<complex::ReOp>(loc, f64, x) : xr;
    if (n == "imag") return isC ? (Value)builder.create<complex::ImOp>(loc, f64, x) : zeroOf(builder, loc, f64);
    if (n == "arg") return isC ? (Value)builder.create<complex::AngleOp>(loc, f64, x)
                               : (Value)builder.create<math::Atan2Op>(loc, zeroOf(builder, loc, f64), xr);
    if (n == "conj") return builder.create<complex::ConjOp>(loc, coerce(builder, loc, x, c64));
    if (n == "asin" || n == "acos" || n == "sinh" || n == "cosh") { // no MLIR 17 math op: call libm
      auto fn = module.lookupSymbol<func::FuncOp>(n);
      if (!fn) {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(module.getBody());
        fn = builder.create<func::FuncOp>(loc, n, builder.getFunctionType({f64}, {f64}));
        fn.setPrivate();
      }
      return builder.create<func::CallOp>(loc, fn, ValueRange{xr}).getResult(0);
    }
  }

  auto it = funcTable.find(n);
  if (it == funcTable.end())
    llvm::report_fatal_error(llvm::Twine("Call to unknown function: ") + n +
                             (n == "integrate" ? " (integrate(...) over a field is not generated yet)" : ""));
  func::FuncOp f = it->second;
  FunctionType fnTy = f.getFunctionType();

  size_t nargs = bessel_expr_call_num_args(c);
  if (nargs != fnTy.getNumInputs())
    llvm::report_fatal_error(llvm::Twine("Wrong argument count in call to ") + n);

  SmallVector<Value> args;
  for (size_t i = 0; i < nargs; ++i) {
    const void *a = bessel_expr_call_arg(c, i);
    if (isa<MemRefType>(fnTy.getInput(i))) { // array argument: pass the array itself
      const char *an = bessel_expr_var(a);
      auto it2 = an ? vars.find(an) : vars.end();
      if (it2 == vars.end() || !isArray(it2->second))
        llvm::report_fatal_error(llvm::Twine("an array argument of ") + n + " must be an array");
      args.push_back(it2->second);
      continue;
    }
    args.push_back(coerce(builder, loc, buildExpr(a, vars), fnTy.getInput(i)));
  }
  return builder.create<func::CallOp>(loc, f, args).getResult(0);
}

Value MLIRGen::buildBinary(const void *b, llvm::StringMap<Value> &vars) {
  Value lhs = buildExpr(bessel_expr_lhs(b), vars);
  Value rhs = buildExpr(bessel_expr_rhs(b), vars);
  if (isa<FieldType>(lhs.getType()) || isa<FieldType>(rhs.getType()))
    llvm::report_fatal_error("arithmetic on whole fields needs a bessel.pointwise op, which is not generated yet");
  return arithBinary(bessel_expr_binop(b), lhs, rhs);
}

// The arithmetic of a binary operator on two scalar values (also used by +=, ...).
Value MLIRGen::arithBinary(int op, Value lhs, Value rhs) {
  auto loc = builder.getUnknownLoc();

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
    // Operators must be typed like the field they act on (e.g. <complex<f64>, 1>),
    // otherwise the expectation / eigensolve verifiers reject them.
    auto opTy = OperatorType::get(builder.getContext(),
                                  fieldElemTy ? fieldElemTy : builder.getF64Type(), fieldArity);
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
    if (n == "potential") {
      // potential(V) of a real field V, or of any real scalar expression of
      // the coordinates (spec 6.2: "a real-valued field or function"), which
      // is evaluated at every grid point.
      const void *arg = bessel_expr_call_arg(e, 0);
      Value v;
      if (bessel_expr_kind(arg) == EXPR_VAR) {
        const char *an = bessel_expr_var(arg);
        auto it = an ? vars.find(an) : vars.end();
        if (it != vars.end())
          if (auto ft = dyn_cast<FieldType>(it->second.getType()))
            if (ft.getElementType().isF64() && ft.getArity() == 1) v = it->second;
      }
      if (!v) {
        SmallVector<int64_t> shape;
        for (size_t a = 0; a < bessel_num_axes(fe); ++a) shape.push_back(bessel_axis_points(fe, a));
        if (shape.empty()) shape.push_back(1);
        Type gridTy = FieldType::get(builder.getContext(), builder.getF64Type(), 1, shape);
        const void *coeffs[1] = {arg};
        v = buildPotentialField(coeffs, gridTy, vars);
      }
      return builder.create<PotentialOp>(loc, opTy, v);
    }
    if (n == "momentum") return builder.create<MomentumOp>(loc, opTy, builder.getI64IntegerAttr((int64_t)bessel_num_axes(fe)));
    if (n == "position") return builder.create<PositionOp>(loc, opTy, builder.getI64IntegerAttr((int64_t)bessel_num_axes(fe)));
    if (n == "commutator") {
      Value a = buildOperatorExpr(bessel_expr_call_arg(e, 0), vars);
      Value b = buildOperatorExpr(bessel_expr_call_arg(e, 1), vars);
      return builder.create<CommutatorOp>(loc, a.getType(), a, b);
    }
    if (n == "sigma_x") return builder.create<SigmaXOp>(loc, opTy);
    if (n == "sigma_y") return builder.create<SigmaYOp>(loc, OperatorType::get(builder.getContext(), ComplexType::get(builder.getF64Type()), 2));
    if (n == "sigma_z") return builder.create<SigmaZOp>(loc, opTy);
  }

    // "operator Sz = sigma_z;"  (no parentheses)
  if (bessel_expr_kind(e) == EXPR_VAR) {
    const char *vn = bessel_expr_var(e);
    StringRef n = vn ? vn : "";
    // a declared operator, or `operator U = R;` with a k x k global array R
    if (vars.count(n) && isa<OperatorType>(vars[n].getType())) return vars[n];
    if (vars.count(n) && globalArrays.count(n)) return matrixOperator(n);
    if (!vars.count(n)) {
      auto opTy = OperatorType::get(builder.getContext(),
                                    fieldElemTy ? fieldElemTy : builder.getF64Type(), fieldArity);
      if (n == "sigma_x") return builder.create<SigmaXOp>(loc, opTy);
      if (n == "sigma_y") return builder.create<SigmaYOp>(loc, OperatorType::get(builder.getContext(), ComplexType::get(builder.getF64Type()), 2));
      if (n == "sigma_z") return builder.create<SigmaZOp>(loc, opTy);
    }
  }

  
  // -A = (-1) * A
  if (bessel_expr_kind(e) == EXPR_UNARY && bessel_expr_unop(e) == 0) {
    Value a = buildOperatorExpr(bessel_expr_operand(e), vars);
    if (isa<OperatorType>(a.getType()))
      return builder.create<ScaleLeftOp>(loc, a.getType(),
                                         builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(-1.0)), a);
  }

  if (bessel_expr_kind(e) == EXPR_BINARY) {
    Value lhs = buildOperatorExpr(bessel_expr_lhs(e), vars);
    Value rhs = buildOperatorExpr(bessel_expr_rhs(e), vars);
    bool lo = isa<OperatorType>(lhs.getType()), ro = isa<OperatorType>(rhs.getType());
    if (!lo && !ro) return arithBinary(bessel_expr_binop(e), lhs, rhs); // scalar part, e.g. 0.5 * hbar
    Type ty = lo ? lhs.getType() : rhs.getType();
    switch (bessel_expr_binop(e)) {
      case OP_ADD: return builder.create<AddOperatorOp>(loc, ty, lhs, rhs);
      case OP_SUB: return builder.create<SubOperatorOp>(loc, ty, lhs, rhs);
      case OP_MUL: {
        if (lo && ro) return builder.create<ComposeOp>(loc, ty, lhs, rhs);
        // c * A and A * c scale A (spec 2.1.12)
        Value sc = lo ? rhs : lhs;
        if (!isa<ComplexType>(sc.getType())) sc = coerce(builder, loc, sc, builder.getF64Type());
        auto ot = cast<OperatorType>(ty);
        if (isa<ComplexType>(sc.getType()))
          ty = OperatorType::get(builder.getContext(), sc.getType(), ot.getArity());
        if (ro) return builder.create<ScaleLeftOp>(loc, ty, sc, rhs);
        return builder.create<ScaleRightOp>(loc, ty, lhs, sc);
      }
      default: break;
    }
  }
  return buildExpr(e, vars);
}

// `operator U = R;` with a k x k global array R of constants -> bessel.matrix
Value MLIRGen::matrixOperator(StringRef name) {
  const void *d = globalArrays.lookup(name);
  int64_t k = bessel_decl_dim(d, 0);
  if (bessel_decl_rank(d) != 2 || bessel_decl_dim(d, 1) != k)
    llvm::report_fatal_error(llvm::Twine("operator from '") + name + "': the array must be k x k");
  SmallVector<double> re(k * k, 0.0), im(k * k, 0.0);
  const void *init = bessel_assign_rhs(d);
  for (int64_t r = 0; init && r < (int64_t)bessel_initlist_num(init); ++r)
    for (int64_t c = 0; c < (int64_t)bessel_initlist_num(bessel_initlist_item(init, r)); ++c)
      if (!bessel_const_eval(bessel_initlist_item(bessel_initlist_item(init, r), c), &re[r * k + c], &im[r * k + c]))
        llvm::report_fatal_error(llvm::Twine("operator from '") + name + "': entries must be constants");
  Type et = fieldElemTy ? fieldElemTy : builder.getF64Type();
  for (double v : im)
    if (v != 0.0) et = ComplexType::get(builder.getF64Type());
  return builder.create<MatrixOp>(builder.getUnknownLoc(), OperatorType::get(builder.getContext(), et, k),
                                  builder.getDenseF64ArrayAttr(re), builder.getDenseF64ArrayAttr(im));
}

//===----------------------------------------------------------------------===//
// Top-level program: globals, module attributes, @bessel_main
//===----------------------------------------------------------------------===//

void MLIRGen::bindGlobals(llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  for (const GlobalConst &g : globals) {
    if (g.kind == 0)
      vars[g.name] = builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr((int64_t)g.value));
    else if (g.kind == 2)
      vars[g.name] = builder.create<complex::CreateOp>(loc, ComplexType::get(builder.getF64Type()),
                         builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(g.value)),
                         builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(g.im)));
    else if (g.kind == 3)
      vars[g.name] = constBool(builder, loc, g.value != 0.0);
    else
      vars[g.name] = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(g.value));
  }
  // Global arrays: a copy in each function, filled from the initializer.
  for (auto &ga : globalArrays) {
    Value mem = entryAlloca(arrayType(ga.second));
    const void *init = bessel_assign_rhs(ga.second);
    if (init && bessel_expr_kind(init) == EXPR_INITLIST) {
      SmallVector<int64_t> prefix;
      storeInitList(mem, init, prefix, vars);
    }
    vars[ga.first()] = mem;
  }
}

// module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [-10.0 : f64], bessel.step = [0.05 : f64]}
void MLIRGen::emitModuleAttrs() {
  size_t nAxes = bessel_num_axes(fe);
  if (nAxes == 0) return;
  SmallVector<Attribute> lo, step;
  for (size_t a = 0; a < nAxes; ++a) {
    lo.push_back(builder.getF64FloatAttr(bessel_axis_lo(fe, a)));
    step.push_back(builder.getF64FloatAttr(bessel_axis_step(fe, a)));
  }
  module->setAttr("bessel.hbar", builder.getF64FloatAttr(bessel_hbar(fe)));
  module->setAttr("bessel.lo", builder.getArrayAttr(lo));
  module->setAttr("bessel.step", builder.getArrayAttr(step));
}

// Name of the field the equation governs, if it has been declared.
static const char *governedField(const BesselFrontend *fe, llvm::StringMap<Value> &vars) {
  if (const char *g = bessel_governed_field(fe))
    if (vars.count(g)) return g;
  // The sema record may not name a governed field (e.g. for TISE): fall back
  // to the only field value in scope.
  const char *found = nullptr;
  int count = 0;
  for (auto &kv : vars)
    if (isa<FieldType>(kv.second.getType())) { found = kv.first().data(); ++count; }
  return count == 1 ? found : nullptr;
}

void MLIRGen::emitMain() {
  Location loc = builder.getUnknownLoc();

  bool hasPhysics = false;
  for (size_t i = 0; i < bessel_module_num_items(fe); ++i)
    if (bessel_item_kind(bessel_module_item_at(fe, i)) != BESSEL_ITEM_OTHER) { hasPhysics = true; break; }
  if (!hasPhysics) return;

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(module.getBody());
  auto mainFn = builder.create<func::FuncOp>(loc, "bessel_main", builder.getFunctionType({}, {}));
  Block *entry = mainFn.addEntryBlock();
  entryBlock = entry;
  builder.setInsertionPointToStart(entry);

  llvm::StringMap<Value> vars;
  bindGlobals(vars);
  // Operators are typed like the field the equation governs (psi : complex),
  // not like the last field that happened to get an `initial` (V : real).
  fieldElemTy = builder.getF64Type();
  fieldArity = 1;
  {
    const char *opField = bessel_governed_field(fe);
    for (size_t i = 0; !opField && i < bessel_module_num_items(fe); ++i) {
      const void *it = bessel_module_item_at(fe, i);
      if (bessel_item_kind(it) == BESSEL_ITEM_FIELD) opField = bessel_phys_name(it);
    }
    if (opField) {
      auto ft = cast<FieldType>(fieldTypeFor(opField));
      fieldElemTy = ft.getElementType();
      fieldArity = ft.getArity();
    }
  }

  // Fields with no `initial` (e.g. the unknown of an eigenproblem) start as zero fields.
  llvm::StringMap<bool> hasInitial;
  for (size_t i = 0; i < bessel_module_num_items(fe); ++i) {
    const void *it = bessel_module_item_at(fe, i);
    if (bessel_item_kind(it) == BESSEL_ITEM_INITIAL)
      if (const char *n = bessel_phys_name(it)) hasInitial[n] = true;
  }
  SmallVector<const void *> deferredObservables;
  // Boundary / equation / evolve use the field and the operator, so they run
  // after all declarations, whatever their position in the source file.
  SmallVector<const void *> lateItems;

  for (size_t i = 0; i < bessel_module_num_items(fe); ++i) {
    const void *item = bessel_module_item_at(fe, i);
    switch (bessel_item_kind(item)) {
      case BESSEL_ITEM_FIELD: {
        const char *name = bessel_phys_name(item);
        if (name && !hasInitial.count(name))
          vars[name] = builder.create<AllocOp>(loc, fieldTypeFor(name));
        break;
      }
      case BESSEL_ITEM_INITIAL:  emitInitial(item, vars); break;
      case BESSEL_ITEM_OPERATOR: {
        const char *name = bessel_phys_name(item);
        if (name) vars[name] = buildOperatorExpr(bessel_phys_expr(item), vars);
        break;
      }
      case BESSEL_ITEM_BOUNDARY:
      case BESSEL_ITEM_EQUATION:
      case BESSEL_ITEM_EVOLVE:   lateItems.push_back(item); break;
      // Observables are emitted after everything else so they see the final
      // field (e.g. the eigenstate), whatever their position in the source.
      case BESSEL_ITEM_OBSERVABLE: deferredObservables.push_back(item); break;
      default: break; // field declarations carry no IR of their own
    }
  }

  // Boundary ops modify the field in place, so they must come before the
  // equation / evolve that consumes it. The program has one boundary
  // condition (that of the solved field), so it is emitted once, however many
  // boundary declarations the source has.
  for (const void *item : lateItems)
    if (bessel_item_kind(item) == BESSEL_ITEM_BOUNDARY) { emitBoundary(vars); break; }

  // Spec 3.4.7: scalar observables are computed at "from" AND at "to". Emit them
  // once before the time evolution too (field observables are written once, at the end).
  bool hasEvolve = false;
  for (const void *item : lateItems)
    if (bessel_item_kind(item) == BESSEL_ITEM_EVOLVE) hasEvolve = true;
  if (hasEvolve) {
    for (const void *item : deferredObservables) {
      const void *ex = bessel_phys_expr(item);
      const char *name = bessel_phys_name(item);
      if (!ex || bessel_observable_is_field(fe, name) != 0) continue; // scalars only
      Value v = buildExpr(ex, vars);
      builder.create<OutputOp>(loc, v, builder.getStringAttr(name ? name : "observable"));
    }
  }
  for (const void *item : lateItems) {
    switch (bessel_item_kind(item)) {
      case BESSEL_ITEM_EQUATION: emitEquation(item, vars); break;
      case BESSEL_ITEM_EVOLVE:   emitEvolve(item, vars); break;
      default: break;
    }
  }

  // observable energy = expectation(H, psi);  ->  %r = bessel.expectation ...; bessel.output %r {observable = "energy"}
  for (const void *item : deferredObservables) {
    const char *name = bessel_phys_name(item);
    Value v = buildExpr(bessel_phys_expr(item), vars);
    builder.create<OutputOp>(loc, v, builder.getStringAttr(name ? name : "observable"));
  }

  builder.create<func::ReturnOp>(loc);
}

// Field type from the `field psi : complex;` declaration plus the real grid:
// one extent per axis (e.g. [401] for -10..10 step 0.05).
Type MLIRGen::fieldTypeFor(const char *name) {
  int sk = bessel_field_scalar_kind(fe, name);
  int ar = bessel_field_arity(fe, name);
  SmallVector<int64_t> shape;
  for (size_t a = 0; a < bessel_num_axes(fe); ++a) shape.push_back(bessel_axis_points(fe, a));
  if (shape.empty()) shape.push_back(1);
  return FieldType::get(builder.getContext(), convertTypeKind(sk < 0 ? 1 : sk), ar > 0 ? ar : 1, shape);
}

void MLIRGen::emitInitial(const void *p, llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  const char *fname = bessel_phys_name(p);

  // This field's own type (V is real even though psi is complex).
  auto fieldTy = cast<FieldType>(fieldTypeFor(fname));
  Type elemTy = fieldTy.getElementType();

  auto pw = builder.create<PointwiseOp>(loc, fieldTy, ValueRange{});

  {
    OpBuilder::InsertionGuard guard(builder);
    // The PointwiseOp builder leaves its body region empty: create the block
    // (no block arguments, since the initial condition has no field operands).
    Region &bodyRegion = pw.getBody();
    Block *bodyBlk = bodyRegion.empty() ? builder.createBlock(&bodyRegion) : &bodyRegion.front();
    builder.setInsertionPointToStart(bodyBlk);

    // bessel.coord is "the coordinate of the current grid point", so it lives
    // inside the body. Bind both the domain name and the initial's parameter name.
    llvm::StringMap<Value> bodyVars = vars;
    for (size_t a = 0; a < bessel_num_axes(fe); ++a) {
      Value c = builder.create<CoordOp>(loc, builder.getF64Type(), builder.getI64IntegerAttr((int64_t)a));
      if (const char *an = bessel_axis_name(fe, a)) bodyVars[an] = c;
      if ((int64_t)a < bessel_phys_rank(p))
        if (const char *cn = bessel_phys_coord_name(p, a)) bodyVars[cn] = c;
    }

    SmallVector<Value> yields;
    if (bessel_phys_is_list(p)) {
      for (size_t i = 0; i < bessel_phys_num_list_items(p); ++i)
        yields.push_back(coerce(builder, loc, buildExpr(bessel_phys_list_item(p, i), bodyVars), elemTy));
    } else {
      yields.push_back(coerce(builder, loc, buildExpr(bessel_phys_expr(p), bodyVars), elemTy));
    }
    builder.create<YieldOp>(loc, yields);
  }
  if (fname) vars[fname] = pw.getResult();
}

// boundary psi { dirichlet(0.0); }  ->  bessel.dirichlet %psi {value = 0.0 : f64} : <field type>
// Likewise bessel.periodic and bessel.absorbing. Built by op name so it does
// not depend on the ODS builder signatures; the op verifier checks the shape.
void MLIRGen::emitBoundary(llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  int kind = bessel_boundary_kind(fe);
  if (kind == 0) return;

  const char *fname = bessel_boundary_field(fe);
  if (!fname || !vars.count(fname)) fname = governedField(fe, vars);
  if (!fname) llvm::report_fatal_error("boundary: cannot find the field it applies to");
  Value field = vars[fname];

  const char *opName = kind == 1 ? "bessel.periodic" : kind == 2 ? "bessel.dirichlet" : "bessel.absorbing";
  OperationState st(loc, opName);
  st.addOperands(field);
 if (kind == 2) {
    st.addAttribute(
        "value",
        builder.getF64FloatAttr(bessel_boundary_value(fe))
    );
} else if (kind == 3) {
    st.addAttribute("width", builder.getF64FloatAttr(bessel_boundary_width(fe)));
    st.addAttribute("strength", builder.getF64FloatAttr(bessel_boundary_strength(fe)));
  }
  builder.create(st); // in-place op: it has no result, `field` stays the same value
}

// equation TISE: ...  ->  bessel.eigensolve. TDSE / GPE are driven by `evolve`.
void MLIRGen::emitEquation(const void *p, llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  const char *cls = bessel_phys_equation(p);
  if (!cls || !llvm::StringRef(cls).equals_insensitive("TISE")) return;

  const char *fname = governedField(fe, vars);
  if (!fname) {
    std::string seen;
    for (auto &kv : vars) seen += (seen.empty() ? "" : ", ") + kv.first().str();
    const char *g = bessel_governed_field(fe);
    llvm::report_fatal_error(llvm::Twine("equation TISE: cannot find the governed field (sema says '") +
                             (g ? g : "<none>") + "'; names in scope: " + seen + ")");
  }
  Value field = vars[fname];
  auto fty = cast<FieldType>(field.getType());

  // Build H from the classified terms of the equation itself (spec 6.4),
  // the same way emitEvolve does, instead of guessing a declared operator:
  //   c * laplacian(psi)  ->  bessel.kinetic with mass m = -hbar^2 / (2c)
  //   potential terms     ->  bessel.potential of their summed field
  double kinetic = 0.0;
  SmallVector<const void *> potCoeffs;
  for (size_t i = 0; i < bessel_num_eq_terms(fe); ++i) {
    int kind = bessel_eq_term_kind(fe, i);
    if (kind == BESSEL_TERM_KINETIC)
      kinetic += bessel_eq_term_value(fe, i);
    else if (kind == BESSEL_TERM_POTENTIAL) {
      if (const void *c = bessel_eq_term_coeff(fe, i)) potCoeffs.push_back(c);
    }
  }
  if (!(kinetic < 0.0))
    llvm::report_fatal_error("equation TISE: the coefficient of laplacian(psi) must be negative");
  double hbar = bessel_hbar(fe);
  double mass = -(hbar * hbar) / (2.0 * kinetic);

  Type f64 = builder.getF64Type();
  auto opTy = OperatorType::get(builder.getContext(), fty.getElementType(), fty.getArity());
  Value m = builder.create<arith::ConstantOp>(loc, builder.getF64FloatAttr(mass));
  Value op = builder.create<KineticOp>(loc, opTy, m);
  if (Value pot = buildPotentialField(potCoeffs, fty, vars)) {
    Value vop = builder.create<PotentialOp>(loc, opTy, pot);
    op = builder.create<AddOperatorOp>(loc, opTy, op, vop);
  }

  DictionaryAttr stencil = builder.getDictionaryAttr({
      builder.getNamedAttr("equation", builder.getStringAttr("TISE")),
      builder.getNamedAttr("kinetic", builder.getF64FloatAttr(kinetic)),
  });
  auto es = builder.create<EigensolveOp>(loc, fty, f64, op, field,
                                         builder.getStringAttr("TISE"), stencil);
  vars[fname] = es.getEigenstate();
  vars["E"] = es.getEigenvalue();
}

// Default Picard settings for the GPE (spec 3.5.6). They are passed to the
// code generation through the evolve op's stencil dictionary, so a later
// change of policy only touches these two lines.
static constexpr double kPicardTolDefault = 1e-10;   // on max_j |u(k+1) - u(k)|
static constexpr int64_t kPicardMaxIterDefault = 50; // per time step

// V(x) = sum of the potential coefficients, one real value per grid point:
//   %V = bessel.pointwise(%f1, ...) { coords, coefficient exprs, sum, yield }
// Coordinates are bessel.coord of the current point; every field a
// coefficient mentions (e.g. V in V * psi) is an input of the pointwise op.
Value MLIRGen::buildPotentialField(llvm::ArrayRef<const void *> coeffs,
                                   Type fieldTy, llvm::StringMap<Value> &vars) {
  if (coeffs.empty())
    return Value();
  Location loc = builder.getUnknownLoc();
  auto fty = cast<FieldType>(fieldTy);
  Type f64 = builder.getF64Type();

  SmallVector<std::string> names;
  for (const void *c : coeffs)
    collectFields(c, vars, names);

  SmallVector<Value> inputs;
  SmallVector<Type> argTypes;
  for (const std::string &nm : names) {
    Value f = vars[nm];
    auto ft = cast<FieldType>(f.getType());
    if (ft.getArity() != 1)
      llvm::report_fatal_error(llvm::Twine("evolve: the potential uses the "
                                           "multi-component field '") + nm +
                               "', which is not supported");
    if (ft.getShape() != fty.getShape())
      llvm::report_fatal_error(llvm::Twine("evolve: field '") + nm +
                               "' in the potential is on a different grid");
    inputs.push_back(f);
    argTypes.push_back(ft.getElementType());
  }

  auto potTy = FieldType::get(builder.getContext(), f64, 1, fty.getShape());
  auto pw = builder.create<PointwiseOp>(loc, potTy, ValueRange(inputs));
  {
    OpBuilder::InsertionGuard guard(builder);
    Region &region = pw.getBody();
    SmallVector<Location> locs(argTypes.size(), loc);
    Block *blk = builder.createBlock(&region, region.end(), argTypes, locs);
    builder.setInsertionPointToStart(blk);

    llvm::StringMap<Value> bodyVars = vars;
    for (size_t a = 0; a < bessel_num_axes(fe); ++a) {
      Value c = builder.create<CoordOp>(loc, f64, builder.getI64IntegerAttr((int64_t)a));
      if (const char *an = bessel_axis_name(fe, a)) bodyVars[an] = c;
    }
    for (size_t i = 0; i < names.size(); ++i)
      bodyVars[names[i]] = blk->getArgument(i); // scalars: no re-lifting

    Value sum;
    for (const void *c : coeffs) {
      Value v = buildExpr(c, bodyVars);
      if (isa<ComplexType>(v.getType())) // semantic analysis guarantees a real value
        v = builder.create<complex::ReOp>(loc, f64, v);
      v = coerce(builder, loc, v, f64);
      sum = sum ? builder.create<arith::AddFOp>(loc, sum, v).getResult() : v;
    }
    builder.create<YieldOp>(loc, ValueRange(sum));
  }
  return pw.getResult();
}

// evolve psi { from a; to b; step s; }  ->
//   %V    = bessel.pointwise ... (sum of potential coefficients, if any)
//   %next = bessel.evolve %psi potential(%V : ...) {equation, from, to, step,
//             stencil = {kinetic, hbar, nsteps [, nonlinear, picard_*]}}
// The equation itself comes from the classified terms of semantic analysis
// (spec 6.4), so `H(psi)` with `operator H = kinetic(m) + potential(V)` and
// the explicit form produce the same op.
void MLIRGen::emitEvolve(const void *p, llvm::StringMap<Value> &vars) {
  Location loc = builder.getUnknownLoc();
  const char *fname = bessel_phys_name(p);
  if (!fname || !vars.count(fname)) fname = governedField(fe, vars);
  if (!fname) llvm::report_fatal_error("evolve: cannot find the field to evolve");
  Value field = vars[fname];
  auto fty = cast<FieldType>(field.getType());

  // Time span in SI units from semantic analysis.
  double t0 = bessel_time_t0(fe), t1 = bessel_time_t1(fe), dt = bessel_time_dt(fe);
  const char *eqc = bessel_equation_class(fe);
  StringRef eq = eqc ? eqc : "TDSE";
  bool isGPE = eq == "GPE";

  // Classified equation terms.
  double kinetic = 0.0, nonlinear = 0.0;
  int nKinetic = 0, nNonlinear = 0;
  SmallVector<const void *> potCoeffs;
  for (size_t i = 0; i < bessel_num_eq_terms(fe); ++i) {
    switch (bessel_eq_term_kind(fe, i)) {
      case BESSEL_TERM_KINETIC:
        kinetic += bessel_eq_term_value(fe, i);
        ++nKinetic;
        break;
      case BESSEL_TERM_POTENTIAL:
        if (const void *c = bessel_eq_term_coeff(fe, i)) potCoeffs.push_back(c);
        break;
      case BESSEL_TERM_NONLINEAR:
        nonlinear += bessel_eq_term_value(fe, i);
        ++nNonlinear;
        break;
      default:
        break;
    }
  }
  if (nKinetic == 0 || kinetic == 0.0)
    llvm::report_fatal_error("evolve: the equation has no (non-zero) kinetic term");
  if (isGPE && nNonlinear == 0)
    llvm::report_fatal_error("evolve: a GPE needs a nonlinear term g*abs(psi)^2*psi");

  Value potential = buildPotentialField(potCoeffs, fty, vars);

  long nsteps = bessel_time_nsteps(fe);
  if (nsteps <= 0) nsteps = std::lround((t1 - t0) / dt);

  SmallVector<NamedAttribute> entries = {
      builder.getNamedAttr("from", builder.getF64FloatAttr(t0)),
      builder.getNamedAttr("to", builder.getF64FloatAttr(t1)),
      builder.getNamedAttr("step", builder.getF64FloatAttr(dt)),
      builder.getNamedAttr("kinetic", builder.getF64FloatAttr(kinetic)),
      builder.getNamedAttr("hbar", builder.getF64FloatAttr(bessel_time_hbar(fe))),
      builder.getNamedAttr("nsteps", builder.getI64IntegerAttr((int64_t)nsteps)),
  };
  if (isGPE) {
    entries.push_back(builder.getNamedAttr("nonlinear", builder.getF64FloatAttr(nonlinear)));
    entries.push_back(builder.getNamedAttr("picard_tol", builder.getF64FloatAttr(kPicardTolDefault)));
    entries.push_back(builder.getNamedAttr("picard_max_iter", builder.getI64IntegerAttr(kPicardMaxIterDefault)));
  }
  DictionaryAttr stencil = builder.getDictionaryAttr(entries);

  auto evOp = builder.create<EvolveOp>(
      loc, fty, field, potential, builder.getStringAttr(eq),
      builder.getF64FloatAttr(t0), builder.getF64FloatAttr(t1), builder.getF64FloatAttr(dt),
      stencil);
  vars[fname] = evOp.getResult();
}