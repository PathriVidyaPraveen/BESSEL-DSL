#ifndef BESSEL_MLIRGEN_H
#define BESSEL_MLIRGEN_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringMap.h"

#include <string>
#include <vector>

// Include the C-header directly. It has its own extern "C" block.
#include "bessel_frontend.h"

namespace bessel {

class MLIRGen {
public:
  explicit MLIRGen(mlir::MLIRContext &ctx);
  mlir::ModuleOp generate(const BesselFrontend *fe);

private:
  mlir::OpBuilder builder;
  mlir::ModuleOp module;
  llvm::StringMap<mlir::func::FuncOp> funcTable;
  mlir::Value buildFieldExpr(const void *exprNode, llvm::StringMap<mlir::Value> &vars);


  const BesselFrontend *fe = nullptr;

  // Global `real x = <const>;` declarations. Materialized as
  // arith.constant at the top of every function and @bessel_main.
  struct GlobalConst {
    std::string name;
    int kind; // 0 = int, 1 = real, 2 = complex, 3 = bool
    double value;
    double im; // imaginary part of a complex global
  };
  std::vector<GlobalConst> globals;
  // Global arrays (`complex R[2][2] = {...};`) by name: declaration nodes.
  llvm::StringMap<const void *> globalArrays;
  // Entry block of the function being emitted; locals are allocated there.
  mlir::Block *entryBlock = nullptr;

  // Element type / arity of the field being declared; operators are typed to match.
  mlir::Type fieldElemTy;
  int64_t fieldArity = 1;

  mlir::func::FuncOp emitFunction(const void *fnNode);
  void emitBlock(const void *blockNode, llvm::StringMap<mlir::Value> &vars,
                 mlir::Value resultSlot, mlir::Value doneFlag);
  void emitStmt(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
                mlir::Value resultSlot, mlir::Value doneFlag);
  void emitDecl(const void *declNode, llvm::StringMap<mlir::Value> &vars);
  void emitDoWhile(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
                   mlir::Value resultSlot, mlir::Value doneFlag);
  mlir::Value entryAlloca(mlir::MemRefType ty);
  mlir::MemRefType arrayType(const void *declNode);
  void storeInitList(mlir::Value mem, const void *list,
                     llvm::SmallVectorImpl<int64_t> &prefix,
                     llvm::StringMap<mlir::Value> &vars);
  // a[i][j] -> the array's memref and the index values
  mlir::Value arrayAccess(const void *indexExpr, llvm::StringMap<mlir::Value> &vars,
                          llvm::SmallVectorImpl<mlir::Value> &indices);

  mlir::Value buildExpr(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value buildBinary(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value arithBinary(int op, mlir::Value lhs, mlir::Value rhs);
  mlir::Value buildCall(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value buildOperatorExpr(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value matrixOperator(llvm::StringRef arrayName);

  void emitReturn(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
                  mlir::Value resultSlot, mlir::Value doneFlag);
  void emitIf(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
              mlir::Value resultSlot, mlir::Value doneFlag);
  void emitFor(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
               mlir::Value resultSlot, mlir::Value doneFlag);
  void emitWhile(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
                 mlir::Value resultSlot, mlir::Value doneFlag);
  void emitAssign(const void *stmtNode, llvm::StringMap<mlir::Value> &vars);

  // Top-level (physics) program -> func.func @bessel_main().
  void bindGlobals(llvm::StringMap<mlir::Value> &vars);
  void emitModuleAttrs();
  void emitMain();
  mlir::Type fieldTypeFor(const char *name);
  void emitInitial(const void *item, llvm::StringMap<mlir::Value> &vars);
  void emitBoundary(llvm::StringMap<mlir::Value> &vars);
  void emitEquation(const void *item, llvm::StringMap<mlir::Value> &vars);
  void emitEvolve(const void *item, llvm::StringMap<mlir::Value> &vars);
  // Sum of the potential-term coefficients of the equation as one real field
  // (a bessel.pointwise over the grid of `fieldTy`); null if there are none.
  mlir::Value buildPotentialField(llvm::ArrayRef<const void *> coeffs, mlir::Type fieldTy,
                                  llvm::StringMap<mlir::Value> &vars);

  mlir::Type convertTypeKind(int kind);
};

} // namespace bessel

#endif // BESSEL_MLIRGEN_H