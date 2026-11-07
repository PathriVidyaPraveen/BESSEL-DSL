#ifndef BESSEL_MLIRGEN_H
#define BESSEL_MLIRGEN_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringMap.h"

<<<<<<< HEAD
#include <string>
#include <vector>

=======
>>>>>>> dce4eef590204580939accf08854fbff8415efbb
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

<<<<<<< HEAD
  const BesselFrontend *fe = nullptr;

  // Global `real x = <const>;` declarations. They are materialized as
  // arith.constant at the top of every function (and of @bessel_main).
  struct GlobalConst {
    std::string name;
    int kind; // 0 = int, 1 = real
    double value;
  };
  std::vector<GlobalConst> globals;

  // Element type / arity of the field being declared; operators are typed to match.
  mlir::Type fieldElemTy;
  int64_t fieldArity = 1;

=======
>>>>>>> dce4eef590204580939accf08854fbff8415efbb
  mlir::func::FuncOp emitFunction(const void *fnNode);
  void emitBlock(const void *blockNode, llvm::StringMap<mlir::Value> &vars,
                 mlir::Value resultSlot, mlir::Value doneFlag);

  mlir::Value buildExpr(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value buildBinary(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value buildCall(const void *exprNode, llvm::StringMap<mlir::Value> &vars);
  mlir::Value buildOperatorExpr(const void *exprNode, llvm::StringMap<mlir::Value> &vars);

  void emitReturn(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
                  mlir::Value resultSlot, mlir::Value doneFlag);
  void emitIf(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
              mlir::Value resultSlot, mlir::Value doneFlag);
  void emitFor(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
               mlir::Value resultSlot, mlir::Value doneFlag);
  void emitWhile(const void *stmtNode, llvm::StringMap<mlir::Value> &vars,
                 mlir::Value resultSlot, mlir::Value doneFlag);
  void emitAssign(const void *stmtNode, llvm::StringMap<mlir::Value> &vars);

<<<<<<< HEAD
  // Top-level (physics) program -> func.func @bessel_main().
  void bindGlobals(llvm::StringMap<mlir::Value> &vars);
  void emitModuleAttrs();
  void emitMain();
  mlir::Type fieldTypeFor(const char *name); // !bessel.field<elem, arity, [N...]> from sema
  void emitInitial(const void *item, llvm::StringMap<mlir::Value> &vars);
  void emitBoundary(llvm::StringMap<mlir::Value> &vars);
  void emitEquation(const void *item, llvm::StringMap<mlir::Value> &vars);
  void emitEvolve(const void *item, llvm::StringMap<mlir::Value> &vars);
=======
  void emitPhysics(const void *declNode, llvm::StringMap<mlir::Value> &vars);
>>>>>>> dce4eef590204580939accf08854fbff8415efbb

  mlir::Type convertTypeKind(int kind);
};
} // namespace bessel
#endif