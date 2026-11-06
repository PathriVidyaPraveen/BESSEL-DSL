#ifndef BESSEL_MLIRGEN_H
#define BESSEL_MLIRGEN_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringMap.h"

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

  void emitPhysics(const void *declNode, llvm::StringMap<mlir::Value> &vars);

  mlir::Type convertTypeKind(int kind);
};
} // namespace bessel
#endif