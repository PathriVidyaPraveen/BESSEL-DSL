#include "Bessel/BesselDialect.h"
#include "Bessel/BesselOps.h"
#include "Bessel/BesselTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace bessel;

#include "Bessel/BesselOpsDialect.cpp.inc"

//tell MLIR which types and ops belong to this dialect.
void BesselDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Bessel/BesselOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "Bessel/BesselOps.cpp.inc"
      >();
}

//field type: verifier printer parser
LogicalResult FieldType::verify(function_ref<InFlightDiagnostic()> emitError, Type elementType, int64_t arity, ArrayRef<int64_t> shape) {
  bool ok = elementType.isF64();
  if (auto c = llvm::dyn_cast<ComplexType>(elementType))
    ok = c.getElementType().isF64();
  if (!ok)
    return emitError() << "field element type must be f64 or complex<f64>, got " << elementType;
  if (arity < 1)
    return emitError() << "field arity must be at least 1, got " << arity;
  if (shape.empty() || shape.size() > 3)
    return emitError() << "field must have 1 to 3 axes, got " << shape.size();
  for (int64_t d : shape)
    if (d < 1)
      return emitError() << "grid size per axis must be at least 1, got " << d;
  return success();
}

void FieldType::print(AsmPrinter &printer) const {
  printer << "<" << getElementType() << ", " << getArity() << ", [";
  llvm::interleaveComma(getShape(), printer);
  printer << "]>";
}

Type FieldType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  Type elementType;
  int64_t arity;
  SmallVector<int64_t> shape;
  if (parser.parseLess() || parser.parseType(elementType) ||
      parser.parseComma() || parser.parseInteger(arity) ||
      parser.parseComma() ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() -> ParseResult {
         int64_t d = 0;
         if (parser.parseInteger(d))
           return failure();
         shape.push_back(d);
         return success();
       }) ||
      parser.parseGreater())
    return Type();
  return parser.getChecked<FieldType>(loc, parser.getContext(), elementType, arity, ArrayRef<int64_t>(shape));
}

//operator type verifier, printer, parser
LogicalResult OperatorType::verify(
    function_ref<InFlightDiagnostic()> emitError,
    Type elementType, int64_t arity) {
  bool ok = elementType.isF64();
  if (auto c = llvm::dyn_cast<ComplexType>(elementType))
    ok = c.getElementType().isF64();

  if (!ok)
    return emitError() << "operator element type must be f64 or complex<f64>, got " << elementType;

  if (arity < 1)
    return emitError() << "operator arity must be at least 1, got " << arity;

  return success();
}

void OperatorType::print(AsmPrinter &printer) const {
  printer << "<" << getElementType() << ", " << getArity() << ">";
}

Type OperatorType::parse(AsmParser &parser) {
  SMLoc loc = parser.getCurrentLocation();
  Type elementType;
  int64_t arity;
  if (parser.parseLess() || parser.parseType(elementType) || parser.parseComma() || parser.parseInteger(arity) || parser.parseGreater())
    return Type();
  return parser.getChecked<OperatorType>(loc, parser.getContext(), elementType, arity);
}

//dialect level type parsing and printing
Type BesselDialect::parseType(DialectAsmParser &parser) const {
  SMLoc loc = parser.getCurrentLocation();
  StringRef keyword;
  if (parser.parseKeyword(&keyword))
    return Type();
  if (keyword == "field")
    return FieldType::parse(parser);
  if (keyword == "operator")
    return OperatorType::parse(parser);
  parser.emitError(loc, "unknown bessel type: ") << keyword;
  return Type();
}

void BesselDialect::printType(Type type, DialectAsmPrinter &printer) const {
  if (auto field = llvm::dyn_cast<FieldType>(type)) {
    printer << "field";
    field.print(printer);
    return;
  }
  if (auto op = llvm::dyn_cast<OperatorType>(type)) {
    printer << "operator";
    op.print(printer);
    return;
  }
  llvm_unreachable("unknown bessel type");
}

#define GET_TYPEDEF_CLASSES
#include "Bessel/BesselOpsTypes.cpp.inc"