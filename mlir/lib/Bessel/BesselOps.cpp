#include "Bessel/BesselOps.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Matchers.h"
#include <cmath>
using namespace mlir;
using namespace bessel;

//pointwise
LogicalResult PointwiseOp::verify() {
  auto result = llvm::cast<FieldType>(getResult().getType());
  Block &body = getBody().front();

  //the body gets one argument per component of every input field.
  SmallVector<Type> expected;
  for (Value in : getInputs()) {
    auto f = llvm::cast<FieldType>(in.getType());
    if (f.getShape() != result.getShape())
      return emitOpError("every input field must have the same grid shape "
                         "as the result");
    for (int64_t c = 0; c < f.getArity(); ++c)
      expected.push_back(f.getElementType());
  }
  if (body.getNumArguments() != expected.size())
    return emitOpError() << "body must have " << expected.size() << " argument(s) (one per input component), got " << body.getNumArguments();
  for (size_t i = 0; i < expected.size(); ++i)
    if (body.getArgument(i).getType() != expected[i])
      return emitOpError() << "body argument #" << i << " must have type " << expected[i] << ", got " << body.getArgument(i).getType();

  //the body yields one value per component of the result.
  auto yield = llvm::dyn_cast<YieldOp>(body.getTerminator());
  if (!yield)
    return emitOpError("body must end with bessel.yield");
  if (yield.getValues().size() != static_cast<size_t>(result.getArity()))
    return emitOpError() << "body must yield " << result.getArity() << " value(s) (one per result component), got " << yield.getValues().size();
  for (Value v : yield.getValues())
    if (v.getType() != result.getElementType())
      return emitOpError() << "yielded value must have type " << result.getElementType() << ", got " << v.getType();
  return success();
}

//integrate
LogicalResult IntegrateOp::verify() {
  auto in = llvm::cast<FieldType>(getInput().getType());
  if (in.getArity() != 1)
    return emitOpError("integrate needs a field with arity 1, got arity ") << in.getArity();
  if (getResult().getType() != in.getElementType())
    return emitOpError() << "result type must be " << in.getElementType() << " (the element type of the field), got " << getResult().getType();
  if (!(getCellVolume().convertToDouble() > 0.0) || !std::isfinite(getCellVolume().convertToDouble()))
    return emitOpError("cell_volume must be positive and finite");
  return success();
}

//expectation
LogicalResult ExpectationOp::verify() {
  auto op = llvm::cast<OperatorType>(getOp().getType());
  auto field = llvm::cast<FieldType>(getField().getType());

  if (op.getElementType() != field.getElementType())
    return emitOpError("operator and field must have the same element type");

  if (op.getArity() != field.getArity())
    return emitOpError("operator and field must have the same arity");

  if (getResult().getType() != field.getElementType())
    return emitOpError("result type must match the field element type");

  double cellVolume = getCellVolume().convertToDouble();
  if (!(cellVolume > 0.0) || !std::isfinite(cellVolume))
    return emitOpError("cell_volume must be positive and finite");

  return success();
}

//output
LogicalResult OutputOp::verify() {
  Type t = getValue().getType();
  bool ok = llvm::isa<FieldType>(t) || t.isF64();
  if (auto c = llvm::dyn_cast<ComplexType>(t))
    ok = ok || c.getElementType().isF64();
  if (!ok)
    return emitOpError() << "can only output a field, f64 or complex<f64>, got " << t;
  if (getObservable().empty())
    return emitOpError("observable name must not be empty");
  return success();
}

//laplacian
LogicalResult LaplacianOp::verify() {
  auto input = llvm::cast<FieldType>(getInput().getType());
  auto result = llvm::cast<FieldType>(getResult().getType());

  if (input.getShape() != result.getShape())
    return emitOpError("input and result must have the same grid shape");

  if (input.getArity() != result.getArity())
    return emitOpError("input and result must have the same arity");

  if (input.getElementType() != result.getElementType())
    return emitOpError("input and result must have the same element type");

  ArrayAttr spacing = getSpacing();

  if (spacing.size() != static_cast<size_t>(input.getRank()))
    return emitOpError() << "expected " << input.getRank() << " spacing value(s), got " << spacing.size();

  for (Attribute attr : spacing) {
    auto value = llvm::dyn_cast<FloatAttr>(attr);

    if (!value || !value.getType().isF64())
      return emitOpError("every spacing value must be an f64");

    double h = value.getValueAsDouble();

    if (!(h > 0.0) || !std::isfinite(h))
      return emitOpError("every spacing value must be positive and finite");
  }

  return success();
}

//operator application
LogicalResult ApplyOp::verify() {
  auto op = llvm::cast<OperatorType>(getOp().getType());
  auto field = llvm::cast<FieldType>(getField().getType());
  auto result = llvm::cast<FieldType>(getResult().getType());

  if (op.getElementType() != field.getElementType())
    return emitOpError("operator and input field must have the same element type");

  if (op.getArity() != field.getArity())
    return emitOpError("operator and input field must have the same arity");

  if (field.getShape() != result.getShape())
    return emitOpError("input field and result must have the same grid shape");

  if (field.getArity() != result.getArity())
    return emitOpError("input field and result must have the same arity");

  if (field.getElementType() != result.getElementType())
    return emitOpError("input field and result must have the same element type");

  return success();
}

//potential operator
LogicalResult PotentialOp::verify() {
  auto potential = llvm::cast<FieldType>(getPotential().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (!potential.getElementType().isF64())
    return emitOpError("potential field must have element type f64");

  if (potential.getArity() != 1)
    return emitOpError("potential field must have arity 1");

  if (result.getArity() < 1)
    return emitOpError("result operator must have arity at least 1");

  return success();
}

LogicalResult KineticOp::verify() {
  Attribute massValue;

  if (!matchPattern(getMass(), m_Constant(&massValue)))
    return emitOpError("mass must be a compile-time constant");

  auto massAttr = llvm::dyn_cast<FloatAttr>(massValue);
  if (!massAttr)
    return emitOpError("mass must be an f64 constant");

  double mass = massAttr.getValueAsDouble();

  if (!(mass > 0.0) || !std::isfinite(mass))
    return emitOpError("mass must be positive and finite");

  return success();
}

LogicalResult SigmaXOp::verify() {
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (result.getArity() != 2)
    return emitOpError("Pauli sigma-x operator must have arity 2");

  return success();
}

LogicalResult SigmaYOp::verify() {
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (!llvm::isa<ComplexType>(result.getElementType()))
    return emitOpError("Pauli sigma-y operator requires complex<f64>");

  if (result.getArity() != 2)
    return emitOpError("Pauli sigma-y operator must have arity 2");

  return success();
}

LogicalResult SigmaZOp::verify() {
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (result.getArity() != 2)
    return emitOpError("Pauli sigma-z operator must have arity 2");

  return success();
}

LogicalResult CommutatorOp::verify() {
  auto a = llvm::cast<OperatorType>(getA().getType());
  auto b = llvm::cast<OperatorType>(getB().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (a.getElementType() != b.getElementType())
    return emitOpError("input operators must have the same element type");

  if (a.getArity() != b.getArity())
    return emitOpError("input operators must have the same arity");

  if (result.getElementType() != a.getElementType())
    return emitOpError("result must have the same element type as inputs");

  if (result.getArity() != a.getArity())
    return emitOpError("result must have the same arity as inputs");

  return success();
}

LogicalResult ComposeOp::verify() {
  auto a = llvm::cast<OperatorType>(getA().getType());
  auto b = llvm::cast<OperatorType>(getB().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (a.getElementType() != b.getElementType())
    return emitOpError("input operators must have the same element type");

  if (a.getArity() != b.getArity())
    return emitOpError("input operators must have the same arity");

  if (result.getElementType() != a.getElementType())
    return emitOpError("result must have the same element type as inputs");

  if (result.getArity() != a.getArity())
    return emitOpError("result must have the same arity as inputs");

  return success();
}

LogicalResult AddOperatorOp::verify() {
  auto a = llvm::cast<OperatorType>(getA().getType());
  auto b = llvm::cast<OperatorType>(getB().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (a.getElementType() != b.getElementType())
    return emitOpError("input operators must have the same element type");

  if (a.getArity() != b.getArity())
    return emitOpError("input operators must have the same arity");

  if (result.getElementType() != a.getElementType())
    return emitOpError("result must have the same element type as inputs");

  if (result.getArity() != a.getArity())
    return emitOpError("result must have the same arity as inputs");

  return success();
}

LogicalResult SubOperatorOp::verify() {
  auto a = llvm::cast<OperatorType>(getA().getType());
  auto b = llvm::cast<OperatorType>(getB().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  if (a.getElementType() != b.getElementType())
    return emitOpError("input operators must have the same element type");

  if (a.getArity() != b.getArity())
    return emitOpError("input operators must have the same arity");

  if (result.getElementType() != a.getElementType())
    return emitOpError("result must have the same element type as inputs");

  if (result.getArity() != a.getArity())
    return emitOpError("result must have the same arity as inputs");

  return success();
}

LogicalResult ScaleLeftOp::verify() {
  Type scalarType = getScalar().getType();
  auto op = llvm::cast<OperatorType>(getOp().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  bool scalarIsF64 = scalarType.isF64();
  auto scalarComplex = llvm::dyn_cast<ComplexType>(scalarType);
  bool scalarIsComplexF64 =
      scalarComplex && scalarComplex.getElementType().isF64();

  if (!scalarIsF64 && !scalarIsComplexF64)
    return emitOpError("scalar must have type f64 or complex<f64>");

  Type expectedType;
  if (scalarIsComplexF64 ||
      llvm::isa<ComplexType>(op.getElementType()))
    expectedType = ComplexType::get(Float64Type::get(getContext()));
  else
    expectedType = Float64Type::get(getContext());

  if (result.getElementType() != expectedType)
    return emitOpError("result has incorrect element type for scalar multiplication");

  if (result.getArity() != op.getArity())
    return emitOpError("result must have the same arity as the input operator");

  return success();
}

LogicalResult ScaleRightOp::verify() {
  Type scalarType = getScalar().getType();
  auto op = llvm::cast<OperatorType>(getOp().getType());
  auto result = llvm::cast<OperatorType>(getResult().getType());

  bool scalarIsF64 = scalarType.isF64();
  auto scalarComplex = llvm::dyn_cast<ComplexType>(scalarType);
  bool scalarIsComplexF64 = scalarComplex && scalarComplex.getElementType().isF64();

  if (!scalarIsF64 && !scalarIsComplexF64)
    return emitOpError("scalar must have type f64 or complex<f64>");

  Type expectedType;
  if (scalarIsComplexF64 ||
      llvm::isa<ComplexType>(op.getElementType()))
    expectedType = ComplexType::get(Float64Type::get(getContext()));
  else
    expectedType = Float64Type::get(getContext());

  if (result.getElementType() != expectedType)
    return emitOpError("result has incorrect element type for scalar multiplication");

  if (result.getArity() != op.getArity())
    return emitOpError("result must have the same arity as the input operator");

  return success();
}

//momentum operator
LogicalResult MomentumOp::verify() {
  if (getRank() != 1)
    return emitOpError("momentum operator is only supported in 1D");

  return success();
}


//user-defined matrix operator
LogicalResult MatrixOp::verify() {
  auto result = llvm::cast<OperatorType>(getResult().getType());
  int64_t k = result.getArity();
  if ((int64_t)getRe().size() != k * k || (int64_t)getIm().size() != k * k)
    return emitOpError() << "a " << k << " x " << k << " matrix operator needs "
                         << k * k << " real and " << k * k << " imaginary entries";
  bool complexEntries = false;
  for (double v : getIm())
    complexEntries |= v != 0.0;
  if (complexEntries && !llvm::isa<ComplexType>(result.getElementType()))
    return emitOpError("a matrix with complex entries needs a complex<f64> operator type");
  return success();
}

//position operator
LogicalResult PositionOp::verify() {
  if (getRank() != 1)
    return emitOpError("position operator is only supported in 1D");

  return success();
}

//boundary conditions
LogicalResult DirichletOp::verify() {
  auto field = llvm::cast<FieldType>(getField().getType());
  auto value = llvm::dyn_cast<TypedAttr>(getValue());

  if (!value)
    return emitOpError("boundary value must be a typed attribute");

  Type elementType = field.getElementType();

  // Exact type match: valid.
  if (value.getType() == elementType)
    return success();

  // A real value is also valid for a complex field.
  // Interpret it as complex(real, 0).
  if (auto complexType = llvm::dyn_cast<ComplexType>(elementType)) {
    if (value.getType() == complexType.getElementType())
      return success();
  }

  return emitOpError()
         << "boundary value type " << value.getType()
         << " must match field element type " << elementType
         << " (a real value is also allowed for complex fields)";
}
LogicalResult AbsorbingOp::verify() {
  double width = getWidth().convertToDouble();
  double strength = getStrength().convertToDouble();

  if (!(width > 0.0) || !std::isfinite(width))
    return emitOpError("width must be positive and finite");

  if (!(strength > 0.0) || !std::isfinite(strength))
    return emitOpError("strength must be positive and finite");

  return success();
}

#define GET_OP_CLASSES

//evolve and eigenvalue placeholders
LogicalResult EvolveOp::verify() {
  if (getEquation() != "TDSE" && getEquation() != "GPE")
    return emitOpError("equation must be TDSE or GPE");

  double from = getFrom().convertToDouble();
  double to = getTo().convertToDouble();
  double step = getStep().convertToDouble();

  if (!std::isfinite(from) || !std::isfinite(to) ||
      !std::isfinite(step))
    return emitOpError("time values must be finite");

  if (from >= to)
    return emitOpError("start time must be less than end time");

  if (step <= 0.0)
    return emitOpError("time step must be positive");

  double steps = (to - from) / step;
  double nearest = std::round(steps);
  double tolerance = 1e-9 * (std::fabs(steps) > 1.0 ? std::fabs(steps) : 1.0);

  if (std::fabs(steps - nearest) > tolerance)
    return emitOpError("time interval must contain a whole number of steps");

  if (getStencil().empty())
    return emitOpError("stencil description must not be empty");

  if (getField().getType() != getResult().getType())
    return emitOpError("input and result field types must match");

  // The evolved field is a wavefunction: i*hbar*ddt(psi) rotates it in the
  // complex plane, so it must be complex.
  auto field = llvm::cast<FieldType>(getField().getType());
  auto ce = llvm::dyn_cast<ComplexType>(field.getElementType());
  if (!ce || !ce.getElementType().isF64())
    return emitOpError("the evolved field must have element type complex<f64>");

  // Optional potential: one real value per grid point, on the same grid.
  if (Value pot = getPotential()) {
    auto pt = llvm::cast<FieldType>(pot.getType());
    if (!pt.getElementType().isF64() || pt.getArity() != 1)
      return emitOpError("the potential must be a real field with one component "
                         "(!bessel.field<f64, 1, [...]>)");
    if (pt.getShape() != field.getShape())
      return emitOpError("the potential must have the same grid shape as the "
                         "evolved field");
  }

  return success();
}

LogicalResult EigensolveOp::verify() {
  if (getEquation() != "TISE")
    return emitOpError("equation must be TISE");

  if (getStencil().empty())
    return emitOpError("stencil description must not be empty");

  auto opType = getOp().getType();
  auto fieldType = getField().getType();
  auto eigenstateType = getEigenstate().getType();

  if (opType.getElementType() != fieldType.getElementType())
    return emitOpError("operator and field element types must match");

  if (opType.getArity() != fieldType.getArity())
    return emitOpError("operator and field arities must match");

  if (fieldType != eigenstateType)
    return emitOpError("eigenstate type must match the input field type");

  if (getEigenvalue().getType() != Float64Type::get(getContext()))
    return emitOpError("eigenvalue must have type f64");

  return success();
}

#include "Bessel/BesselOps.cpp.inc"