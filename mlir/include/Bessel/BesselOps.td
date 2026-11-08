#ifndef BESSEL_OPS
#define BESSEL_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//dialect
def Bessel_Dialect : Dialect {
  let name = "bessel";
  let summary = "Physics-level dialect for BESSEL (fields, stencils, evolve)";
  let description = [{
    Describes the physics of a BESSEL program without any loop structure.
    Iteration (time loops, grid loops) is created later, when these ops are
    lowered.
  }];
  let cppNamespace = "::bessel";
  let extraClassDeclaration = [{
    ::mlir::Type parseType(::mlir::DialectAsmParser &parser) const override;
    void printType(::mlir::Type type, ::mlir::DialectAsmPrinter &printer) const override;
  }];
}

//types
def Bessel_FieldType : TypeDef<Bessel_Dialect, "Field", []> {
  let summary = "A field on the grid: element type, arity, grid shape";
  let description = [{
    `!bessel.field<f64, 1, [101]>` is a real field with 1 component on a
    grid of 101 points. `!bessel.field<complex<f64>, 2, [100, 50]>` is a
    2-component complex field (a spinor) on a 100 x 50 grid.
    No physical units are stored.
  }];
  let parameters = (ins "::mlir::Type":$elementType,
                        "int64_t":$arity,
                        ArrayRefParameter<"int64_t", "grid points per axis">:$shape);
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    static ::mlir::Type parse(::mlir::AsmParser &parser);
    void print(::mlir::AsmPrinter &printer) const;
    int64_t getRank() const { return getShape().size(); }
    int64_t getNumPoints() const {
      int64_t n = 1;
      for (int64_t d : getShape()) n *= d;
      return n;
    }
    bool isComplex() const { return ::llvm::isa<::mlir::ComplexType>(getElementType()); }
  }];
}

def Bessel_OperatorType : TypeDef<Bessel_Dialect, "Operator", []> {
  let summary = "A physics operator acting on a field";
  let description = [{
    Represents a physics operator such as kinetic, potential, momentum,
    or a Pauli operator. It stores the element type and arity of the
    fields it can act on. Physical dimensions are checked separately.
  }];

  let parameters = (ins "::mlir::Type":$elementType,
                        "int64_t":$arity);

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    static ::mlir::Type parse(::mlir::AsmParser &parser);
    void print(::mlir::AsmPrinter &printer) const;
  }];
}

// Ops
class Bessel_Op<string mnemonic, list<Trait> traits = []> :
    Op<Bessel_Dialect, mnemonic, traits>;

def Bessel_AllocOp : Bessel_Op<"alloc"> {
  let summary = "Create a field with all values zero";
  let results = (outs Bessel_FieldType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Bessel_CoordOp : Bessel_Op<"coord", [Pure]> {
  let summary = "Coordinate of the current grid point along one axis";
  let arguments = (ins I64Attr:$axis);
  let results = (outs F64:$result);
  let assemblyFormat = "$axis attr-dict";
}

def Bessel_YieldOp : Bessel_Op<"yield", [Pure, Terminator, HasParent<"PointwiseOp">]> {
  let summary = "End of a pointwise body: the value(s) for the current point";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

def Bessel_PointwiseOp : Bessel_Op<"pointwise"> {
  let summary = "Compute a new field, one grid point at a time";
  let description = [{
    The body is written for ONE grid point. It gets one block argument per
    component of every input field, and yields one value per component of
    the result. No loop over the grid is written here.
    With no inputs this op builds a field from scratch (an initial condition).
  }];
  let arguments = (ins Variadic<Bessel_FieldType>:$inputs);
  let results = (outs Bessel_FieldType:$result);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat =
      "`(` $inputs `)` attr-dict `:` functional-type($inputs, $result) $body";
  let hasVerifier = 1;
}

def Bessel_IntegrateOp : Bessel_Op<"integrate"> {
  let summary = "Sum of a field times the cell volume (spec formula 3.7)";
  let arguments = (ins Bessel_FieldType:$input, F64Attr:$cell_volume);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def Bessel_ExpectationOp : Bessel_Op<"expectation"> {
  let summary = "Compute the expectation value of an operator over a field";
  let arguments = (ins Bessel_OperatorType:$op,
                       Bessel_FieldType:$field,
                       F64Attr:$cell_volume);
  let results = (outs AnyType:$result);
  let assemblyFormat =
      "$op `,` $field attr-dict `:` type($op) `,` type($field) `->` type($result)";
  let hasVerifier = 1;
}

def Bessel_OutputOp : Bessel_Op<"output"> {
  let summary = "Write an observable (field -> CSV file, number -> printed)";
  let arguments = (ins AnyType:$value, StrAttr:$observable);
  let assemblyFormat = "$value attr-dict `:` type($value)";
  let hasVerifier = 1;
}

// Laplacian
def Bessel_LaplacianOp : Bessel_Op<"laplacian"> {
  let summary = "Apply the spatial Laplacian to a field";
  let arguments = (ins Bessel_FieldType:$input,
                       ArrayAttr:$spacing);
  let results = (outs Bessel_FieldType:$result);
  let assemblyFormat =
      "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

// Operator application
def Bessel_ApplyOp : Bessel_Op<"apply"> {
  let summary = "Apply a physics operator to a field";
  let arguments = (ins Bessel_OperatorType:$op,
                       Bessel_FieldType:$field);
  let results = (outs Bessel_FieldType:$result);
  let assemblyFormat =
      "$op `,` $field attr-dict `:` type($op) `,` type($field) `->` type($result)";
  let hasVerifier = 1;
}

// Potential operator
def Bessel_PotentialOp : Bessel_Op<"potential"> {
  let summary = "Construct a potential operator from a real field";
  let arguments = (ins Bessel_FieldType:$potential);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$potential attr-dict `:` type($potential) `->` type($result)";
  let hasVerifier = 1;
}

// Kinetic operator
def Bessel_KineticOp : Bessel_Op<"kinetic"> {
  let summary = "Construct a kinetic energy operator";
  let arguments = (ins F64:$mass);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$mass attr-dict `:` type($mass) `->` type($result)";
  let hasVerifier = 1;
}

// Pauli sigma-x operator
def Bessel_SigmaXOp : Bessel_Op<"sigma_x"> {
  let summary = "Construct the Pauli sigma-x operator";
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Pauli sigma-y operator
def Bessel_SigmaYOp : Bessel_Op<"sigma_y"> {
  let summary = "Construct the Pauli sigma-y operator";
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Pauli sigma-z operator
def Bessel_SigmaZOp : Bessel_Op<"sigma_z"> {
  let summary = "Construct the Pauli sigma-z operator";
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Commutator operator
def Bessel_CommutatorOp : Bessel_Op<"commutator"> {
  let summary = "Construct the commutator of two operators";
  let arguments = (ins Bessel_OperatorType:$a,
                       Bessel_OperatorType:$b);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$a `,` $b attr-dict `:` type($a) `,` type($b) `->` type($result)";
  let hasVerifier = 1;
}

// Operator composition
def Bessel_ComposeOp : Bessel_Op<"compose"> {
  let summary = "Compose two physics operators";
  let arguments = (ins Bessel_OperatorType:$a,
                       Bessel_OperatorType:$b);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$a `,` $b attr-dict `:` type($a) `,` type($b) `->` type($result)";
  let hasVerifier = 1;
}

def Bessel_AddOperatorOp : Bessel_Op<"add"> {
  let summary = "Add two physics operators";
  let arguments = (ins Bessel_OperatorType:$a,
                       Bessel_OperatorType:$b);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$a `,` $b attr-dict `:` type($a) `,` type($b) `->` type($result)";
  let hasVerifier = 1;
}

def Bessel_SubOperatorOp : Bessel_Op<"sub"> {
  let summary = "Subtract two physics operators";
  let arguments = (ins Bessel_OperatorType:$a,
                       Bessel_OperatorType:$b);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$a `,` $b attr-dict `:` type($a) `,` type($b) `->` type($result)";
  let hasVerifier = 1;
}

def Bessel_ScaleLeftOp : Bessel_Op<"scale_left"> {
  let summary = "Multiply an operator by a scalar on the left";
  let arguments = (ins AnyType:$scalar, Bessel_OperatorType:$op);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$scalar `,` $op attr-dict `:` type($scalar) `,` type($op) `->` type($result)";
  let hasVerifier = 1;
}

def Bessel_ScaleRightOp : Bessel_Op<"scale_right"> {
  let summary = "Multiply an operator by a scalar on the right";
  let arguments = (ins Bessel_OperatorType:$op, AnyType:$scalar);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat =
      "$op `,` $scalar attr-dict `:` type($op) `,` type($scalar) `->` type($result)";
  let hasVerifier = 1;
}

// User-defined matrix operator (spec 3.4.6): `operator U = R;` with a k x k
// array R acts on the k components of a field at every grid point.
def Bessel_MatrixOp : Bessel_Op<"matrix", [Pure]> {
  let summary = "Operator given by a constant k x k matrix on the field components";
  let description = [{
    `re` and `im` hold the real and imaginary parts of the matrix entries in
    row-major order (k*k values each); k is the arity of the result type.
    (U psi)_c = sum_d U[c][d] psi_d at every grid point.
  }];
  let arguments = (ins DenseF64ArrayAttr:$re, DenseF64ArrayAttr:$im);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Momentum operator
def Bessel_MomentumOp : Bessel_Op<"momentum"> {
  let summary = "Construct the one-dimensional momentum operator";
  let arguments = (ins I64Attr:$rank);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat = "$rank attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Position operator
def Bessel_PositionOp : Bessel_Op<"position"> {
  let summary = "Construct the one-dimensional position operator";
  let arguments = (ins I64Attr:$rank);
  let results = (outs Bessel_OperatorType:$result);
  let assemblyFormat = "$rank attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Boundary conditions
def Bessel_PeriodicOp : Bessel_Op<"periodic"> {
  let summary = "Apply periodic boundary conditions to a field";
  let arguments = (ins Bessel_FieldType:$field);
  let assemblyFormat = "$field attr-dict `:` type($field)";
}

def Bessel_DirichletOp : Bessel_Op<"dirichlet"> {
  let summary = "Apply Dirichlet boundary conditions to a field";
  let arguments = (ins Bessel_FieldType:$field, AnyAttr:$value);
  let assemblyFormat = "$field attr-dict `:` type($field)";
  let hasVerifier = 1;
}

def Bessel_AbsorbingOp : Bessel_Op<"absorbing"> {
  let summary = "Apply absorbing boundary conditions to a field";
  let arguments = (ins Bessel_FieldType:$field,
                       F64Attr:$width,
                       F64Attr:$strength);
  let assemblyFormat = "$field attr-dict `:` type($field)";
  let hasVerifier = 1;
}

// Time evolution placeholder
def Bessel_EvolveOp : Bessel_Op<"evolve"> {
  let summary = "Represent time evolution of a field without implementing it";
  let description = [{
    Time evolution of `field` from `from` to `to` in steps of `step` under the
    governing equation (TDSE or GPE). No loops are encoded here: the
    equation-class code generation (--bessel-equation-codegen) expands it.

    The optional `potential` operand is the real field V(x) = sum of all
    potential-term coefficients of the equation, evaluated per grid point.
    The `stencil` dictionary describes the rest of the equation:
      kinetic         (f64) coefficient c of c * laplacian(psi)
      hbar            (f64) the hbar of the left-hand side i*hbar*ddt(psi)
      nsteps          (i64) number of time steps
      nonlinear       (f64) GPE coefficient g of g*abs(psi)^2*psi
      picard_tol      (f64) GPE Picard tolerance on max |u(k+1) - u(k)|
      picard_max_iter (i64) GPE Picard iteration limit per time step
  }];
  let arguments = (ins Bessel_FieldType:$field,
                       Optional<Bessel_FieldType>:$potential,
                       StrAttr:$equation,
                       F64Attr:$from,
                       F64Attr:$to,
                       F64Attr:$step,
                       DictionaryAttr:$stencil);
  let results = (outs Bessel_FieldType:$result);
  let assemblyFormat =
      "$field (`potential` `(` $potential^ `:` type($potential) `)`)? "
      "attr-dict `:` type($field) `->` type($result)";
  let hasVerifier = 1;
}

// Eigenvalue solver placeholder
def Bessel_EigensolveOp : Bessel_Op<"eigensolve"> {
  let summary = "Represent an eigenvalue problem without implementing the solver";
  let arguments = (ins Bessel_OperatorType:$op,
                       Bessel_FieldType:$field,
                       StrAttr:$equation,
                       DictionaryAttr:$stencil);
  let results = (outs Bessel_FieldType:$eigenstate,
                      AnyType:$eigenvalue);
  let assemblyFormat =
      "$op `,` $field attr-dict `:` type($op) `,` type($field) `->` type($eigenstate) `,` type($eigenvalue)";
  let hasVerifier = 1;
}

#endif // BESSEL_OPS