#ifndef BESSEL_BESSELOPS_H
#define BESSEL_BESSELOPS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "Bessel/BesselDialect.h"
#include "Bessel/BesselTypes.h"

#define GET_OP_CLASSES
#include "Bessel/BesselOps.h.inc"

#endif
