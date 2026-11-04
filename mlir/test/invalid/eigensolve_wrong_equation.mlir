func.func @test(%H: !bessel.operator<f64, 1>, %psi: !bessel.field<f64, 1, [101]>) {
  %state, %energy = bessel.eigensolve %H, %psi {
    equation = "TDSE", stencil = {axes = "x"}
  } : !bessel.operator<f64, 1>, !bessel.field<f64, 1, [101]> -> !bessel.field<f64, 1, [101]>, f64
  return
}
