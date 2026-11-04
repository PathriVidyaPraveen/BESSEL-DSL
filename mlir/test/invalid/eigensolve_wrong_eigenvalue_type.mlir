func.func @test(%H: !bessel.operator<f64, 1>, %psi: !bessel.field<f64, 1, [101]>) {
  %state, %energy = bessel.eigensolve %H, %psi {
    equation = "TISE", stencil = {axes = "x"}
  } : !bessel.operator<f64, 1>, !bessel.field<f64, 1, [101]> -> !bessel.field<f64, 1, [101]>, complex<f64>
  return
}
