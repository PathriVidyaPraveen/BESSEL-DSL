func.func @test(%psi: !bessel.field<f64, 1, [101]>) {
  %next = bessel.evolve %psi {
    equation = "TISE", from = 0.0 : f64, to = 1.0 : f64,
    step = 0.1 : f64, stencil = {axes = "x"}
  } : !bessel.field<f64, 1, [101]> -> !bessel.field<f64, 1, [101]>
  return
}
