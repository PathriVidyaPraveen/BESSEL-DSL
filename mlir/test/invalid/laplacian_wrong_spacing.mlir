func.func @bad_laplacian() {
  %psi = bessel.alloc : !bessel.field<f64, 1, [101, 101]>

  %result = bessel.laplacian %psi {spacing = [0.1 : f64]}
      : !bessel.field<f64, 1, [101, 101]>
     -> !bessel.field<f64, 1, [101, 101]>

  return
}
