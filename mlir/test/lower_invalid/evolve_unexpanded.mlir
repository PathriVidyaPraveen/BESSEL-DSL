module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.alloc : !bessel.field<complex<f64>, 1, [101]>
    %next = bessel.evolve %psi {
      equation = "TDSE", from = 0.0 : f64, to = 1.0 : f64, step = 0.1 : f64,
      stencil = {axes = "x"}
    } : !bessel.field<complex<f64>, 1, [101]> -> !bessel.field<complex<f64>, 1, [101]>
    return
  }
}
