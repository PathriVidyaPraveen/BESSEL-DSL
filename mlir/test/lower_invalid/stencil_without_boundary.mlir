module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %psi = bessel.alloc : !bessel.field<f64, 1, [11]>
    %lap = bessel.laplacian %psi {spacing = [0.1 : f64]} : !bessel.field<f64, 1, [11]> -> !bessel.field<f64, 1, [11]>
    return
  }
}
