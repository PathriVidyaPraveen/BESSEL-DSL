module {
  func.func @bessel_main() {
    %psi = bessel.pointwise () : () -> !bessel.field<f64, 1, [11]> {
      %x = bessel.coord 0
      bessel.yield %x : f64
    }
    return
  }
}
