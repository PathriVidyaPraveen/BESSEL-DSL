module attributes {bessel.hbar = 1.0 : f64, bessel.lo = [0.0 : f64], bessel.step = [0.1 : f64]} {
  func.func @bessel_main() {
    %chi = bessel.pointwise () : () -> !bessel.field<complex<f64>, 2, [100]> {
      %x = bessel.coord 0
      %zero = arith.constant 0.0 : f64
      %one = arith.constant 1.0 : f64
      %a = complex.create %one, %zero : complex<f64>
      %b = complex.create %x, %zero : complex<f64>
      bessel.yield %a, %b : complex<f64>, complex<f64>
    }
    bessel.periodic %chi : !bessel.field<complex<f64>, 2, [100]>
    %sz = bessel.sigma_z : !bessel.operator<complex<f64>, 2>
    %sx = bessel.sigma_x : !bessel.operator<complex<f64>, 2>
    %ez = bessel.expectation %sz, %chi {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 2>, !bessel.field<complex<f64>, 2, [100]> -> complex<f64>
    %ex = bessel.expectation %sx, %chi {cell_volume = 0.1 : f64} : !bessel.operator<complex<f64>, 2>, !bessel.field<complex<f64>, 2, [100]> -> complex<f64>
    bessel.output %ez {observable = "sigma_z_mean"} : complex<f64>
    bessel.output %ex {observable = "sigma_x_mean"} : complex<f64>
    return
  }
}
