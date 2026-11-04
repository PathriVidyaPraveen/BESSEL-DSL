func.func @test_scale_left_complex(
    %s: complex<f64>,
    %op: !bessel.operator<f64, 2>) {
  %r = bessel.scale_left %s, %op : complex<f64>, !bessel.operator<f64, 2> -> !bessel.operator<complex<f64>, 2>
  return
}
