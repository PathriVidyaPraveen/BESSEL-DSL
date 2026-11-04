func.func @test_scale_left_wrong_arity(
    %s: f64,
    %op: !bessel.operator<f64, 2>) {
  %r = bessel.scale_left %s, %op : f64, !bessel.operator<f64, 2> -> !bessel.operator<f64, 1>
  return
}
