func.func @test_position() {
  %x = bessel.position 1 : !bessel.operator<f64, 1>
  return
}
