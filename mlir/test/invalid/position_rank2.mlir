func.func @test_position_rank2() {
  %x = bessel.position 2 : !bessel.operator<f64, 1>
  return
}
