func.func @bad() {
  %c = arith.constant 1 : i32
  bessel.output %c {observable = "x"} : i32
  return
}
