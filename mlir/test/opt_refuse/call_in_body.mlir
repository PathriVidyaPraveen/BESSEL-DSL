// A function call in the body could touch memory: refuse.
func.func private @f(f64) -> f64
func.func @withcall(%A: memref<11x100xf64>) {
  affine.for %t = 0 to 10 {
    affine.for %i = 1 to 99 {
      %l = affine.load %A[%t, %i - 1] : memref<11x100xf64>
      %v = func.call @f(%l) : (f64) -> f64
      affine.store %v, %A[%t + 1, %i] : memref<11x100xf64>
    }
  }
  return
}
