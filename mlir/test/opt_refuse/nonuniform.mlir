// A[t+1][i] reads A[t][2i]: the distance depends on i, not a constant.
func.func @nonuniform(%A: memref<11x200xf64>) {
  affine.for %t = 0 to 10 {
    affine.for %i = 1 to 100 {
      %v = affine.load %A[%t, 2 * %i] : memref<11x200xf64>
      affine.store %v, %A[%t + 1, %i] : memref<11x200xf64>
    }
  }
  return
}
