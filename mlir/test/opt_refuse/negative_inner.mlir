// All time levels stored, but inside one time step A[t+1][i][j] reads
// A[t+1][i-1][j+1]: distance (0,1,-1). Skewing in time cannot make the -1
// non-negative, so refuse.
func.func @neginner(%A: memref<11x50x50xf64>) {
  affine.for %t = 0 to 10 {
    affine.for %i = 1 to 49 {
      affine.for %j = 1 to 49 {
        %v = affine.load %A[%t + 1, %i - 1, %j + 1] : memref<11x50x50xf64>
        %w = affine.load %A[%t, %i, %j - 1] : memref<11x50x50xf64>
        %s = arith.addf %v, %w : f64
        affine.store %s, %A[%t + 1, %i, %j] : memref<11x50x50xf64>
      }
    }
  }
  return
}
