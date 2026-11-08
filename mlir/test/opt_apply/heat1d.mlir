// Explicit heat equation, all time levels stored: A[t+1][i] from A[t][i-1..i+1].
// Distances (1,-1) (1,0) (1,1): temporal blocking must fire with skew 1.
func.func @heat1d(%A: memref<201x2000xf64>) attributes {llvm.emit_c_interface} {
  %w = arith.constant 0.25 : f64
  %c = arith.constant 0.5 : f64
  affine.for %t = 0 to 200 {
    affine.for %i = 1 to 1999 {
      %l = affine.load %A[%t, %i - 1] : memref<201x2000xf64>
      %m = affine.load %A[%t, %i] : memref<201x2000xf64>
      %r = affine.load %A[%t, %i + 1] : memref<201x2000xf64>
      %a = arith.mulf %l, %w : f64
      %b = arith.mulf %m, %c : f64
      %d = arith.mulf %r, %w : f64
      %s = arith.addf %a, %b : f64
      %u = arith.addf %s, %d : f64
      affine.store %u, %A[%t + 1, %i] : memref<201x2000xf64>
    }
  }
  return
}
