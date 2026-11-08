// In-place Gauss-Seidel sweeps over one array (no time dimension in memory).
// A[i] written at step t is read again at EVERY later step, so the distance
// in time is not a constant. We refuse (conservative: memory-based analysis).
func.func @gs(%A: memref<3000xf64>) attributes {llvm.emit_c_interface} {
  %h = arith.constant 0.5 : f64
  affine.for %t = 0 to 100 {
    affine.for %i = 1 to 2999 {
      %l = affine.load %A[%i - 1] : memref<3000xf64>
      %r = affine.load %A[%i + 1] : memref<3000xf64>
      %s = arith.addf %l, %r : f64
      %u = arith.mulf %s, %h : f64
      affine.store %u, %A[%i] : memref<3000xf64>
    }
  }
  return
}
