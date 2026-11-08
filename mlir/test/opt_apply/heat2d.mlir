// 2D explicit heat equation, 5-point stencil: skew (0,1,1).
func.func @heat2d(%A: memref<41x200x200xf64>) attributes {llvm.emit_c_interface} {
  %w = arith.constant 0.125 : f64
  %c = arith.constant 0.5 : f64
  affine.for %t = 0 to 40 {
    affine.for %i = 1 to 199 {
      affine.for %j = 1 to 199 {
        %n = affine.load %A[%t, %i - 1, %j] : memref<41x200x200xf64>
        %s = affine.load %A[%t, %i + 1, %j] : memref<41x200x200xf64>
        %we = affine.load %A[%t, %i, %j - 1] : memref<41x200x200xf64>
        %e = affine.load %A[%t, %i, %j + 1] : memref<41x200x200xf64>
        %m = affine.load %A[%t, %i, %j] : memref<41x200x200xf64>
        %a = arith.addf %n, %s : f64
        %b = arith.addf %we, %e : f64
        %ab = arith.addf %a, %b : f64
        %x = arith.mulf %ab, %w : f64
        %y = arith.mulf %m, %c : f64
        %z = arith.addf %x, %y : f64
        affine.store %z, %A[%t + 1, %i, %j] : memref<41x200x200xf64>
      }
    }
  }
  return
}
