// Thomas-style forward sweep along the OUTER axis (like an ADI y-sweep):
// R[y][x] -= o * R[y-1][x]. Only distance (1,0): a line sweep, not a
// time-stepping stencil, so nothing to block (this is what the TDSE code has).
func.func @sweep(%R: memref<100x100xf64>) {
  %o = arith.constant 0.3 : f64
  affine.for %y = 1 to 100 {
    affine.for %x = 0 to 100 {
      %p = affine.load %R[%y - 1, %x] : memref<100x100xf64>
      %c = affine.load %R[%y, %x] : memref<100x100xf64>
      %q = arith.mulf %o, %p : f64
      %d = arith.subf %c, %q : f64
      affine.store %d, %R[%y, %x] : memref<100x100xf64>
    }
  }
  return
}
