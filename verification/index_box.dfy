// Proofs about patchwork's index boxes (IndexBox in src/patchwork/mesh/hierarchy.py).
//
// A box is one half-open integer range (lo, hi) per axis, in cells of its level. This file
// models the box helpers of mesh/hierarchy.py and proves, for every box and every
// refinement ratio, the properties the hierarchy relies on. Dafny's `/` on int is
// Euclidean division, which for a positive divisor is Python's floor division `//`.
//
// The model is checked against the Python code by the property tests in
// src/patchwork/tests/unit/test_index_box_properties.py, which assert the same lemmas on
// random boxes. Run `make verify` (or `dafny verify verification/index_box.dfy`).

module IndexBox {

  datatype Range = Range(lo: int, hi: int)

  type Box = seq<Range>

  // _box: every axis non-empty and non-negative.
  predicate Valid(b: Box) {
    forall i :: 0 <= i < |b| ==> 0 <= b[i].lo < b[i].hi
  }

  // Bounds on the cells of the level below (what add_patch requires of a fine patch).
  predicate Aligned(b: Box, r: int)
    requires r >= 1
  {
    forall i :: 0 <= i < |b| ==> b[i].lo % r == 0 && b[i].hi % r == 0
  }

  // _refine_box: the same cells on the level above, tuple((lo * r, hi * r) ...).
  function Refine(b: Box, r: int): Box
    requires r >= 1
  {
    seq(|b|, i requires 0 <= i < |b| => Range(b[i].lo * r, b[i].hi * r))
  }

  // _coarsen_box: the cells of the level below, tuple((lo // r, hi // r) ...).
  function Coarsen(b: Box, r: int): Box
    requires r >= 1
  {
    seq(|b|, i requires 0 <= i < |b| => Range(b[i].lo / r, b[i].hi / r))
  }

  function Pow(r: int, n: nat): int {
    if n == 0 then 1 else r * Pow(r, n - 1)
  }

  // Number of cells, prod(hi - lo).
  function Cells(b: Box): int {
    if |b| == 0 then 1 else (b[0].hi - b[0].lo) * Cells(b[1..])
  }

  function Min(x: int, y: int): int { if x < y then x else y }
  function Max(x: int, y: int): int { if x < y then y else x }

  // _shared_cells: prod(max(min(x1, y1) - max(x0, y0), 0)).
  function Shared(a: Box, b: Box): int
    requires |a| == |b|
  {
    if |a| == 0 then 1
    else Max(Min(a[0].hi, b[0].hi) - Max(a[0].lo, b[0].lo), 0) * Shared(a[1..], b[1..])
  }

  // _overlap: the boxes share interior cells on every axis.
  predicate Overlap(a: Box, b: Box)
    requires |a| == |b|
  {
    forall i :: 0 <= i < |a| ==> Max(a[i].lo, b[i].lo) < Min(a[i].hi, b[i].hi)
  }

  // ---------------------------------------------------------------- refine and coarsen

  lemma MulDiv(x: int, r: int)
    requires r >= 1
    ensures (x * r) / r == x
  {
    // Euclidean division is unique: x * r = x * r + 0 with 0 <= 0 < r.
    var q, m := (x * r) / r, (x * r) % r;
    assert x * r == q * r + m && 0 <= m < r;
    if q < x {
      assert q * r + m < (q + 1) * r <= x * r;
    } else if q > x {
      assert q * r + m >= q * r >= (x + 1) * r > x * r;
    }
  }

  // Coarsening a refined box gives the box back, for every box and ratio.
  lemma CoarsenRefine(b: Box, r: int)
    requires r >= 1
    ensures Coarsen(Refine(b, r), r) == b
  {
    var c := Coarsen(Refine(b, r), r);
    forall i | 0 <= i < |b|
      ensures c[i] == b[i]
    {
      MulDiv(b[i].lo, r);
      MulDiv(b[i].hi, r);
    }
  }

  // Refining a coarsened box gives it back exactly when it is aligned.
  lemma RefineCoarsen(b: Box, r: int)
    requires r >= 1 && Aligned(b, r)
    ensures Refine(Coarsen(b, r), r) == b
  {
  }

  lemma RefineCoarsenOnlyIfAligned(b: Box, r: int)
    requires r >= 1 && Refine(Coarsen(b, r), r) == b
    ensures Aligned(b, r)
  {
    forall i | 0 <= i < |b|
      ensures b[i].lo % r == 0 && b[i].hi % r == 0
    {
      assert b[i] == Refine(Coarsen(b, r), r)[i];
      ModMul(b[i].lo / r, r);
      ModMul(b[i].hi / r, r);
    }
  }

  // Coarsening rounds every bound down to the level below: refined back, each bound is
  // at most the original and less than one coarse cell below it. Together with
  // CoarsenRefine this pins Coarsen down (rounding the upper bound up would satisfy the
  // lemmas above, which only see aligned boxes, but not this one).
  lemma CoarsenFloor(b: Box, r: int)
    requires r >= 1
    ensures forall i :: 0 <= i < |b| ==>
      Refine(Coarsen(b, r), r)[i].lo <= b[i].lo < Refine(Coarsen(b, r), r)[i].lo + r &&
      Refine(Coarsen(b, r), r)[i].hi <= b[i].hi < Refine(Coarsen(b, r), r)[i].hi + r
  {
    var f := Refine(Coarsen(b, r), r);
    forall i | 0 <= i < |b|
      ensures f[i].lo <= b[i].lo < f[i].lo + r && f[i].hi <= b[i].hi < f[i].hi + r
    {
      assert f[i].lo == (b[i].lo / r) * r && f[i].hi == (b[i].hi / r) * r;
    }
  }

  lemma ModMul(x: int, r: int)
    requires r >= 1
    ensures (x * r) % r == 0
  {
    MulDiv(x, r);
  }

  // A refined box is a box, and a refined box is aligned to the level below.
  lemma RefineValid(b: Box, r: int)
    requires r >= 1 && Valid(b)
    ensures Valid(Refine(b, r)) && Aligned(Refine(b, r), r)
  {
    var f := Refine(b, r);
    forall i | 0 <= i < |b|
      ensures 0 <= f[i].lo < f[i].hi && f[i].lo % r == 0 && f[i].hi % r == 0
    {
      ModMul(b[i].lo, r);
      ModMul(b[i].hi, r);
      MulMono(b[i].hi, b[i].lo, r);
      MulMono(0, b[i].lo, r);
    }
  }

  // Coarsening an aligned box keeps it a box.
  lemma CoarsenValid(b: Box, r: int)
    requires r >= 1 && Valid(b) && Aligned(b, r)
    ensures Valid(Coarsen(b, r))
  {
    forall i | 0 <= i < |b|
      ensures 0 <= b[i].lo / r < b[i].hi / r
    {
      var lo, hi := b[i].lo / r, b[i].hi / r;
      assert b[i].lo == lo * r && b[i].hi == hi * r;
      MulMono(hi, lo, r);
      MulMono(lo, -1, r);
    }
  }

  // ---------------------------------------------------------------- cell counts

  // A refined box has r^d times the cells.
  lemma CellsRefine(b: Box, r: int)
    requires r >= 1
    ensures Cells(Refine(b, r)) == Pow(r, |b|) * Cells(b)
    decreases |b|
  {
    if |b| > 0 {
      assert Refine(b, r)[1..] == Refine(b[1..], r);
      CellsRefine(b[1..], r);
      var w := b[0].hi - b[0].lo;
      calc {
        Cells(Refine(b, r));
        (b[0].hi * r - b[0].lo * r) * Cells(Refine(b[1..], r));
        (w * r) * (Pow(r, |b| - 1) * Cells(b[1..]));
        { MulAssoc(w, r, Pow(r, |b| - 1), Cells(b[1..])); }
        (r * Pow(r, |b| - 1)) * (w * Cells(b[1..]));
      }
    }
  }

  lemma MulAssoc(w: int, r: int, p: int, c: int)
    ensures (w * r) * (p * c) == (r * p) * (w * c)
  {
  }

  // A box shares all of its cells with itself.
  lemma SharedSelf(b: Box)
    requires Valid(b)
    ensures Shared(b, b) == Cells(b)
    decreases |b|
  {
    if |b| > 0 {
      SharedSelf(b[1..]);
    }
  }

  // Refining both boxes multiplies the shared cells by r^d.
  lemma SharedRefine(a: Box, b: Box, r: int)
    requires r >= 1 && |a| == |b|
    ensures Shared(Refine(a, r), Refine(b, r)) == Pow(r, |a|) * Shared(a, b)
    decreases |a|
  {
    if |a| > 0 {
      assert Refine(a, r)[1..] == Refine(a[1..], r);
      assert Refine(b, r)[1..] == Refine(b[1..], r);
      SharedRefine(a[1..], b[1..], r);
      var w := Max(Min(a[0].hi, b[0].hi) - Max(a[0].lo, b[0].lo), 0);
      ScaleOverlap(a[0], b[0], r);
      MulAssoc(w, r, Pow(r, |a| - 1), Shared(a[1..], b[1..]));
    }
  }

  lemma ScaleOverlap(x: Range, y: Range, r: int)
    requires r >= 1
    ensures Max(Min(x.hi * r, y.hi * r) - Max(x.lo * r, y.lo * r), 0)
         == Max(Min(x.hi, y.hi) - Max(x.lo, y.lo), 0) * r
  {
    MulMono(x.hi, y.hi, r);
    MulMono(x.lo, y.lo, r);
    var d := Min(x.hi, y.hi) - Max(x.lo, y.lo);
    assert Min(x.hi * r, y.hi * r) - Max(x.lo * r, y.lo * r) == d * r;
    if d <= 0 {
      assert d * r <= 0;
    }
  }

  lemma MulMono(x: int, y: int, r: int)
    requires r >= 1
    ensures x <= y <==> x * r <= y * r
  {
    if x <= y {
      assert y * r - x * r == (y - x) * r;
    } else {
      assert x * r - y * r == (x - y) * r;
    }
  }

  // ---------------------------------------------------------------- overlap

  // _overlap and _shared_cells agree: two boxes overlap exactly when they share a cell.
  lemma OverlapIffShared(a: Box, b: Box)
    requires |a| == |b|
    ensures Overlap(a, b) <==> Shared(a, b) > 0
    decreases |a|
  {
    if |a| > 0 {
      OverlapIffShared(a[1..], b[1..]);
      SharedNonNegative(a[1..], b[1..]);
      var w := Max(Min(a[0].hi, b[0].hi) - Max(a[0].lo, b[0].lo), 0);
      assert Overlap(a, b) <==> w > 0 && Overlap(a[1..], b[1..]) by {
        if Overlap(a[1..], b[1..]) && w > 0 {
          forall i | 0 <= i < |a|
            ensures Max(a[i].lo, b[i].lo) < Min(a[i].hi, b[i].hi)
          {
            if i > 0 { assert a[i] == a[1..][i - 1] && b[i] == b[1..][i - 1]; }
          }
        }
        if Overlap(a, b) {
          forall i | 0 <= i < |a| - 1
            ensures Max(a[1..][i].lo, b[1..][i].lo) < Min(a[1..][i].hi, b[1..][i].hi)
          {
            assert a[1..][i] == a[i + 1] && b[1..][i] == b[i + 1];
          }
        }
      }
      PositiveProduct(w, Shared(a[1..], b[1..]));
    }
  }

  lemma SharedNonNegative(a: Box, b: Box)
    requires |a| == |b|
    ensures Shared(a, b) >= 0
    decreases |a|
  {
    if |a| > 0 {
      SharedNonNegative(a[1..], b[1..]);
    }
  }

  lemma PositiveProduct(x: int, y: int)
    requires x >= 0 && y >= 0
    ensures x * y > 0 <==> x > 0 && y > 0
  {
    if x > 0 && y > 0 {
      assert x * y >= y;
    }
  }
}
