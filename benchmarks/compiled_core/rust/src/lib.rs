//! Halo and restriction schedules of a patch hierarchy: the geometry of
//! patchwork's HaloExchange (bilinear) and Restriction, computed in one call.
//!
//! A prototype for the "compiled core" question: the same algorithm as
//! cpp/schedule.cpp, behind the same C ABI (ctypes), so that the two differ only
//! in the language. Serial: every patch is on rank 0, the halo of an array
//! equals the schedule's width.

use std::slice;

const MAXD: usize = 3;

#[derive(Clone, Copy, Default)]
struct IBox {
    lo: [i64; MAXD],
    hi: [i64; MAXD],
}

struct Level {
    patches: Vec<usize>,
    own: Vec<IBox>,
    size: [i64; MAXD],
    nbins: [i64; MAXD],
    start: Vec<usize>,
    members: Vec<usize>,
    stamp: Vec<u64>,
    query: u64,
    shifts: Vec<[i64; MAXD]>,
    shape: [i64; MAXD],
}

#[derive(Default)]
pub struct Schedule {
    d: usize,
    same: Vec<i64>,
    buffers: Vec<i64>,
    coarse: Vec<i64>,
    offsets: Vec<i64>,
    storage: Vec<i64>,
    flat: Vec<i64>,
    weights: Vec<f64>,
    restrict_rows: Vec<i64>,
    // the same as gather/scatter indices into one flat array per field (patch storages, halos
    // included, one after the other) and one flat array of all coarse buffers
    storage_offset: Vec<i64>,
    buffer_offset: Vec<i64>,
    same_src: Vec<i64>,
    same_tgt: Vec<i64>,
    coarse_src: Vec<i64>,
    coarse_tgt: Vec<i64>,
    interp_tgt: Vec<i64>,
    interp_src: Vec<i64>,
    restrict_levels: Vec<i64>,
    restrict_coarse: Vec<i64>,
    restrict_fine: Vec<i64>,
    samples: i64,
}

#[inline]
fn overlap(a: &IBox, b: &IBox, d: usize) -> Option<IBox> {
    let mut out = IBox::default();
    for k in 0..d {
        out.lo[k] = a.lo[k].max(b.lo[k]);
        out.hi[k] = a.hi[k].min(b.hi[k]);
        if out.lo[k] >= out.hi[k] {
            return None;
        }
    }
    Some(out)
}

/// Visit every point of `[lo, hi)` in C order (the last axis fastest), as level indices.
#[inline]
fn for_each_point(d: usize, lo: &[i64; MAXD], hi: &[i64; MAXD], mut visit: impl FnMut(&[i64; MAXD])) {
    for k in 0..d {
        if lo[k] >= hi[k] {
            return;
        }
    }
    let mut at = *lo;
    loop {
        visit(&at);
        let mut k = d;
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            at[k] += 1;
            if at[k] < hi[k] {
                break;
            }
            at[k] = lo[k];
        }
    }
}

/// Mark the points of `part` (level indices) in a C-ordered mask of `shape` starting at `origin`.
#[inline]
fn mark(mask: &mut [u8], d: usize, shape: &[i64; MAXD], part: &IBox, origin: &[i64; MAXD]) {
    let mut lo = [0; MAXD];
    let mut hi = [1; MAXD];
    for k in 0..d {
        lo[k] = part.lo[k] - origin[k];
        hi[k] = part.hi[k] - origin[k];
    }
    for_each_point(d, &lo, &hi, |at| {
        let mut flat = 0;
        for k in 0..d {
            flat = flat * shape[k] + at[k];
        }
        mask[flat as usize] = 1;
    });
}

struct Builder<'a> {
    d: usize,
    n: usize,
    level_of: &'a [i64],
    boxes: &'a [i64],
    ratio: i64,
    base: [i64; MAXD],
    periodic: [bool; MAXD],
    nodal: [bool; MAXD],
    width: i64,
    levels: Vec<Level>,
    base_domain: Vec<u8>,
    whole: bool,
    flat_indices: bool,
    out: Schedule,
}

/// Visit every point of a box given as `lo0, hi0, lo1, hi1, ...`.
#[inline]
fn each(d: usize, bx: &[i64], visit: impl FnMut(&[i64; MAXD])) {
    let mut lo = [0; MAXD];
    let mut hi = [1; MAXD];
    for k in 0..d {
        lo[k] = bx[2 * k];
        hi[k] = bx[2 * k + 1];
    }
    for_each_point(d, &lo, &hi, visit);
}

impl<'a> Builder<'a> {
    fn cells(&self, p: usize) -> IBox {
        let mut b = IBox::default();
        for k in 0..self.d {
            b.lo[k] = self.boxes[(p * self.d + k) * 2];
            b.hi[k] = self.boxes[(p * self.d + k) * 2 + 1];
        }
        b
    }

    fn own(&self, p: usize) -> IBox {
        let mut b = self.cells(p);
        for k in 0..self.d {
            b.hi[k] += self.nodal[k] as i64;
        }
        b
    }

    fn setup(&mut self) {
        let d = self.d;
        let max_level = self.level_of.iter().copied().max().unwrap_or(0) as usize;
        let mut scale = 1;
        for l in 0..=max_level {
            let patches: Vec<usize> = (0..self.n).filter(|&p| self.level_of[p] as usize == l).collect();
            let own: Vec<IBox> = patches.iter().map(|&p| self.own(p)).collect();
            let mut shape = [1; MAXD];
            let mut size = [1; MAXD];
            let mut nbins = [1; MAXD];
            let mut total_bins = 1usize;
            for k in 0..d {
                shape[k] = self.base[k] * scale;
                let mean = if own.is_empty() {
                    1.0
                } else {
                    own.iter().map(|b| (b.hi[k] - b.lo[k]) as f64).sum::<f64>() / own.len() as f64
                };
                size[k] = (mean.ceil() as i64).max(1);
                nbins[k] = (shape[k] + self.nodal[k] as i64 - 1) / size[k] + 1;
                total_bins *= nbins[k] as usize;
            }
            let bins_of = |b: &IBox, visit: &mut dyn FnMut(usize)| {
                let mut lo = [0; MAXD];
                let mut hi = [1; MAXD];
                for k in 0..d {
                    lo[k] = b.lo[k].div_euclid(size[k]).max(0);
                    hi[k] = ((b.hi[k] - 1).div_euclid(size[k])).min(nbins[k] - 1) + 1;
                }
                for_each_point(d, &lo, &hi, |at| {
                    let mut flat = 0;
                    for k in 0..d {
                        flat = flat * nbins[k] + at[k];
                    }
                    visit(flat as usize);
                });
            };
            let mut start = vec![0usize; total_bins + 1];
            for b in &own {
                bins_of(b, &mut |bin| start[bin + 1] += 1);
            }
            for b in 0..total_bins {
                start[b + 1] += start[b];
            }
            let mut members = vec![0usize; start[total_bins]];
            let mut fill = start[..total_bins].to_vec();
            for (m, b) in own.iter().enumerate() {
                bins_of(b, &mut |bin| {
                    members[fill[bin]] = m;
                    fill[bin] += 1;
                });
            }
            let mut shifts: Vec<[i64; MAXD]> = vec![[0; MAXD]];
            for k in 0..d {
                let mut next = Vec::new();
                for s in &shifts {
                    if self.periodic[k] {
                        for delta in [-shape[k], 0, shape[k]] {
                            let mut t = *s;
                            t[k] = delta;
                            next.push(t);
                        }
                    } else {
                        next.push(*s);
                    }
                }
                shifts = next;
            }
            let count = patches.len();
            self.levels.push(Level {
                patches,
                own,
                size,
                nbins,
                start,
                members,
                stamp: vec![0; count],
                query: 0,
                shifts,
                shape,
            });
            scale *= self.ratio;
        }
        let cells0: i64 = self.base[..d].iter().product();
        self.base_domain = vec![0; cells0 as usize];
        let level0: Vec<usize> = self.levels[0].patches.clone();
        for p in level0 {
            let b = self.cells(p);
            let base = self.base;
            let domain = &mut self.base_domain;
            for_each_point(d, &b.lo, &b.hi, |at| {
                let mut flat = 0;
                for k in 0..d {
                    flat = flat * base[k] + at[k];
                }
                domain[flat as usize] = 1;
            });
        }
        self.whole = self.base_domain.iter().all(|&v| v != 0);
    }

    /// The patches of a level that may overlap `query` or one of its periodic images (positions, sorted).
    fn near(level: &mut Level, d: usize, query: &IBox, found: &mut Vec<usize>) {
        found.clear();
        level.query += 1;
        let stamp = level.query;
        for s in &level.shifts {
            let mut lo = [0; MAXD];
            let mut hi = [1; MAXD];
            let mut empty = false;
            for k in 0..d {
                let ilo = query.lo[k] - s[k];
                let ihi = query.hi[k] - s[k];
                if ilo >= ihi {
                    empty = true;
                }
                lo[k] = ilo.div_euclid(level.size[k]).max(0);
                hi[k] = (ihi - 1).div_euclid(level.size[k]).min(level.nbins[k] - 1) + 1;
            }
            if empty {
                continue;
            }
            let (start, members, marks) = (&level.start, &level.members, &mut level.stamp);
            let nbins = level.nbins;
            for_each_point(d, &lo, &hi, |at| {
                let mut flat = 0;
                for k in 0..d {
                    flat = flat * nbins[k] + at[k];
                }
                let flat = flat as usize;
                for &m in &members[start[flat]..start[flat + 1]] {
                    if marks[m] != stamp {
                        marks[m] = stamp;
                        found.push(m);
                    }
                }
            });
        }
        found.sort_unstable();
    }

    fn in_domain(&self, l: usize, index: &[i64; MAXD]) -> bool {
        let d = self.d;
        let level = &self.levels[l];
        if self.whole {
            for k in 0..d {
                if !self.periodic[k] && (index[k] < 0 || index[k] >= level.shape[k] + self.nodal[k] as i64) {
                    return false;
                }
            }
            return true;
        }
        let scale = level.shape[0] / self.base[0];
        'corners: for c in 0..(1usize << d) {
            let mut flat = 0;
            for k in 0..d {
                let bit = (c >> (d - 1 - k)) & 1 == 1;
                if bit && !self.nodal[k] {
                    continue 'corners;
                }
                let mut v = index[k] - bit as i64;
                if self.periodic[k] {
                    v = v.rem_euclid(level.shape[k]);
                } else if v < 0 || v >= level.shape[k] {
                    continue 'corners;
                }
                flat = flat * self.base[k] + v.div_euclid(scale);
            }
            if self.base_domain[flat as usize] != 0 {
                return true;
            }
        }
        false
    }

    fn push_box(v: &mut Vec<i64>, d: usize, b: &IBox, shift: &[i64; MAXD]) {
        for k in 0..d {
            v.push(b.lo[k] - shift[k]);
            v.push(b.hi[k] - shift[k]);
        }
    }

    fn halo(&mut self, p: usize, found: &mut Vec<usize>) {
        let d = self.d;
        let l = self.level_of[p] as usize;
        let mine = self.own(p);
        let w = self.width;
        let mut ext = mine;
        let mut eshape = [1; MAXD];
        let mut ecount = 1usize;
        for k in 0..d {
            ext.lo[k] -= w;
            ext.hi[k] += w;
            eshape[k] = ext.hi[k] - ext.lo[k];
            ecount *= eshape[k] as usize;
        }
        let mut covered = vec![0u8; ecount];
        mark(&mut covered, d, &eshape, &mine, &ext.lo);
        let mut frames = [IBox::default(); 2 * MAXD];
        for a in 0..d {
            for side in 0..2 {
                let f = &mut frames[2 * a + side];
                for k in 0..d {
                    if k == a {
                        if side == 1 {
                            f.lo[k] = mine.hi[k];
                            f.hi[k] = mine.hi[k] + w;
                        } else {
                            f.lo[k] = mine.lo[k] - w;
                            f.hi[k] = mine.lo[k];
                        }
                    } else if k < a {
                        f.lo[k] = mine.lo[k] - w;
                        f.hi[k] = mine.hi[k] + w;
                    } else {
                        f.lo[k] = mine.lo[k];
                        f.hi[k] = mine.hi[k];
                    }
                }
            }
        }
        Self::near(&mut self.levels[l], d, &ext, found);
        {
            let level = &self.levels[l];
            let out = &mut self.out;
            for &m in found.iter() {
                let q = level.patches[m];
                let theirs0 = level.own[m];
                for s in &level.shifts {
                    if q == p && s[..d].iter().all(|&v| v == 0) {
                        continue;
                    }
                    let mut theirs = theirs0;
                    for k in 0..d {
                        theirs.lo[k] += s[k];
                        theirs.hi[k] += s[k];
                    }
                    for frame in &frames[..2 * d] {
                        if let Some(part) = overlap(frame, &theirs, d) {
                            out.same.push(p as i64);
                            out.same.push(q as i64);
                            let mut so = [0; MAXD];
                            for k in 0..d {
                                so[k] = s[k] + theirs0.lo[k];
                            }
                            Self::push_box(&mut out.same, d, &part, &so);
                            Self::push_box(&mut out.same, d, &part, &mine.lo);
                            mark(&mut covered, d, &eshape, &part, &ext.lo);
                        }
                    }
                }
            }
        }
        self.out.offsets.push((self.out.weights.len() >> d) as i64);
        if l == 0 {
            return;
        }
        let mut points: Vec<i64> = Vec::new();
        {
            let zero = [0; MAXD];
            let mut flat = 0usize;
            for_each_point(d, &zero, &eshape, |at| {
                if covered[flat] == 0 {
                    let mut index = [0; MAXD];
                    for k in 0..d {
                        index[k] = at[k] + ext.lo[k];
                    }
                    if self.in_domain(l, &index) {
                        points.extend_from_slice(&index[..d]);
                    }
                }
                flat += 1;
            });
        }
        let npoints = points.len() / d;
        if npoints == 0 {
            return;
        }
        let ratio = self.ratio as f64;
        let mut lower = vec![0i64; npoints * d];
        let mut fraction = vec![0f64; npoints * d];
        let mut bufbox = IBox { lo: [i64::MAX; MAXD], hi: [i64::MIN; MAXD] };
        {
            let coarse = &self.levels[l - 1];
            for i in 0..npoints {
                for k in 0..d {
                    let fine = points[i * d + k] as f64;
                    let position = if self.nodal[k] { fine / ratio } else { (fine + 0.5) / ratio - 0.5 };
                    let mut lo = position.floor() as i64;
                    let count = coarse.shape[k] + self.nodal[k] as i64;
                    if !self.periodic[k] && count >= 2 {
                        lo = lo.clamp(0, count - 2);
                    }
                    lower[i * d + k] = lo;
                    fraction[i * d + k] = position - lo as f64;
                    bufbox.lo[k] = bufbox.lo[k].min(lo);
                    bufbox.hi[k] = bufbox.hi[k].max(lo + 2);
                }
            }
        }
        let mut bshape = [1; MAXD];
        let mut bcount = 1usize;
        for k in 0..d {
            bshape[k] = bufbox.hi[k] - bufbox.lo[k];
            bcount *= bshape[k] as usize;
        }
        {
            let row = &mut self.out.buffers[p * (1 + 2 * d)..(p + 1) * (1 + 2 * d)];
            row[0] = 1;
            for k in 0..d {
                row[1 + 2 * k] = bufbox.lo[k];
                row[2 + 2 * k] = bufbox.hi[k];
            }
        }
        let mut available = vec![0u8; bcount];
        Self::near(&mut self.levels[l - 1], d, &bufbox, found);
        {
            let coarse = &self.levels[l - 1];
            let out = &mut self.out;
            for &m in found.iter() {
                let theirs0 = coarse.own[m];
                for s in &coarse.shifts {
                    let mut theirs = theirs0;
                    for k in 0..d {
                        theirs.lo[k] += s[k];
                        theirs.hi[k] += s[k];
                    }
                    if let Some(part) = overlap(&bufbox, &theirs, d) {
                        out.coarse.push(p as i64);
                        out.coarse.push(coarse.patches[m] as i64);
                        let mut so = [0; MAXD];
                        for k in 0..d {
                            so[k] = s[k] + theirs0.lo[k];
                        }
                        Self::push_box(&mut out.coarse, d, &part, &so);
                        Self::push_box(&mut out.coarse, d, &part, &bufbox.lo);
                        mark(&mut available, d, &bshape, &part, &bufbox.lo);
                    }
                }
            }
        }
        let corners = 1usize << d;
        let origin = self.cells(p).lo;
        let out = &mut self.out;
        let mut flats = [0i64; 8];
        let mut ws = [0f64; 8];
        for i in 0..npoints {
            let mut total = 0.0;
            for c in 0..corners {
                let mut weight = 1.0;
                let mut flat = 0;
                for k in 0..d {
                    let upper = (c >> (d - 1 - k)) & 1;
                    let f = fraction[i * d + k];
                    weight *= if upper == 1 { f } else { 1.0 - f };
                    flat = flat * bshape[k] + (lower[i * d + k] + upper as i64 - bufbox.lo[k]);
                }
                if available[flat as usize] == 0 {
                    weight = 0.0;
                }
                flats[c] = flat;
                ws[c] = weight;
                total += weight;
            }
            if !(total > 0.0) {
                continue;
            }
            for k in 0..d {
                out.storage.push(points[i * d + k] - origin[k] + w);
            }
            for c in 0..corners {
                out.flat.push(flats[c]);
                out.weights.push(ws[c] / total);
            }
        }
    }

    fn restriction(&mut self, p: usize, found: &mut Vec<usize>) {
        let d = self.d;
        let l = self.level_of[p] as usize;
        let fine = self.cells(p);
        let mut under = IBox::default();
        for k in 0..d {
            under.lo[k] = fine.lo[k].div_euclid(self.ratio);
            under.hi[k] = fine.hi[k].div_euclid(self.ratio) + self.nodal[k] as i64;
        }
        Self::near(&mut self.levels[l - 1], d, &under, found);
        let coarse = &self.levels[l - 1];
        for &m in found.iter() {
            let q = coarse.patches[m];
            let theirs = coarse.own[m];
            let coarse_lo = {
                let mut lo = [0; MAXD];
                for k in 0..d {
                    lo[k] = self.boxes[(q * d + k) * 2];
                }
                lo
            };
            for s in &coarse.shifts {
                let mut moved = under;
                for k in 0..d {
                    moved.lo[k] += s[k];
                    moved.hi[k] += s[k];
                }
                let Some(part) = overlap(&moved, &theirs, d) else { continue };
                let r = &mut self.out.restrict_rows;
                r.push(p as i64);
                r.push(q as i64);
                let mut region = [[0i64; 2]; MAXD];
                for k in 0..d {
                    let (b0, b1) = (part.lo[k] - s[k], part.hi[k] - s[k]);
                    region[k][0] = b0 * self.ratio;
                    region[k][1] = if self.nodal[k] { (b1 - 1) * self.ratio + 1 } else { b1 * self.ratio };
                }
                for k in 0..d {
                    r.push(region[k][0] - fine.lo[k]);
                    r.push(region[k][1] - fine.lo[k]);
                }
                for k in 0..d {
                    r.push(region[k][1] - region[k][0]);
                }
                for k in 0..d {
                    r.push(part.lo[k] - coarse_lo[k]);
                    r.push(part.hi[k] - coarse_lo[k]);
                }
                r.push(region[0][0]);
            }
        }
    }


    fn flatten(&mut self) {
        let d = self.d;
        let n = self.n;
        let w = self.width;
        let mut stride = vec![[0i64; MAXD]; n];
        let mut storage_offset = vec![0i64; n + 1];
        let mut buffer_offset = vec![0i64; n + 1];
        for p in 0..n {
            let b = self.own(p);
            let mut shape = [1; MAXD];
            let mut size = 1;
            for k in 0..d {
                shape[k] = b.hi[k] - b.lo[k] + 2 * w;
                size *= shape[k];
            }
            stride[p][d - 1] = 1;
            for k in (1..d).rev() {
                stride[p][k - 1] = stride[p][k] * shape[k];
            }
            storage_offset[p + 1] = storage_offset[p] + size;
            let row = &self.out.buffers[p * (1 + 2 * d)..(p + 1) * (1 + 2 * d)];
            let mut bsize = if row[0] != 0 { 1 } else { 0 };
            if row[0] != 0 {
                for k in 0..d {
                    bsize *= row[2 + 2 * k] - row[1 + 2 * k];
                }
            }
            buffer_offset[p + 1] = buffer_offset[p] + bsize;
        }
        let at_storage = |p: usize, at: &[i64; MAXD]| -> i64 {
            let mut flat = storage_offset[p];
            for k in 0..d {
                flat += (at[k] + w) * stride[p][k];
            }
            flat
        };
        let out = &mut self.out;
        let rlen = 2 + 4 * d;
        for row in out.same.chunks_exact(rlen) {
            let (t, s) = (row[0] as usize, row[1] as usize);
            each(d, &row[2..2 + 2 * d], |at| out.same_src.push(at_storage(s, at)));
            each(d, &row[2 + 2 * d..], |at| out.same_tgt.push(at_storage(t, at)));
        }
        for row in out.coarse.chunks_exact(rlen) {
            let (p, c) = (row[0] as usize, row[1] as usize);
            let brow = &out.buffers[p * (1 + 2 * d)..(p + 1) * (1 + 2 * d)];
            each(d, &row[2..2 + 2 * d], |at| out.coarse_src.push(at_storage(c, at)));
            let boff = buffer_offset[p];
            each(d, &row[2 + 2 * d..], |at| {
                let mut flat = 0;
                for k in 0..d {
                    flat = flat * (brow[2 + 2 * k] - brow[1 + 2 * k]) + at[k];
                }
                out.coarse_tgt.push(boff + flat);
            });
        }
        let corners = 1usize << d;
        for p in 0..n {
            for i in out.offsets[p] as usize..out.offsets[p + 1] as usize {
                let mut flat = storage_offset[p];
                for k in 0..d {
                    flat += out.storage[i * d + k] * stride[p][k];
                }
                out.interp_tgt.push(flat);
                for c in 0..corners {
                    out.interp_src.push(buffer_offset[p] + out.flat[i * corners + c]);
                }
            }
        }
        let mut samples = 1;
        for k in 0..d {
            samples *= if self.nodal[k] { 1 } else { self.ratio };
        }
        out.samples = samples;
        let ratio = self.ratio;
        let nodal = self.nodal;
        let mut current = -1;
        for row in out.restrict_rows.chunks_exact(3 + 5 * d) {
            let (f, c) = (row[0] as usize, row[1] as usize);
            if self.level_of[f] != current {
                current = self.level_of[f];
                out.restrict_levels.push(out.restrict_coarse.len() as i64);
            }
            let src = &row[2..2 + 2 * d];
            let tgt = &row[2 + 3 * d..2 + 5 * d];
            let (coarse_pts, fine_pts) = (&mut out.restrict_coarse, &mut out.restrict_fine);
            each(d, tgt, |at| {
                coarse_pts.push(at_storage(c, at));
                let mut bx = [0i64; 2 * MAXD];
                for k in 0..d {
                    let base = src[2 * k] + (at[k] - tgt[2 * k]) * ratio;
                    bx[2 * k] = base;
                    bx[2 * k + 1] = base + if nodal[k] { 1 } else { ratio };
                }
                each(d, &bx, |fine| fine_pts.push(at_storage(f, fine)));
            });
        }
        out.restrict_levels.push(out.restrict_coarse.len() as i64);
        out.storage_offset = storage_offset;
        out.buffer_offset = buffer_offset;
    }

    fn run(&mut self) {
        self.setup();
        self.out.d = self.d;
        self.out.buffers = vec![0; self.n * (1 + 2 * self.d)];
        let mut found = Vec::new();
        for p in 0..self.n {
            self.halo(p, &mut found);
        }
        self.out.offsets.push((self.out.weights.len() >> self.d) as i64);
        for l in (1..self.levels.len()).rev() {
            let patches = self.levels[l].patches.clone();
            for p in patches {
                self.restriction(p, &mut found);
            }
        }
        if self.flat_indices {
            self.flatten();
        }
    }
}

/// # Safety
/// The pointers must hold `npatches` levels, `npatches * ndim * 2` boxes and `ndim` entries each.
#[no_mangle]
pub unsafe extern "C" fn pw_schedule(
    ndim: i32,
    npatches: i64,
    level: *const i64,
    boxes: *const i64,
    ratio: i64,
    base_shape: *const i64,
    periodic: *const u8,
    nodal: *const u8,
    width: i64,
    flat: i32,
) -> *mut Schedule {
    let d = ndim as usize;
    let n = npatches as usize;
    let level_of = slice::from_raw_parts(level, n);
    let boxes = slice::from_raw_parts(boxes, n * d * 2);
    let mut base = [1; MAXD];
    let mut per = [false; MAXD];
    let mut nod = [false; MAXD];
    for k in 0..d {
        base[k] = *base_shape.add(k);
        per[k] = *periodic.add(k) != 0;
        nod[k] = *nodal.add(k) != 0;
    }
    let mut b = Builder {
        d,
        n,
        level_of,
        boxes,
        ratio,
        base,
        periodic: per,
        nodal: nod,
        width,
        levels: Vec::new(),
        base_domain: Vec::new(),
        whole: true,
        flat_indices: flat != 0,
        out: Schedule::default(),
    };
    b.run();
    Box::into_raw(Box::new(b.out))
}

/// # Safety
/// `handle` from `pw_schedule`, `sizes` four entries.
#[no_mangle]
pub unsafe extern "C" fn pw_sizes(handle: *const Schedule, sizes: *mut i64) {
    let s = &*handle;
    let d = s.d;
    *sizes = (s.same.len() / (2 + 4 * d)) as i64;
    *sizes.add(1) = (s.coarse.len() / (2 + 4 * d)) as i64;
    *sizes.add(2) = (s.storage.len() / d) as i64;
    *sizes.add(3) = (s.restrict_rows.len() / (3 + 5 * d)) as i64;
}

unsafe fn copy_to<T: Copy>(from: &[T], to: *mut T) {
    std::ptr::copy_nonoverlapping(from.as_ptr(), to, from.len());
}

/// # Safety
/// `handle` from `pw_schedule`, the outputs sized from `pw_sizes`.
#[no_mangle]
pub unsafe extern "C" fn pw_fill(
    handle: *const Schedule,
    same: *mut i64,
    buffers: *mut i64,
    coarse: *mut i64,
    offsets: *mut i64,
    storage: *mut i64,
    flat: *mut i64,
    weights: *mut f64,
    restrict_rows: *mut i64,
) {
    let s = &*handle;
    copy_to(&s.same, same);
    copy_to(&s.buffers, buffers);
    copy_to(&s.coarse, coarse);
    copy_to(&s.offsets, offsets);
    copy_to(&s.storage, storage);
    copy_to(&s.flat, flat);
    copy_to(&s.weights, weights);
    copy_to(&s.restrict_rows, restrict_rows);
}

/// Sizes of the flat indices: storage, buffers, same-level points, coarse points,
/// interpolated points, restricted points, samples per restricted point, fine levels.
///
/// # Safety
/// `handle` from `pw_schedule`, `sizes` eight entries.
#[no_mangle]
pub unsafe extern "C" fn pw_flat_sizes(handle: *const Schedule, sizes: *mut i64) {
    let s = &*handle;
    let values = [
        s.storage_offset.last().copied().unwrap_or(0),
        s.buffer_offset.last().copied().unwrap_or(0),
        s.same_src.len() as i64,
        s.coarse_src.len() as i64,
        s.interp_tgt.len() as i64,
        s.restrict_coarse.len() as i64,
        s.samples,
        s.restrict_levels.len() as i64 - 1,
    ];
    copy_to(&values, sizes);
}

/// # Safety
/// `handle` from `pw_schedule`, the outputs sized from `pw_flat_sizes`.
#[no_mangle]
pub unsafe extern "C" fn pw_flat_fill(
    handle: *const Schedule,
    storage_offset: *mut i64,
    buffer_offset: *mut i64,
    same_src: *mut i64,
    same_tgt: *mut i64,
    coarse_src: *mut i64,
    coarse_tgt: *mut i64,
    interp_tgt: *mut i64,
    interp_src: *mut i64,
    restrict_levels: *mut i64,
    restrict_coarse: *mut i64,
    restrict_fine: *mut i64,
) {
    let s = &*handle;
    copy_to(&s.storage_offset, storage_offset);
    copy_to(&s.buffer_offset, buffer_offset);
    copy_to(&s.same_src, same_src);
    copy_to(&s.same_tgt, same_tgt);
    copy_to(&s.coarse_src, coarse_src);
    copy_to(&s.coarse_tgt, coarse_tgt);
    copy_to(&s.interp_tgt, interp_tgt);
    copy_to(&s.interp_src, interp_src);
    copy_to(&s.restrict_levels, restrict_levels);
    copy_to(&s.restrict_coarse, restrict_coarse);
    copy_to(&s.restrict_fine, restrict_fine);
}

/// # Safety
/// `handle` from `pw_schedule`, freed once.
#[no_mangle]
pub unsafe extern "C" fn pw_free(handle: *mut Schedule) {
    drop(Box::from_raw(handle));
}
