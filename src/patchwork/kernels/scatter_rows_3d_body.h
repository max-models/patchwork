/* The body of the scatter_rows_3d C kernel for one marker element type, included by
 * scatter_rows_3d_c.c once per type after it defines SR_REAL (double or float) and
 * SR_SUFFIX (float64 or float32), with its helpers: defines scatter_rows_3d_<suffix>,
 * the markers' rows and values of type SR_REAL, the field and the arithmetic double.
 * Undefines the two at the end.
 */
#define SR_CAT_(a, b) a##_##b
#define SR_CAT(a, b) SR_CAT_(a, b)
#define SR_NAME(name) SR_CAT(name, SR_SUFFIX)

static void SR_NAME(deposit_i64)(int64_t first, int64_t last, const SR_REAL *restrict px,
                    const SR_REAL *restrict py, const SR_REAL *restrict pz,
                    const SR_REAL *restrict values, double *restrict field,
                    double lower_x, double lower_y, double lower_z,
                    double ix, double iy, double iz, int64_t num_x, int64_t num_y,
                    int64_t num_z, int64_t periodic_x, int64_t periodic_y,
                    int64_t periodic_z) {
    const int64_t last_x = num_x - 2 + periodic_x, last_y = num_y - 2 + periodic_y;
    const int64_t last_z = num_z - 2 + periodic_z;
    for (int64_t m = first; m < last; ++m) {
        const double v = values[m];
        if (v == 0.0) continue;
        const double rx = wrapped((px[m] - lower_x) * ix, num_x, periodic_x);
        const int64_t il = left_of(rx, last_x);
        const double fx = fraction(rx, il);
        const int64_t ir = right_of(il, num_x);
        const double ry = wrapped((py[m] - lower_y) * iy, num_y, periodic_y);
        const int64_t jl = left_of(ry, last_y);
        const double fy = fraction(ry, jl);
        const int64_t jr = right_of(jl, num_y);
        const double rz = wrapped((pz[m] - lower_z) * iz, num_z, periodic_z);
        const int64_t kl = left_of(rz, last_z);
        const double fz = fraction(rz, kl);
        const int64_t kr = right_of(kl, num_z);
        const double gx = 1.0 - fx, gy = 1.0 - fy, gz = 1.0 - fz;
        const double w00 = gx * gy, w01 = gx * fy, w10 = fx * gy, w11 = fx * fy;
        const int64_t r00 = (il * num_y + jl) * num_z, r01 = (il * num_y + jr) * num_z;
        const int64_t r10 = (ir * num_y + jl) * num_z, r11 = (ir * num_y + jr) * num_z;
        if (kr == kl + 1) {
            const pair_t along = {gz * v, fz * v};
            add_pair(field + r00 + kl, w00 * along);
            add_pair(field + r01 + kl, w01 * along);
            add_pair(field + r10 + kl, w10 * along);
            add_pair(field + r11 + kl, w11 * along);
        } else {
            /* the periodic wrap along z: the upper node is the first one */
            field[r00 + kl] += w00 * gz * v;
            field[r00 + kr] += w00 * fz * v;
            field[r01 + kl] += w01 * gz * v;
            field[r01 + kr] += w01 * fz * v;
            field[r10 + kl] += w10 * gz * v;
            field[r10 + kr] += w10 * fz * v;
            field[r11 + kl] += w11 * gz * v;
            field[r11 + kr] += w11 * fz * v;
        }
    }
}

static void SR_NAME(deposit_i32)(int64_t first, int64_t last, const SR_REAL *restrict px,
                        const SR_REAL *restrict py, const SR_REAL *restrict pz,
                        const SR_REAL *restrict values, double *restrict field,
                        double lower_x, double lower_y, double lower_z,
                        double ix, double iy, double iz, int64_t num_x, int64_t num_y,
                        int64_t num_z, int64_t periodic_x, int64_t periodic_y,
                        int64_t periodic_z) {
    const double lx = (double)(num_x - 2 + periodic_x), ly = (double)(num_y - 2 + periodic_y);
    const double lz = (double)(num_z - 2 + periodic_z);
    const double inx = 1.0 / (double)num_x, iny = 1.0 / (double)num_y;
    const double inz = 1.0 / (double)num_z;
    const double tx = periodic_x ? (double)num_x : 0.0, ty = periodic_y ? (double)num_y : 0.0;
    const double tz = periodic_z ? (double)num_z : 0.0;
    const int32_t sx = (int32_t)num_x, sy = (int32_t)num_y, sz = (int32_t)num_z;
    const double ux = lx + 1.0, uy = ly + 1.0, uz = lz + 1.0; /* the cells per axis */
    int32_t key[PAD], a00[PAD], a01[PAD], a10[PAD], a11[PAD], ckl[PAD], ckr[PAD];
    double w[8][PAD], fx[PAD], fy[PAD], fz[PAD];
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    v4d lanes[8] = {{0.0}};
    int32_t run = -1, run_node[8] = {0};
    for (int64_t start = first; start < last; start += SUB) {
        const int count = last - start < SUB ? (int)(last - start) : SUB;
        const SR_REAL *restrict bx = px + start, *restrict by = py + start;
        const SR_REAL *restrict bz = pz + start, *restrict bv = values + start;
        /* two vector passes, cells then weights: faster than one loop (3.3 against
         * 3.8 ns per sorted marker on an Arrow Lake core). A block whose markers all lie
         * in [0, cells) on every axis (the usual case after the push's boundaries) takes
         * the plain cell, without the wrap and the clamps: the same cells and fractions */
        int outside = 0;
        #pragma omp simd reduction(| : outside)
        for (int i = 0; i < count; ++i) {
            const double rx = (bx[i] - lower_x) * ix, ry = (by[i] - lower_y) * iy;
            const double rz = (bz[i] - lower_z) * iz;
            outside |= !((rx >= 0.0) & (rx < ux) & (ry >= 0.0) & (ry < uy) & (rz >= 0.0) &
                         (rz < uz));
            const int32_t il = (int32_t)rx, jl = (int32_t)ry, kl = (int32_t)rz;
            fx[i] = rx - (double)il;
            fy[i] = ry - (double)jl;
            fz[i] = rz - (double)kl;
            const int32_t ir = il + 1 == sx ? 0 : il + 1, jr = jl + 1 == sy ? 0 : jl + 1;
            const int32_t kr = kl + 1 == sz ? 0 : kl + 1;
            a00[i] = (il * sy + jl) * sz;
            a01[i] = (il * sy + jr) * sz;
            a10[i] = (ir * sy + jl) * sz;
            a11[i] = (ir * sy + jr) * sz;
            ckl[i] = kl;
            ckr[i] = kr;
            key[i] = (a00[i] + kl) | -(int32_t)(bv[i] == 0.0); /* -1: skip */
        }
        if (outside)
        #pragma omp simd
        for (int i = 0; i < count; ++i) {
            int32_t il, jl, kl;
            fx[i] = cell_of((bx[i] - lower_x) * ix, tx, inx, lx, &il);
            fy[i] = cell_of((by[i] - lower_y) * iy, ty, iny, ly, &jl);
            fz[i] = cell_of((bz[i] - lower_z) * iz, tz, inz, lz, &kl);
            const int32_t ir = il + 1 == sx ? 0 : il + 1, jr = jl + 1 == sy ? 0 : jl + 1;
            const int32_t kr = kl + 1 == sz ? 0 : kl + 1;
            a00[i] = (il * sy + jl) * sz;
            a01[i] = (il * sy + jr) * sz;
            a10[i] = (ir * sy + jl) * sz;
            a11[i] = (ir * sy + jr) * sz;
            ckl[i] = kl;
            ckr[i] = kr;
            key[i] = (a00[i] + kl) | -(int32_t)(bv[i] == 0.0); /* -1: skip */
        }
        int breaks = 0; /* cell changes between live neighbours */
        #pragma omp simd reduction(+ : breaks)
        for (int i = 1; i < count; ++i)
            breaks += (key[i] != key[i - 1]) & (key[i] >= 0) & (key[i - 1] >= 0);
        #pragma omp simd
        for (int i = 0; i < count; ++i) {
            const double v = bv[i];
            const double gx = 1.0 - fx[i], gy = 1.0 - fy[i];
            const double az = (1.0 - fz[i]) * v, bzv = fz[i] * v;
            const double w00 = gx * gy, w01 = gx * fy[i], w10 = fx[i] * gy;
            const double w11 = fx[i] * fy[i];
            w[0][i] = w00 * az;
            w[1][i] = w00 * bzv;
            w[2][i] = w01 * az;
            w[3][i] = w01 * bzv;
            w[4][i] = w10 * az;
            w[5][i] = w10 * bzv;
            w[6][i] = w11 * az;
            w[7][i] = w11 * bzv;
        }
        if (4 * breaks > count) {
            /* short runs: each marker straight into its eight nodes from the weights
             * above (on markers out of cell order this is faster than the 64-bit
             * version's scalar loop, 4.3 against 5.0 ns on drifted markers); the open
             * run first */
            if (run >= 0) flush(field, acc, lanes, run_node);
            run = -1;
            for (int i = 0; i < count; ++i) {
                if (key[i] < 0) continue;
                const int32_t kl = ckl[i], kr = ckr[i];
                double *f00 = field + a00[i], *f01 = field + a01[i];
                double *f10 = field + a10[i], *f11 = field + a11[i];
                f00[kl] += w[0][i];
                f00[kr] += w[1][i];
                f01[kl] += w[2][i];
                f01[kr] += w[3][i];
                f10[kl] += w[4][i];
                f10[kr] += w[5][i];
                f11[kl] += w[6][i];
                f11[kr] += w[7][i];
            }
            continue;
        }
        int i = 0;
        while (i < count) {
            /* four markers of the current run: one vector add per node */
            if (run >= 0 && i + 4 <= count && key[i] == run && key[i + 3] == run
                && key[i + 1] == run && key[i + 2] == run) {
                for (int j = 0; j < 8; ++j) {
                    v4d add;
                    memcpy(&add, &w[j][i], sizeof add);
                    lanes[j] += add;
                }
                i += 4;
                continue;
            }
            const int32_t k = key[i];
            if (k >= 0) { /* a zero value deposits nothing */
                if (k != run) {
                    if (run >= 0) flush(field, acc, lanes, run_node);
                    run = k;
                    run_node[0] = a00[i] + ckl[i];
                    run_node[1] = a00[i] + ckr[i];
                    run_node[2] = a01[i] + ckl[i];
                    run_node[3] = a01[i] + ckr[i];
                    run_node[4] = a10[i] + ckl[i];
                    run_node[5] = a10[i] + ckr[i];
                    run_node[6] = a11[i] + ckl[i];
                    run_node[7] = a11[i] + ckr[i];
                }
                for (int j = 0; j < 8; ++j) acc[j] += w[j][i];
            }
            ++i;
        }
    }
    if (run >= 0) flush(field, acc, lanes, run_node);
}

/* The 32-bit version where every node index fits, the 64-bit one otherwise. */
static void SR_NAME(deposit)(int64_t first, int64_t last, const SR_REAL *restrict px,
                    const SR_REAL *restrict py, const SR_REAL *restrict pz,
                    const SR_REAL *restrict values, double *restrict field,
                    double lower_x, double lower_y, double lower_z,
                    double ix, double iy, double iz, int64_t num_x, int64_t num_y,
                    int64_t num_z, int64_t periodic_x, int64_t periodic_y,
                    int64_t periodic_z) {
    const int64_t most = INT32_MAX;
    const int fits = num_x <= most && num_y <= most && num_z <= most
                     && num_x * num_y <= most && num_x * num_y * num_z <= most;
    (fits ? SR_NAME(deposit_i32) : SR_NAME(deposit_i64))(
        first, last, px, py, pz, values, field, lower_x, lower_y, lower_z, ix, iy, iz, num_x,
        num_y, num_z, periodic_x, periodic_y, periodic_z);
}

void SR_NAME(scatter_rows_3d)(
    SR_REAL *px, const int64_t *px_shape, SR_REAL *py, const int64_t *py_shape,
    SR_REAL *pz, const int64_t *pz_shape, SR_REAL *values, const int64_t *values_shape,
    double *field, const int64_t *field_shape,
    double lower_x, double lower_y, double lower_z,
    double cell_size_x, double cell_size_y, double cell_size_z,
    int64_t num_x, int64_t num_y, int64_t num_z,
    int64_t periodic_x, int64_t periodic_y, int64_t periodic_z) {
    (void)py_shape; (void)pz_shape; (void)values_shape;
    const int64_t n = px_shape[0], nodes = field_shape[0];
    const double ix = 1.0 / cell_size_x, iy = 1.0 / cell_size_y, iz = 1.0 / cell_size_z;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    /* a grid per thread pays only with many markers per node */
    if (threads == 1 || n < 20000 || n < nodes) {
        SR_NAME(deposit)(0, n, px, py, pz, values, field, lower_x, lower_y, lower_z, ix, iy,
                         iz, num_x, num_y, num_z, periodic_x, periodic_y, periodic_z);
        return;
    }
    double *grids = calloc((size_t)threads * (size_t)nodes, sizeof(double));
    if (grids == NULL) {
        SR_NAME(deposit)(0, n, px, py, pz, values, field, lower_x, lower_y, lower_z, ix, iy,
                         iz, num_x, num_y, num_z, periodic_x, periodic_y, periodic_z);
        return;
    }
    const int64_t share = (n + threads - 1) / threads;
    #pragma omp parallel num_threads(threads)
    {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
#endif
        const int64_t first = t * share < n ? t * share : n;
        const int64_t last = first + share < n ? first + share : n;
        SR_NAME(deposit)(first, last, px, py, pz, values, grids + (size_t)t * nodes, lower_x,
                lower_y, lower_z, ix, iy, iz, num_x, num_y, num_z, periodic_x,
                periodic_y, periodic_z);
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int64_t node = 0; node < nodes; ++node) {
            double total = field[node];
            for (int k = 0; k < threads; ++k) total += grids[(size_t)k * nodes + node];
            field[node] = total;
        }
    }
    free(grids);
}

#undef SR_NAME
#undef SR_CAT
#undef SR_CAT_
#undef SR_REAL
#undef SR_SUFFIX
