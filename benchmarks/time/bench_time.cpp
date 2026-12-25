// AMReX AmrLevel subcycling reference for the patchwork time driver.
//
// A two-level periodic square (16 x 16 base cells, one level-1 patch over the
// middle half, scale 2), first-order upwind advection with velocity (1, 0.5),
// explicit Euler, FluxRegister refluxing and FillPatcherFill time-interpolated
// coarse-fine ghosts. The initial blob, boxes and steps match
// benchmarks/time/compare_amrex.py (and the tests of patchwork.time).
//
// Prints one JSON line (time, level step table, run time) followed by
// `F <level> <i> <j> <value>` lines for every cell of every level, plus a final
// `# END` line.

#include <AMReX.H>
#include <AMReX_Amr.H>
#include <AMReX_AmrLevel.H>
#include <AMReX_Box.H>
#include <AMReX_BCRec.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_FluxRegister.H>
#include <AMReX_Geometry.H>
#include <AMReX_LevelBld.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_StateDescriptor.H>
#include <AMReX_TagBox.H>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

using namespace amrex;

namespace {

constexpr int Phi_Type = 0;
constexpr int NUM_STATE = 1;
constexpr int NUM_GROW = 1;
constexpr Real vx = 1.0;
constexpr Real vy = 0.5;
Real fixed_dt = 0.0;

struct NullFill {
    AMREX_GPU_DEVICE void operator()(const IntVect&, Array4<Real> const&,
                                     int, int, GeometryData const&, Real,
                                     const BCRec*, int, int) const {}
};

void nullfill(Box const& bx, FArrayBox& data, int dcomp, int numcomp,
              Geometry const& geom, Real time, const Vector<BCRec>& bcr,
              int bcomp, int scomp) {
    GpuBndryFuncFab<NullFill> func(NullFill{});
    func(bx, data, dcomp, numcomp, geom, time, bcr, bcomp, scomp);
}

// The patchwork test blob: 1 + exp(-((x-0.3)^2 + (y-0.35)^2) / 0.01).
void initdata(MultiFab& mf, const Geometry& geom) {
    const auto dx = geom.CellSizeArray();
    const auto lo = geom.ProbLoArray();
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto a = mf.array(mfi);
        ParallelFor(bx, [=](int i, int j, int k) noexcept {
            amrex::ignore_unused(k);
            const Real x = lo[0] + (i + 0.5) * dx[0];
            const Real y = lo[1] + (j + 0.5) * dx[1];
            a(i, j, k) =
                1.0 + std::exp(-((x - 0.3) * (x - 0.3) +
                                 (y - 0.35) * (y - 0.35)) /
                               0.01);
        });
    }
}

class TimeLevel : public AmrLevel {
  public:
    TimeLevel() = default;
    TimeLevel(Amr& papa, int lev, const Geometry& geom,
              const BoxArray& ba, const DistributionMapping& dm, Real time)
        : AmrLevel(papa, lev, geom, ba, dm, time) {
        if (level > 0) {
            flux_reg = std::make_unique<FluxRegister>(grids, dmap, crse_ratio,
                                                      level, NUM_STATE);
        }
    }
    ~TimeLevel() override = default;

    void initData() override { initdata(get_new_data(Phi_Type), geom); }

    void init(AmrLevel& old) override {
        auto* oldlev = static_cast<TimeLevel*>(&old);
        Real dt_new = parent->dtLevel(level);
        Real cur_time = oldlev->state[Phi_Type].curTime();
        Real prev_time = oldlev->state[Phi_Type].prevTime();
        Real dt_old = cur_time - prev_time;
        setTimeLevel(cur_time, dt_old, dt_new);
        MultiFab& S_new = get_new_data(Phi_Type);
        FillPatch(old, S_new, 0, cur_time, Phi_Type, 0, NUM_STATE);
    }

    void init() override {
        Real dt = parent->dtLevel(level);
        Real cur_time = getLevelAdv(level - 1).state[Phi_Type].curTime();
        Real prev_time = getLevelAdv(level - 1).state[Phi_Type].prevTime();
        Real dt_old =
            (cur_time - prev_time) / (Real)parent->MaxRefRatio(level - 1);
        setTimeLevel(cur_time, dt_old, dt);
        MultiFab& S_new = get_new_data(Phi_Type);
        FillCoarsePatch(S_new, 0, cur_time, Phi_Type, 0, NUM_STATE);
    }

    Real advance(Real time, Real dt, int, int) override {
        state[Phi_Type].allocOldData();
        state[Phi_Type].swapTimeLevels(dt);
        MultiFab& S_new = get_new_data(Phi_Type);

        const int finest = parent->finestLevel();
        FluxRegister* fine = nullptr;
        FluxRegister* current = nullptr;
        if (level < finest) {
            fine = &getLevelAdv(level + 1).getFluxReg();
            fine->setVal(0.0);
        }
        if (level > 0) {
            current = &getFluxReg();
        }

        MultiFab fluxes[AMREX_SPACEDIM];
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            BoxArray ba = S_new.boxArray();
            ba.surroundingNodes(dir);
            fluxes[dir].define(ba, dmap, NUM_STATE, 0);
        }

        MultiFab Sborder(grids, dmap, NUM_STATE, NUM_GROW);
        FillPatcherFill(Sborder, 0, NUM_STATE, NUM_GROW, time, Phi_Type, 0);

        const auto dx = geom.CellSizeArray();
        const Real dtdx = dt / dx[0];
        const Real dtdy = dt / dx[1];
        for (MFIter mfi(S_new); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            Array4<const Real> u = Sborder.const_array(mfi);
            Array4<Real> out = S_new.array(mfi);
            Array4<Real> fx = fluxes[0].array(mfi);
            Array4<Real> fy = fluxes[1].array(mfi);
            const Box bxf = amrex::surroundingNodes(bx, 0);
            const Box byf = amrex::surroundingNodes(bx, 1);
            ParallelFor(bxf, [=](int i, int j, int k) noexcept {
                fx(i, j, k) = vx > 0 ? vx * u(i - 1, j, k) : vx * u(i, j, k);
            });
            ParallelFor(byf, [=](int i, int j, int k) noexcept {
                fy(i, j, k) = vy > 0 ? vy * u(i, j - 1, k) : vy * u(i, j, k);
            });
            ParallelFor(bx, [=](int i, int j, int k) noexcept {
                out(i, j, k) = u(i, j, k) - dtdx * (fx(i + 1, j, k) - fx(i, j, k))
                               - dtdy * (fy(i, j + 1, k) - fy(i, j, k));
            });
            // flux registers expect the flux integrated over the face and the step
            const Real fy_scale = dt * dx[0];
            const Real fx_scale = dt * dx[1];
            ParallelFor(bxf, [=](int i, int j, int k) noexcept {
                fx(i, j, k) *= fx_scale;
            });
            ParallelFor(byf, [=](int i, int j, int k) noexcept {
                fy(i, j, k) *= fy_scale;
            });
        }

        if (current) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                current->FineAdd(fluxes[dir], dir, 0, 0, NUM_STATE, 1.0);
            }
        }
        if (fine) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                fine->CrseInit(fluxes[dir], dir, 0, 0, NUM_STATE, -1.0);
            }
        }
        counts[level]++;
        return dt;
    }

    void computeInitialDt(int finest, int, Vector<int>& n_cycle,
                          const Vector<IntVect>&, Vector<Real>& dt_level,
                          Real) override {
        if (level > 0) {
            return;
        }
        Real f = 1.0;
        for (int i = 0; i <= finest; ++i) {
            f *= n_cycle[i];
            dt_level[i] = fixed_dt / f;
        }
    }

    void computeNewDt(int finest, int, Vector<int>& n_cycle,
                      const Vector<IntVect>&, Vector<Real>&, Vector<Real>& dt_level,
                      Real, int) override {
        if (level > 0) {
            return;
        }
        Real f = 1.0;
        for (int i = 0; i <= finest; ++i) {
            f *= n_cycle[i];
            dt_level[i] = fixed_dt / f;
        }
    }

    void post_regrid(int, int) override {}

    void post_init(Real) override {
        if (level > 0) {
            return;
        }
        const int finest = parent->finestLevel();
        for (int k = finest - 1; k >= 0; --k) {
            getLevelAdv(k).avgDown();
        }
    }

    void post_timestep(int) override {
        const int finest = parent->finestLevel();
        if (level < finest) {
            reflux();
            avgDown();
            parent->getLevel(level + 1).resetFillPatcher();
        }
    }

    void errorEst(TagBoxArray&, int, int, Real, int, int) override {}

    FluxRegister& getFluxReg() { return *flux_reg; }
    void reflux() {
        getLevelAdv(level + 1)
            .getFluxReg()
            .Reflux(get_new_data(Phi_Type), 1.0, 0, 0, NUM_STATE, geom);
    }
    void avgDown() {
        if (level == parent->finestLevel()) {
            return;
        }
        TimeLevel& fine_lev = getLevelAdv(level + 1);
        MultiFab& S_fine = fine_lev.get_new_data(Phi_Type);
        MultiFab& S_crse = get_new_data(Phi_Type);
        amrex::average_down(S_fine, S_crse, fine_lev.geom, geom, 0,
                            NUM_STATE, parent->refRatio(level));
    }

    static void variableSetUp() {
        AmrLevel::desc_lst.addDescriptor(Phi_Type, IndexType::TheCellType(),
                                         StateDescriptor::Point, 0, NUM_STATE,
                                         &cell_bilinear_interp);
        int lo_bc[AMREX_SPACEDIM], hi_bc[AMREX_SPACEDIM];
        for (int i = 0; i < AMREX_SPACEDIM; ++i) {
            lo_bc[i] = hi_bc[i] = BCType::int_dir;
        }
        BCRec bc(lo_bc, hi_bc);
        StateDescriptor::BndryFunc bndryfunc(nullfill);
        bndryfunc.setRunOnGPU(true);
        AmrLevel::desc_lst.setComponent(Phi_Type, 0, "phi", bc, bndryfunc);
    }
    static void variableCleanUp() { AmrLevel::desc_lst.clear(); }

    static long counts[3];
    std::unique_ptr<FluxRegister> flux_reg;

  private:
    TimeLevel& getLevelAdv(int lev) {
        return *static_cast<TimeLevel*>(&parent->getLevel(lev));
    }
};

long TimeLevel::counts[3] = {0, 0, 0};

class LevelBldTime : public LevelBld {
    void variableSetUp() override { TimeLevel::variableSetUp(); }
    void variableCleanUp() override { TimeLevel::variableCleanUp(); }
    AmrLevel* operator()() override { return new TimeLevel; }
    AmrLevel* operator()(Amr& papa, int lev, const Geometry& geom,
                         const BoxArray& ba, const DistributionMapping& dm,
                         Real time) override {
        return new TimeLevel(papa, lev, geom, ba, dm, time);
    }
};

LevelBldTime bld;

}  // namespace

LevelBld* getLevelBld() { return &bld; }

// AMReX's run-time weak hook that reads a probin file; this driver has none.
extern "C" void amrex_probinit(const int*, const int*, const int*,
                               const amrex_real*, const amrex_real*) {}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        ParmParse pp("timebench");
        int steps = 20;
        pp.query("steps", steps);
        pp.query("dt", fixed_dt);
        if (fixed_dt <= 0.0) {
            amrex::Abort("set timebench.dt");
        }

        Amr amr(getLevelBld());
        amr.init(0.0, 1.0e10);

        const double wall0 =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
        for (int step = 0; step < steps; ++step) {
            amr.coarseTimeStep(1.0e10);
        }
        const double wall1 =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();

        if (ParallelDescriptor::IOProcessor()) {
            std::printf(
                "{\"code\": \"amrex\", \"time\": %.17g, \"coarse_steps\": %ld, "
                "\"level_steps\": [%ld, %ld], \"seconds\": %.9g}\n",
                double(amr.cumTime()), TimeLevel::counts[0], TimeLevel::counts[0],
                TimeLevel::counts[1], wall1 - wall0);
            for (int lev = 0; lev <= amr.finestLevel(); ++lev) {
                MultiFab& S = amr.getLevel(lev).get_new_data(Phi_Type);
                for (MFIter mfi(S); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.validbox();
                    auto a = S.const_array(mfi);
                    for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                            std::printf("F %d %d %d %.17g\n", lev, i, j,
                                        double(a(i, j, 0)));
                        }
                    }
                }
            }
            std::printf("# END\n");
        }
    }
    amrex::Finalize();
    return 0;
}
