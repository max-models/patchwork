#include <AMReX.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MLEBABecLap.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_EBMultiFabUtil.H>
#include <cmath>
#include <cstdio>

using namespace amrex;

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int n = 32;
        amrex::ParmParse pp("case");
        pp.query("n", n);
        const int dim = AMREX_SPACEDIM;
        const Real radius = 0.25;
        RealBox rb({AMREX_D_DECL(0.,0.,0.)}, {AMREX_D_DECL(1.,1.,1.)});
        std::array<int,AMREX_SPACEDIM> isperiodic{AMREX_D_DECL(0,0,0)};
        Geometry::Setup(&rb, 0, isperiodic.data());
        Box domain(IntVect{AMREX_D_DECL(0,0,0)},
                   IntVect{AMREX_D_DECL(n-1,n-1,n-1)});
        Geometry geom(domain);
        BoxArray grids(domain);
        DistributionMapping dmap(grids);

        auto gshop = EB2::makeShop(EB2::SphereIF(radius,
            {AMREX_D_DECL(0.5, 0.5, 0.5)}, false));
        EB2::Build(gshop, geom, 0, 0);
        const EB2::Level& eb_level = EB2::IndexSpace::top().getLevel(geom);
        auto factory = std::make_unique<EBFArrayBoxFactory>(
            eb_level, geom, grids, dmap, Vector<int>{2,2,2}, EBSupport::full);

        MultiFab phi(grids, dmap, 1, 1, MFInfo(), *factory);
        MultiFab rhs(grids, dmap, 1, 0, MFInfo(), *factory);
        MultiFab exact_mf(grids, dmap, 1, 0, MFInfo(), *factory);
        MultiFab eb_val(grids, dmap, 1, 0, MFInfo(), *factory);
        phi.setVal(0.0);
        rhs.setVal(0.0);
        eb_val.setVal(0.0);

        const auto dx = geom.CellSizeArray();
        const Real pi = std::acos(-1.0);
#if AMREX_SPACEDIM == 2
        auto exact = [=](Real x, Real y) {
            return std::sin(pi*x)*std::sin(pi*y) + 0.3*(x + 0.2*y);
        };
        auto forcing = [=](Real x, Real y) {
            return 2.0*pi*pi*std::sin(pi*x)*std::sin(pi*y);
        };
#else
        auto exact = [=](Real x, Real y, Real z) {
            return std::sin(pi*x)*std::sin(pi*y)*std::sin(pi*z)
                 + 0.3*(x + 0.2*y + 0.1*z);
        };
        auto forcing = [=](Real x, Real y, Real z) {
            return 3.0*pi*pi*std::sin(pi*x)*std::sin(pi*y)*std::sin(pi*z);
        };
#endif

        const FabArray<EBCellFlagFab>& flags = factory->getMultiEBCellFlagFab();
        const MultiCutFab& cent = factory->getCentroid();
        const MultiCutFab& bcent = factory->getBndryCent();

        for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
            const Box& vbx = mfi.validbox();
            const Box& gbx = mfi.fabbox();
            Array4<Real> const& pf = phi.array(mfi);
            Array4<Real> const& rf = rhs.array(mfi);
            Array4<Real> const& ef = exact_mf.array(mfi);
            Array4<Real> const& bef = eb_val.array(mfi);
            auto fabtyp = flags[mfi].getType(vbx);
            if (fabtyp == FabType::covered) {
                amrex::ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    rf(i,j,k) = 0.0; ef(i,j,k) = 0.0; bef(i,j,k) = 0.0;
                });
            } else if (fabtyp == FabType::regular) {
                amrex::ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real x = (i+0.5)*dx[0];
                    Real y = (j+0.5)*dx[1];
#if AMREX_SPACEDIM == 3
                    Real z = (k+0.5)*dx[2];
                    ef(i,j,k) = exact(x,y,z);
                    rf(i,j,k) = forcing(x,y,z);
#else
                    ef(i,j,k) = exact(x,y);
                    rf(i,j,k) = forcing(x,y);
#endif
                    bef(i,j,k) = 0.0;
                });
            } else {
                Array4<const Real> const& cent_arr = cent.const_array(mfi);
                Array4<const Real> const& bcent_arr = bcent.const_array(mfi);
                Array4<const EBCellFlag> const& flag_arr = flags.const_array(mfi);
                amrex::ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real x = (i+0.5)*dx[0];
                    Real y = (j+0.5)*dx[1];
#if AMREX_SPACEDIM == 3
                    Real z = (k+0.5)*dx[2];
#endif
                    if (flag_arr(i,j,k).isCovered()) {
                        ef(i,j,k) = 0.0;
                        rf(i,j,k) = 0.0;
                        bef(i,j,k) = 0.0;
                    } else {
#if AMREX_SPACEDIM == 3
                        ef(i,j,k) = exact(x,y,z);
                        Real cx = x + cent_arr(i,j,k,0)*dx[0];
                        Real cy = y + cent_arr(i,j,k,1)*dx[1];
                        Real cz = z + cent_arr(i,j,k,2)*dx[2];
                        rf(i,j,k) = forcing(cx,cy,cz);
                        if (flag_arr(i,j,k).isSingleValued()) {
                            Real bcx = x + bcent_arr(i,j,k,0)*dx[0];
                            Real bcy = y + bcent_arr(i,j,k,1)*dx[1];
                            Real bcz = z + bcent_arr(i,j,k,2)*dx[2];
                            bef(i,j,k) = exact(bcx,bcy,bcz);
                        } else {
                            bef(i,j,k) = 0.0;
                        }
#else
                        ef(i,j,k) = exact(x,y);
                        Real cx = x + cent_arr(i,j,k,0)*dx[0];
                        Real cy = y + cent_arr(i,j,k,1)*dx[1];
                        rf(i,j,k) = forcing(cx,cy);
                        if (flag_arr(i,j,k).isSingleValued()) {
                            Real bcx = x + bcent_arr(i,j,k,0)*dx[0];
                            Real bcy = y + bcent_arr(i,j,k,1)*dx[1];
                            bef(i,j,k) = exact(bcx,bcy);
                        } else {
                            bef(i,j,k) = 0.0;
                        }
#endif
                    }
                });
            }
            amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (!vbx.contains(IntVect(AMREX_D_DECL(i,j,k)))) {
                    Real x = (i+0.5)*dx[0];
                    Real y = (j+0.5)*dx[1];
#if AMREX_SPACEDIM == 3
                    Real z = (k+0.5)*dx[2];
                    if (i < 0) x = 0.0; if (i >= n) x = 1.0;
                    if (j < 0) y = 0.0; if (j >= n) y = 1.0;
                    if (k < 0) z = 0.0; if (k >= n) z = 1.0;
                    pf(i,j,k) = exact(x,y,z);
#else
                    if (i < 0) x = 0.0; if (i >= n) x = 1.0;
                    if (j < 0) y = 0.0; if (j >= n) y = 1.0;
                    pf(i,j,k) = exact(x,y);
#endif
                }
            });
        }
        phi.FillBoundary(geom.periodicity());

        std::array<LinOpBCType,AMREX_SPACEDIM> lobc;
        std::array<LinOpBCType,AMREX_SPACEDIM> hibc;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            lobc[d] = LinOpBCType::Dirichlet;
            hibc[d] = LinOpBCType::Dirichlet;
        }
        LPInfo info;
        MLEBABecLap mleb({geom}, {grids}, {dmap}, info, {factory.get()});
        mleb.setMaxOrder(3);
        mleb.setDomainBC(lobc, hibc);
        mleb.setLevelBC(0, &phi);
        mleb.setScalars(0.0, 1.0);
        mleb.setACoeffs(0, 1.0);
        mleb.setBCoeffs(0, 1.0);
        mleb.setEBDirichlet(0, eb_val, 1.0);

        MLMG mlmg(mleb);
        mlmg.setMaxIter(100);
        mlmg.setMaxFmgIter(0);
        mlmg.setBottomMaxIter(1000);
        mlmg.setVerbose(0);
        MultiFab sol(grids, dmap, 1, 1, MFInfo(), *factory);
        sol.setVal(0.0);
        mlmg.solve({&sol}, {&rhs}, 1.0e-12, 0.0);

        MultiFab diff(grids, dmap, 1, 0, MFInfo(), *factory);
        MultiFab::Copy(diff, sol, 0, 0, 1, 0);
        MultiFab::Subtract(diff, exact_mf, 0, 0, 1, 0);
        const MultiFab& vfrc = factory->getVolFrac();
        MultiFab d2(grids, dmap, 1, 0, MFInfo(), *factory);
        MultiFab::Copy(d2, diff, 0, 0, 1, 0);
        MultiFab::Multiply(d2, diff, 0, 0, 1, 0);
        MultiFab::Multiply(d2, vfrc, 0, 0, 1, 0);
        Real l2 = std::sqrt(d2.sum(0) / vfrc.sum(0));
        EB_set_covered(diff, 0.0);
        Real mx = diff.norm0(0);
        std::printf("AMREX_EB dim=%d n=%d l2=%.6e max=%.6e vol=%.12f\n",
                    dim, n, double(l2), double(mx),
                    double(vfrc.sum(0)*AMREX_D_TERM(dx[0],*dx[1],*dx[2])));
    }
    amrex::Finalize();
}
