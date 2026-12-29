// scope-profiler regions of the AMReX drivers, named as the patchwork drivers name theirs
// (b2.setup, b4.fill, b6.migrate, ...), so a catalogue page compares the two codes.
//
// `profile_out=<prefix>` (ParmParse) profiles a run into <prefix>_rank<NNNNN>.spt, one file per
// rank, which `scope-profiler import-native` merges into one profile (run_code.py --merge does
// it for the profiling cases). Without it the regions cost nothing: scope-profiler ignores them
// before sp_init.

#pragma once

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <sys/resource.h>

#include <string>

#include "scope_profiler.h"

namespace bench {

// Profiling of the run, from `profile_out`, from construction to destruction (before
// amrex::Finalize).
class Profile {
  public:
    explicit Profile(amrex::ParmParse& pp) {
        std::string prefix;
        pp.query("profile_out", prefix);
        on_ = !prefix.empty();
        if (on_) sp_init(prefix.c_str(), amrex::ParallelDescriptor::MyProc());
    }
    ~Profile() {
        if (on_) sp_finalize();
    }
    Profile(const Profile&) = delete;
    Profile& operator=(const Profile&) = delete;

  private:
    bool on_ = false;
};

// Consecutive timed parts: next() ends the open region and begins the next, with its work
// (cells, markers) per call; stop() ends the open one.
class Phases {
  public:
    void next(const char* name, double work = -1.0) {
        stop();
        open_ = sp_region(name);
        if (open_ < 0) return;
        sp_begin(open_);
        if (work >= 0) sp_work(work);
    }
    void stop() {
        if (open_ >= 0) sp_end(open_);
        open_ = -1;
    }
    ~Phases() { stop(); }

  private:
    int open_ = -1;
};

// The cells of the boxes this rank holds.
inline double local_cells(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) {
    double cells = 0;
    for (int i = 0; i < ba.size(); ++i) {
        if (dm[i] == amrex::ParallelDescriptor::MyProc()) cells += double(ba[i].numPts());
    }
    return cells;
}

// The largest peak resident memory of one rank in MB (collective).
inline double peak_mb() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    double peak = usage.ru_maxrss / 1024.0;  // Linux: kB
    amrex::ParallelDescriptor::ReduceRealMax(peak);
    return peak;
}

}  // namespace bench
