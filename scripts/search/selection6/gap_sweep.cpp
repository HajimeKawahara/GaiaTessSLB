// Sparse phase search on sorted Gaia transits. Each shift is common
// to all clocks of one source. The caller randomizes its order anew
// for independent comparison columns across stars.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
struct Accumulator {
    int epoch = -1;
    int count = 0;
    int visits = 0;
    long long cycle = 0;
    double high = -1e9, low = 1e9, current = 0.0, total = 0.0;
    void commit() {
        if (!count) return;
        double mean = current / count;
        total += mean;
        low = std::min(low, mean);
        high = std::max(high, mean);
        ++visits;
        current = 0.;
        count = 0;
    }
};
}

extern "C" void gap_scan(int obs, const double *time, const double *z,
                         int models, const double *grid,
                         int n, const double *shifts, double *out,
                         int *chosen, int *coverage) {
    std::vector<Accumulator> states(n);
    std::vector<int> used;
    used.reserve(n);
    for (int d = 0; d < models; ++d) {
        used.clear();
        double p = grid[3*d], center = grid[3*d+1], half = .5 * grid[3*d+2] / p;
        for (int i = 0; i < obs; ++i) {
            double phase = (time[i] - center) / p;
            double fract = phase - std::floor(phase);
            auto take = [&](double a) {
                int j = std::lower_bound(shifts,shifts+n,a-half-1.e-10) - shifts;
                for (; j < n && shifts[j] <= a+half+1.e-10; ++j) {
                    double diff = phase - shifts[j];
                    auto cycle = std::llround(diff);
                    if (!(std::abs(diff-cycle) < half)) continue;
                    auto &s = states[j];
                    if (s.epoch != d) {
                        s = Accumulator();
                        s.epoch = d;
                        used.push_back(j);
                    }
                    if (s.cycle != cycle) s.commit();
                    s.cycle = cycle;
                    s.current += z[i];
                    ++s.count;
                }
            };
            take(fract);
            if (fract < half+1.e-10) take(fract+1);
            if (fract > 1.-half-1.e-10) take(fract-1);
        }
        for (int j : used) {
            auto &s = states[j];
            s.commit();
            auto save = [&](int k,double score) {
                if (score > out[k*n+j]) {
                    out[k*n+j] = score;
                    if (j==0) chosen[k] = d;
                }
            };
            if (j==0) ++coverage[0];
            save(0,s.high);
            save(1,-s.low);
            if (s.visits >= 2) {
                if (j==0) ++coverage[1];
                double root=std::sqrt(s.visits), leave=std::sqrt(2.)/std::sqrt(s.visits-1);
                save(2,std::min(s.total/root,(s.total-s.high)*leave));
                save(3,std::min(-s.total/root,(s.low-s.total)*leave));
            }
        }
    }
}
