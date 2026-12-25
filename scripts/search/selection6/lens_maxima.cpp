// Maxima over a family of period and epoch hypotheses. The same random
// fraction of a sector is used for both signs, durations and orbit nodes.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void lens_maxima(
    const double* vals, const int32_t* rows, const int32_t* start,
    const double* penalty, const int32_t* shift,
    const int draws, const int count, double* result)
{
    for (int t = 0; t < draws; ++t) {
        double best[4] = {-1.e99, -1.e99, -1.e99, -1.e99};
        int pick[4] = {-1, -1, -1, -1};
        for (int model = 0; model < count; ++model) {
            const int first = start[model], stop = start[model+1];
            if (stop-first < 2) continue;
            double sum[2] = {0., 0.}, top[2] = {-1.e99, -1.e99};
            for (int ptr = first; ptr < stop; ++ptr) {
                const int32_t* p = rows+4*ptr;
                int row = p[0]+shift[p[1]*draws+t];
                if (row >= p[2]) row-=p[2];
                const double* v = vals+2*(p[3]+row);
                for (int col = 0; col < 2; ++col) {
                    sum[col]+=v[col];
                    top[col]=std::max(top[col],v[col]);
                }
            }
            for (int col = 0; col < 2; ++col) {
                const double z = sum[col]-penalty[model];
                const double trim = std::min(sum[col], std::sqrt(2.)*(sum[col]-top[col]))-penalty[model];
                if (z > best[2*col]) {
                    best[2*col] = z;
                    pick[2*col] = model;
                }
                if (trim > best[2*col+1]) {
                    best[2*col+1] = trim;
                    pick[2*col+1] = model;
                }
            }
        }
        for (int col = 0; col < 4; ++col) {
            result[8*t+2*col] = best[col];
            result[8*t+2*col+1] = pick[col];
        }
    }
}
