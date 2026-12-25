// Fixed heights differ between OpenOrbit draws. The same circular shift of
// each sector is applied to both signs and all width and lens hypotheses.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void draw_peaks(const double *grid, const int32_t *obs,
    const int32_t *ptr, const double *amp, const int32_t *moves,
    int shifts, int models, double *out)
{
    for (int r = 0; r < shifts; ++r) {
        double best[4] = {-1.e99, -1.e99, -1.e99, -1.e99};
        int winner[4] = {-1, -1, -1, -1};
        for (int k = 0; k < models; ++k) {
            if (ptr[k+1] == ptr[k]) continue;
            double sum[2] = {0., 0.}, top[2] = {-1.e99, -1.e99};
            for (int j = ptr[k]; j < ptr[k+1]; ++j) {
                const int32_t *pos = obs + 4*j;
                int cell = pos[0] + moves[pos[1]*shifts + r];
                if (cell >= pos[2]) cell -= pos[2];
                const double *v = grid + 4*(pos[3] + cell);
                const double h = v[1]*amp[k];
                for (int d = 0; d < 2; ++d) {
                    const double diff = v[0] - (d ? -h : h);
                    const double value = std::log(std::exp(-.5*diff*diff) + v[2]) - v[3];
                    sum[d] += value;
                    top[d] = std::max(top[d], value);
                }
            }
            for (int d = 0; d < 2; ++d) {
                if (sum[d] > best[2*d]) {
                    best[2*d] = sum[d];
                    winner[2*d] = k;
                }
                if (ptr[k+1] - ptr[k] < 2) continue;
                const double score = std::min(sum[d], std::sqrt(2.)*(sum[d]-top[d]));
                if (score > best[2*d+1]) {
                    best[2*d+1] = score;
                    winner[2*d+1] = k;
                }
            }
        }
        for (int j = 0; j < 4; ++j) {
            out[8*r+2*j] = best[j];
            out[8*r+2*j+1] = winner[j];
        }
    }
}
