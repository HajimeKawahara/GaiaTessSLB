// Common circular offsets among the valid trial times in each sector.
// Each entry is an index in one sector. A hypothesis has one entry per
// covered cycle. The two columns refer to the original and reflected flux.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" void rank_peaks(
    const double* values, const int32_t* entries, const int32_t* starts,
    const double* costs, const int32_t* offsets, const int trials, const int models,
    double* out)
{
    for (int j=0; j<trials; ++j) {
        double peak[2]={-1.e99,-1.e99};
        int index[2]={-1,-1};
        for (int m=0; m<models; ++m) {
            const int32_t first=starts[m], last=starts[m+1], n=last-first;
            if (n<2) continue;
            double sums[2]={0.,0.};
            double best[2]={-1.e99,-1.e99};
            for (int h=first; h<last; ++h) {
                const int32_t* r=entries+4*h;
                int t=r[0]+offsets[r[1]*trials+j];
                if (t>=r[2]) t-=r[2];
                const double* x=values+2*(t+r[3]);
                sums[0]+=x[0]; sums[1]+=x[1];
                best[0]=std::max(x[0],best[0]); best[1]=std::max(x[1],best[1]);
            }
            const double a=std::sqrt(n), b=std::sqrt((n-1)*0.5);
            for (int k=0; k<2; ++k) {
                const double z=std::min(sums[k]/a,(sums[k]-best[k])/b)-costs[m];
                if (z>peak[k]) {peak[k]=z;index[k]=m;}
            }
        }
        for (int k=0;k<2;++k) {
            out[4*j+2*k]=peak[k];
            out[4*j+2*k+1]=index[k];
        }
    }
}
