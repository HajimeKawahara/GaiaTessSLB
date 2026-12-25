// Find one earlier Kepler/K2 anchor and one later TESS anchor per period.
// Enumerate every integer separation in the allowed catalog interval.
// The split in the section index separates the two missions. Each must
// have a positive signed anchor and contribute to the rank.
// All dates are BTJD. Missed measurements do not contribute to either sum.
// A rotation transports the peaks with the valid scores, preserving gaps.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void mission_scan(
    const double *limits, const int *index, const int *valid,
    const double *times, const double *score, const int *peaks,
    const int *rotation, const int sections, const int seeds, const int trials, const int split,
    const double nominal, const double sigma, const double width, double *out)
{
    const double lo = std::max({nominal - 3.*sigma, nominal*.5, width/.12});
    const double hi = std::min(nominal + 3.*sigma, nominal*1.5);
    std::vector<double> position(seeds);
    std::vector<int> seen;
    seen.reserve(48);
    for (int trial=0;trial<trials;++trial) {
        double *best = out+trial*8;
        best[0] = -10000.;
        std::fill(best+1,best+8,0.);
        const int *delta = rotation+trial*sections;
        if (lo>hi) continue;
        for (int k=0;k<seeds;++k) {
            const int s = peaks[2*k];
            const int *a = index+4*s;
            int j = peaks[2*k+1]-delta[s];
            if (j<0) j+=a[3];
            position[k] = times[a[2]+j];
        }
        for (int i=0;i<seeds;++i) for (int j=i+1;j<seeds;++j) {
            if (peaks[2*i]>=split || peaks[2*j]<split) continue;
            const double u=position[i], v=position[j];
            const double dt=v-u;
            if (dt<lo-width*.5) continue;
            const int begin=std::max(1,int(std::ceil((dt-.5*width-1.e-9)/hi)));
            const int endcycle=int(std::floor((dt+.5*width+1.e-9)/lo));
            for (int n=begin;n<=endcycle;++n) {
                const double p=std::min(hi,std::max(lo,dt/n));
                if (width>=.12*p || std::abs(dt-n*p)>width*.5) continue;
                const double center=u+(dt-n*p)*.5;
                const double distance=(p-nominal)/sigma;
                double total=0., peak=-1.e12, early=0.;
                int earlier=0;
                seen.clear();
                int anchors=0, highest=-2147483647;
                for (int s=0;s<sections;++s) {
                    const int *a=index+4*s;
                    const double start=limits[s*2], step=limits[s*2+1];
                    const double end=start+step*(a[1]-1);
                    // The anchors can be exactly on a section endpoint or a half-grid
                    // tie. Allow 1e-9 day roundoff and break ties to the later sample.
                    const int first=int(std::ceil((start-center-1.e-9)/p));
                    const int last=int(std::floor((end-center+1.e-9)/p));
                    for (int m=first;m<=last;++m) {
                        int k=int(std::floor((center+m*p-start+1.e-9)/step+.5));
                        if (k<0 || k>=a[1]) continue;
                        int t=valid[a[0]+k];
                        if (t<0) continue;
                        if (m<=highest &&
                            std::find(seen.begin(),seen.end(),m)!=seen.end()) continue;
                        seen.push_back(m);
                        highest=std::max(highest,m);
                        t+=delta[s];
                        if (t>=a[3]) t-=a[3];
                        const double z=score[a[2]+t];
                        total+=z;
                        peak=std::max(peak,z);
                        if (s<split) {
                            early+=z;
                            ++earlier;
                            if (m==0 && z>=2.) ++anchors;
                        } else if (m==n && z>=2.) ++anchors;
                    }
                }
                if (anchors!=2) continue;
                ++best[7];
                const double count=double(seen.size());
                const double rank=std::min({total/std::sqrt(count),
                    std::sqrt(2./(count-1.))*(total-peak),
                    std::sqrt(2./earlier)*early,
                    std::sqrt(2./(count-earlier))*(total-early)}) - distance*distance*.125;
                if (rank>best[0]) {
                    best[0]=rank;
                    best[1]=center;
                    best[2]=p;
                    best[3]=i;
                    best[4]=j;
                    best[5]=n;
                    best[6]=count;
                }
            }
        }
    }
}
