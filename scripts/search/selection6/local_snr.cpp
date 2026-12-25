// Local S/N only. The final event fits use scripts.common.pulse_search.fit_pulse.
// Build with -O3 -std=c++17 -shared -fPIC. Do not enable fast-math.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
using std::vector;
static constexpr double missing = std::numeric_limits<double>::quiet_NaN();
static constexpr double retry = std::numeric_limits<double>::infinity();

struct Point {
    double x, y, h, residual;
    bool keep;
};

static double median(vector<double>& v) {
    if (v.empty()) return missing;
    auto it = v.begin()+v.size()/2;
    std::nth_element(v.begin(),it,v.end());
    if (v.size()%2) return *it;
    return (*it + *std::max_element(v.begin(),it))*.5;
}

// Project both the template and observations off (1,x,x^2), then fit the
// template in that orthogonal space. Ill-conditioned fits use the SVD path.
static double fit(vector<Point>& pts, vector<double>& tmp, int inside) {
    for (int step=0;step<5;++step) {
        double a=0,b=0,c=0,d=0,e=0,h=0,h1=0,h2=0,y=0,y1=0,y2=0;
        for (const auto& r:pts) if (r.keep) {
            double x=r.x, xx=x*x;
            a+=1; b+=x; c+=xx; d+=xx*x; e+=xx*xx;
            h+=r.h; h1+=x*r.h; h2+=xx*r.h;
            y+=r.y; y1+=x*r.y; y2+=xx*r.y;
        }
        if (a-inside<20) return missing;
        const double A=c*e-d*d, B=c*d-b*e, C=b*d-c*c;
        const double D=a*e-c*c, E=b*c-a*d, F=a*c-b*b, det=a*A+b*B+c*C;
        if (!(det>1.e-10*a*c*e)) return retry;
        double u=(A*h+B*h1+C*h2)/det, v=(B*h+D*h1+E*h2)/det, w=(C*h+E*h1+F*h2)/det;
        double den=0,num=0;
        for (const auto& r:pts) if (r.keep) {
            double hp=r.h-(u+r.x*(v+r.x*w));
            den+=hp*hp; num+=hp*r.y;
        }
        if (!(den>1.e-10)) return retry;
        double amp=num/den;
        y-=amp*h; y1-=amp*h1; y2-=amp*h2;
        u=(A*y+B*y1+C*y2)/det; v=(B*y+D*y1+E*y2)/det; w=(C*y+E*y1+F*y2)/det;
        tmp.clear();
        for (auto& r:pts) if (!r.h) {
            r.residual=r.y-(u+r.x*(v+r.x*w));
            if (r.keep) tmp.push_back(r.residual);
        }
        const double med=median(tmp);
        for (double& z:tmp) z=std::abs(z-med);
        double scatter=1.4826*median(tmp);
        if (!(scatter>1.e-14) || !std::isfinite(scatter)) return retry;
        bool changed=false;
        if (step<4) for (auto& r:pts) if (!r.h) {
            const double dist=std::abs(r.residual);
            if (std::abs(dist-5*scatter) < 1e-10*scatter) return retry;
            bool keep=dist<5*scatter;
            changed|=(keep!=r.keep);
            r.keep=keep;
        }
        if (!changed) return amp*std::sqrt(den)/scatter;
    }
    return retry;
}

extern "C" void local_snr(const double *t,const double *y,int n,
                          const double *centers,int m,double duration,
                          double cadence,double *out) {
    const double half=std::max(1.5,2.5*duration), h=duration/2;
    const double max_gap=std::max(.07,2.5*cadence);
    int l=0,r=0;
    vector<Point> pts;
    vector<double> tmp;
    for (int k=0;k<m;k++) {
        double center=centers[k];
        while (l<n && t[l]<center-half) ++l;
        while (r<n && t[r]<center+half) ++r;
        pts.clear();
        int left=0,right=0,inside=0,near=0;
        double prev=0,gap=0,tmin=retry,tmax=-retry;
        out[k]=missing;
        for (int j=l;j<r;j++) {
            if (!std::isfinite(y[j])) continue;
            tmin=std::min(tmin,t[j]); tmax=std::max(tmax,t[j]);
            const double dx=t[j]-center, u=dx/h;
            const double shape=std::abs(u)<1 ? .4+.6*std::sqrt(std::max(0.,1-u*u)) : 0.;
            pts.push_back({dx/half,y[j],shape,0.,true});
            inside+=shape>0;
            left+=t[j]<center-h; right+=t[j]>center+h;
            if (std::abs(dx)<h+.08) {
                if (near++) gap=std::max(gap,t[j]-prev);
                prev=t[j];
            }
        }
        if (pts.size()<25 || inside<4 || left<15 || right<15 ||
            inside<.7*duration/cadence || tmin>center-h-.6 || tmax<center+h+.6 ||
            near<3 || gap>max_gap) continue;
        out[k]=fit(pts,tmp,inside);
    }
}
