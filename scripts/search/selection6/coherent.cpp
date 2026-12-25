// Grid on measured TESS times and a common-rotation experiment.
// No interpolation across holes. Build with -O3 -std=c++17 -fPIC -shared.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

static constexpr double missing=std::numeric_limits<double>::quiet_NaN();

// Return dot(y, projected pulse)/norm(projected pulse) and the norm.
// Project out an independent quadratic with each mask and timestamp.
extern "C" void light_grid(const double *t,const double *y,int n,double cadence,
                           double width,double half,double step,int m,double *out) {
    int left=0,right=0;
    const double h=.5*width;
    for (int j=0;j<m;j++) {
        out[2*j]=missing;
        out[2*j+1]=0.;
        const double center=t[0]+j*step;
        if (center-.8*half<t[0] || center+.8*half>t[n-1]) continue;
        while (left<n && t[left]<center-half) left++;
        while (right<n && t[right]<=center+half) right++;
        int nl=0,nr=0,nc=0;
        double a=0,b=0,c=0,d=0,e=0,f0=0,f1=0,f2=0,h0=0,h1=0,h2=0,hf=0,hh=0;
        for (int i=left;i<right;i++) {
            const double dx=t[i]-center,x=dx/half,xx=x*x;
            if (dx < -h) nl++;
            else if (dx > h) nr++;
            else nc++;
            a+=1; b+=x; c+=xx; d+=x*xx; e+=xx*xx;
            f0+=y[i]; f1+=y[i]*x; f2+=y[i]*xx;
            if (std::abs(dx)>=h+.5*cadence) continue;
            double v=0.;
            for (int k=-2;k<=2;k++) {
                const double u=(dx+.2*k*cadence)/h;
                if (std::abs(u)<1.) v+=.2*(.4+.6*std::sqrt(1.-u*u));
            }
            h0+=v; h1+=v*x; h2+=v*xx; hh+=v*v; hf+=v*y[i];
        }
        const double flank_min=std::max(6.,.55*(half-h)/cadence);
        if (nc<std::max(3.,.7*width/cadence) || nl<flank_min || nr<flank_min) continue;
        const double A=c*e-d*d,B=c*d-b*e,C=b*d-c*c;
        const double D=a*e-c*c,E=b*c-a*d,F=a*c-b*b,det=a*A+b*B+c*C;
        if (!(det>1.e-9*a*c*e)) continue;
        const double q0=(A*h0+B*h1+C*h2)/det,q1=(B*h0+D*h1+E*h2)/det,q2=(C*h0+E*h1+F*h2)/det;
        const double norm=hh-h0*q0-h1*q1-h2*q2;
        if (!(norm>1.e-6)) continue;
        out[2*j+1]=std::sqrt(norm);
        out[2*j]=(hf-f0*q0-f1*q1-f2*q2)/out[2*j+1];
    }
}

// Each grid header is (start,step,length,offset,sector). Each item is
// (calibrated local score, inverse height error in ppm^-1).
struct Visit { double z,weight,center; int sector,cycle; };
static void visits(const double *headers,const double *grid,int nsec,int nw,
                   int iw,double p,double t0,std::vector<Visit>& out) {
    out.clear();
    for (int j=0;j<nsec;j++) {
        const double *h=headers+5*(j*nw+iw);
        const int size=int(h[2]);
        if (size<=0) continue;
        int k=int(std::ceil((h[0]-t0)/p));
        for (;;k++) {
            const double tc=t0+p*k;
            const int col=int(std::floor(.5+(tc-h[0])/h[1]));
            if (col>=size) break;
            if (col<0) continue;
            const double *v=grid+2*(size_t(h[3])+col);
            if (!(v[1]>0.)) continue;
            // Adjacent TESS sectors can include the same orbit number.
            Visit u{v[0],v[1],tc,int(h[4]),k};
            if (!out.empty() && out.back().cycle==k) {
                if (out.back().weight<v[1]) out.back()=u;
            } else out.push_back(u);
        }
    }
}

static constexpr double factors[3]={.5,1.,1.5};
struct Score {
    double sum=0.,top=0.;
    int support=0;
    void add(double z,double m) {
        const double e=z-m;
        const double d=2.5*std::log((4.+z*z)/(4.+e*e));
        sum+=d;
        top=std::max(top,d);
        support+=(d>0.);
    }
};

// One score for brightenings and one for dips. Draw rows carry
// period, epoch, grid index and expected height (positive, ppm).
// Each result carries logsumexp, largest term, draw, multiplier,
// complete log contrast, cycle count and trials with >=3 usable visits.
extern "C" void phase_scores(const double *headers,const double *grid,int nsec,int nw,
                             const double *draws,int nd,int total,const double *shifts,
                             int nr,double *out) {
    std::vector<Visit> data;
    for (int j=0;j<nr;j++) {
        double *r=out+14*j;
        std::fill(r,r+14,0.);
        r[2]=r[9]=-1.;
        for (int i=0;i<nd;i++) {
            const double *d=draws+4*i;
            visits(headers,grid,nsec,nw,int(d[2]),d[0],d[1]+shifts[j]*d[0],data);
            if (data.size()<3) continue;
            r[6]+=1.;
            r[13]+=1.;
            int np=0,nm=0;
            for (const auto& v:data) { np+=v.z>0.; nm+=v.z<0.; }
            for (int sign=0;sign<2;sign++) {
                if ((sign?nm:np)<.6*data.size()) continue;
                double *a=r+7*sign;
                for (const double k:factors) {
                    Score l;
                    for (const auto& v:data) l.add(sign?-v.z:v.z,d[3]*k*v.weight);
                    const double q=l.sum-l.top;
                    if (!(q>0.) || l.support<2) continue;
                    // sum(exp(q)-1), scaled by its largest log term
                    if (q>a[1]) {
                        a[0]*=std::exp(a[1]-q);
                        a[1]=q; a[2]=i; a[3]=k; a[4]=l.sum; a[5]=data.size();
                    }
                    a[0]+=std::exp(q-a[1])*(-std::expm1(-q));
                }
            }
        }
        for (int offset:{0,7}) {
            double *a=r+offset;
            a[0]=a[1]+std::log(std::exp(-a[1])+a[0]/(3.*total));
        }
    }
}
