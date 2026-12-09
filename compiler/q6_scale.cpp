#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Evaluate the exact SSE quadratic between successive changes in rounded
// magnitude. A finite binary16 optimum is adjacent to the bounded minimizer.
struct Change { double edge; double magnitude; int level; };
extern "C" void pdx_q6_rows(const float *weights,int rows,int8_t *codes,uint16_t *scales) {
    #pragma omp parallel num_threads(4)
    {
        std::vector<Change> changes;
        changes.reserve(32*128);
        #pragma omp for schedule(static)
        for (int r=0;r<rows;++r) {
            changes.clear();
            const float *w=weights+r*128;
            double a=0,b=0;
            for (int i=0;i<128;++i) {
                if (!w[i]) continue;
                const int limit=w[i]<0 ? 32 : 31;
                const double mag=std::abs(double(w[i]));
                a+=mag*limit; b+=limit*limit;
                for (int j=1;j<=limit;++j) changes.push_back({mag/(j-0.5),mag,j});
            }
            if (changes.empty()) {
                scales[r]=0;std::fill_n(codes+r*128,128,0);continue;
            }
            std::sort(changes.begin(),changes.end(),[](const Change &x,const Change &y){return x.edge<y.edge;});
            uint16_t selected=1;
            double low=0,best=std::numeric_limits<double>::infinity();
            auto choose=[&](double high) {
                const double bounded=std::clamp(std::clamp(a/std::max(b,1.0),low,high),0x1p-24,65504.0);
                const int mid=std::bit_cast<uint16_t>(static_cast<_Float16>(bounded));
                for (int h=std::max(1,mid-1);h<=std::min(0x7bff,mid+1);++h) {
                    double d=std::bit_cast<_Float16>(static_cast<uint16_t>(h));
                    if (d<low || d>high) continue;
                    double loss=d*(d*b-2*a);
                    if (loss<best) {best=loss; selected=static_cast<uint16_t>(h);}
                }
            };
            for (const auto &c:changes) {
                if (low<c.edge) choose(c.edge);
                a-=c.magnitude;b-=2*c.level-1;low=c.edge;
            }
            choose(std::numeric_limits<double>::infinity());
            scales[r]=selected;
            const double d=std::bit_cast<_Float16>(selected);
            for (int i=0;i<128;++i)
                codes[r*128+i]=static_cast<int8_t>(std::clamp(std::nearbyint(w[i]/d),-32.,31.));
        }
    }
}
