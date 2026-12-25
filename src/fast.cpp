// Optional row-major MEGA sweep. Compile without fast-math.
// b is the output buffer, initially a copy of the previous probabilities.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using index_t = std::int64_t;

struct Product {
    double log_sum = 0;
    index_t zeros = 0;

    void change(double b, int sign) {
        if (b == 1.0) zeros += sign;
        else log_sum += sign * std::log1p(-b);
    }
    double value() const {
        return zeros ? 0.0 : std::exp(std::min(0.0, log_sum));
    }
};

static double log_mode(double b) {
    return std::log(std::max(b, 1.0-b));
}

extern "C" index_t mega_sweep(double *b, const double *s, index_t n) {
    std::vector<Product> columns(n);
    std::vector<double> modes(n, 0);
    for (index_t i=0; i<n; ++i) {
        for (index_t j=0; j<n; ++j) {
            if (i==j) continue;
            const double old = b[i*n+j];
            columns[j].change(old, 1);
            modes[j] += log_mode(old);
        }
    }
    for (index_t i=0; i<n; ++i) {
        Product row;
        for (index_t j=0; j<n; ++j) row.change(b[i*n+j], 1);
        for (index_t j=0; j<n; ++j) {
            const index_t id = i*n+j;
            const double old = b[id];
            row.change(old, -1);
            const double r = row.value();  // (42)
            double p, q;
            if (i==j) {
                const double c = columns[j].value(); // (45)
                p = r+(1-c)+s[id];                   // (48c)
                q = (1-r)+c;                         // (49c)
            } else {
                const double diag = b[j*n+j];
                const double m = std::exp(std::min(0.0, modes[j]-log_mode(old)));
                p = r+diag+s[id];                     // (50d)
                q = (1-r)+(1-diag)+diag*m;            // (51c)
            }
            if (p<0 || q<0 || p+q<=0) return id;
            b[id] = p/(p+q);                          // (52)
            row.change(b[id], 1);
            if (i!=j) {
                columns[j].change(old, -1);
                columns[j].change(b[id], 1);
                modes[j] += log_mode(b[id])-log_mode(old);
            }
        }
    }
    return -1;
}
