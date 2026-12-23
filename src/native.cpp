// C++ kernels of gsf (module gsf._native); optional, see gsf/native.py.
//
// BandGrid does, for one rest-frame wavelength grid and one set of filters, what these do in Python:
//   transmission(z) : inoue_igm.inoue_igm_abs (Inoue et al. 2014), on the grid;
//   bands(fnu, z)   : _ModelProjection._band_fluxes.
// The Python versions are the reference; gsf/tests/test_native.py compares the two.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Vec = std::vector<double>;

namespace {

Vec to_vec(const Array &a) { return Vec(a.data(), a.data() + a.size()); }

constexpr double LAM_L = 911.8;                  // Lyman limit
constexpr double Z1_LAF = 1.2, Z2_LAF = 4.7, Z1_DLA = 2.0;
constexpr double LAM_CUT = 700.;                 // no flux below this rest-frame wavelength

class BandGrid {
public:
    // lam: rest-frame wavelengths, strictly increasing. flam, fw: concatenated wavelengths (increasing in each
    // filter) and weights of the filter grids; npts: number of points of each filter.
    BandGrid(const Array &lam, const Array &flam, const Array &fw, const std::vector<long> &npts)
        : lam_(to_vec(lam)), flam_(to_vec(flam)), nfilt_(npts.size()) {
        const Vec w = to_vec(fw);
        if (lam_.size() < 2) throw std::invalid_argument("lam needs two or more points");
        for (size_t i = 1; i < lam_.size(); i++)
            if (!(lam_[i] > lam_[i - 1])) throw std::invalid_argument("lam must increase strictly");
        start_.assign(1, 0);
        for (long n : npts) {
            if (n < 0) throw std::invalid_argument("negative number of points");
            start_.push_back(start_.back() + n);
        }
        if ((size_t)start_.back() != flam_.size() || w.size() != flam_.size())
            throw std::invalid_argument("flam, fw and npts do not match");
        // Running sums, per filter, of w and of w * (flam - first flam). The sums over the points inside one
        // pixel of the spectrum are differences of these, so the cost does not depend on the number of points.
        sum_.assign(flam_.size() + nfilt_, Sums{0., 0.});
        even_.assign(nfilt_, 0);
        for (size_t f = 0; f < nfilt_; f++) {
            double a = 0., b = 0.;
            for (long q = start_[f]; q < start_[f + 1]; q++) {
                if (q > start_[f] && !(flam_[q] >= flam_[q - 1]))
                    throw std::invalid_argument("flam must increase in each filter");
                a += w[q];
                b += w[q] * (flam_[q] - flam_[start_[f]]);
                sum_[q + f + 1] = Sums{a, b};
            }
            // Evenly spaced points (always the case for `filter_grid`)?
            const long n = start_[f + 1] - start_[f];
            if (n < 2) continue;
            const double x0 = flam_[start_[f]], step = (flam_[start_[f + 1] - 1] - x0) / (n - 1);
            bool even = step > 0.;
            for (long q = 0; q < n && even; q++) even = std::abs(flam_[start_[f] + q] - x0 - q * step) < 1e-6 * step;
            even_[f] = even;
        }
        inv_dlam_.resize(lam_.size() - 1);
        for (size_t i = 0; i + 1 < lam_.size(); i++) inv_dlam_[i] = 1. / (lam_[i + 1] - lam_[i]);
        first_.assign(nfilt_, 0);
        offset_.assign(nfilt_ + 1, 0);
    }

    // Coefficients of inoue_igm: wavelengths of the lines, LAF (3) and DLA (2) coefficients.
    void set_inoue(const Array &line, const Array &laf1, const Array &laf2, const Array &laf3, const Array &dla1,
                   const Array &dla2, double lam_max, double scale_tau) {
        line_ = to_vec(line);
        coef_[0] = to_vec(laf1); coef_[1] = to_vec(laf2); coef_[2] = to_vec(laf3);
        coef_[3] = to_vec(dla1); coef_[4] = to_vec(dla2);
        for (const Vec &c : coef_)
            if (c.size() != line_.size()) throw std::invalid_argument("IGM coefficients do not match");
        scale_tau_ = scale_tau;
        i0_ = std::lower_bound(lam_.begin(), lam_.end(), LAM_CUT) - lam_.begin();
        i1_ = std::max<size_t>(i0_, std::lower_bound(lam_.begin(), lam_.end(), lam_max) - lam_.begin());
        // Powers of the rest-frame wavelength; those of the observed one are these times powers of (1+z).
        const double ex[NPOW] = {1.2, 2.1, 3.7, 5.5, -0.3, 2., 3.};
        for (int k = 0; k < NPOW; k++) {
            pow_[k].resize(i1_ - i0_);
            norm_[k] = std::pow(LAM_L, ex[k]);
            for (size_t i = i0_; i < i1_; i++) pow_[k][i - i0_] = std::pow(lam_[i] / LAM_L, ex[k]);
        }
    }

    Array transmission(double z) const {
        if (line_.empty()) throw std::runtime_error("set_inoue was not called");
        const size_t n = lam_.size(), nb = i1_ - i0_;
        Array out(n);
        double *t = out.mutable_data();
        std::fill(t, t + i0_, 0.);
        std::fill(t + i1_, t + n, 1.);
        if (nb == 0) return out;

        const double zp = 1. + z;
        Vec lo(nb);
        for (size_t i = 0; i < nb; i++) lo[i] = lam_[i0_ + i] * zp;
        auto below = [&](double x) { return (size_t)(std::lower_bound(lo.begin(), lo.end(), x) - lo.begin()); };

        // Lyman series: each line adds its coefficient over a range of pixels; mark the ends of the ranges and
        // accumulate along the grid.
        Vec acc[5];
        for (Vec &a : acc) a.assign(nb + 1, 0.);
        auto add = [&](int k, size_t a, size_t b, double c) { if (b > a) { acc[k][a] += c; acc[k][b] -= c; } };
        for (size_t l = 0; l < line_.size(); l++) {
            const size_t e = below(line_[l] * zp);
            const size_t e1 = std::min(e, below(line_[l] * (1. + Z1_LAF)));
            const size_t e2 = std::max(e1, std::min(e, below(line_[l] * (1. + Z2_LAF))));
            const size_t ed = std::min(e, below(line_[l] * (1. + Z1_DLA)));
            add(0, 0, e1, coef_[0][l]); add(1, e1, e2, coef_[1][l]); add(2, e2, e, coef_[2][l]);
            add(3, 0, ed, coef_[3][l]); add(4, ed, e, coef_[4][l]);
        }

        const double q12 = std::pow(zp, 1.2), q21 = std::pow(zp, 2.1), q37 = std::pow(zp, 3.7), q55 = std::pow(zp, 5.5),
                     qm = std::pow(zp, -0.3), q2 = zp * zp, q3 = q2 * zp;
        // Factors of the Lyman-continuum terms that depend on the source redshift only.
        const double zm09 = std::pow(zp, -0.9), z16 = std::pow(zp, 1.6), z34 = std::pow(zp, 3.4),
                     z23 = std::pow(zp, 2.3), z33 = std::pow(zp, 3.3);
        double run[5] = {0., 0., 0., 0., 0.};
        for (size_t i = 0; i < nb; i++) {
            for (int k = 0; k < 5; k++) run[k] += acc[k][i];
            // Observed wavelength over the Lyman limit, to the powers needed.
            const double x12 = pow_[0][i] * q12, x21 = pow_[1][i] * q21, x37 = pow_[2][i] * q37,
                         x55 = pow_[3][i] * q55, xm = pow_[4][i] * qm, x2 = pow_[5][i] * q2, x3 = pow_[6][i] * q3;
            double tau = run[0] * x12 * norm_[0] + run[1] * x37 * norm_[2] + run[2] * x55 * norm_[3]
                       + run[3] * x2 * norm_[5] + run[4] * x3 * norm_[6];
            if (lo[i] < LAM_L * zp) { // Lyman continuum; as in inoue_igm._tau_lc_below_ll
                const double w = lo[i];
                if (z < Z1_LAF) tau += 0.3248 * (x12 - zm09 * x21);
                else if (z < Z2_LAF) {
                    if (w >= LAM_L * (1. + Z1_LAF)) tau += 2.545e-2 * (z16 * x21 - x37);
                    else tau += 2.545e-2 * z16 * x21 + 0.3248 * x12 - 0.2496 * x21;
                } else {
                    if (w > LAM_L * (1. + Z2_LAF)) tau += 5.221e-4 * (z34 * x21 - x55);
                    else if (w >= LAM_L * (1. + Z1_LAF) && w < LAM_L * (1. + Z2_LAF))
                        tau += 5.221e-4 * z34 * x21 + 0.2182 * x21 - 2.545e-2 * x37;
                    else if (w < LAM_L * (1. + Z1_LAF))
                        tau += 5.221e-4 * z34 * x21 + 0.3248 * x12 - 3.140e-2 * x21;
                }
                if (z < Z1_DLA) tau += 0.2113 * q2 - 0.07661 * z23 * xm - 0.1347 * x2;
                else if (w >= LAM_L * (1. + Z1_DLA)) tau += 0.04696 * q3 - 0.01779 * z33 * xm - 0.02916 * x3;
                else tau += 0.6340 + 0.04696 * q3 - 0.01779 * z33 * xm - 0.1347 * x2 - 0.2905 * xm;
            }
            const double e = std::exp(-scale_tau_ * tau);
            t[i0_ + i] = e != e ? 0. : std::min(e, 1.);
        }
        return out;
    }

    // Flux of `fnu` (on the grid) in each filter, for a source at redshift z.
    Array bands(const Array &fnu, double z) {
        if ((size_t)fnu.size() != lam_.size()) throw std::invalid_argument("fnu does not match the grid");
        if (!(z == z_)) set_redshift(z);
        Array out(nfilt_);
        double *o = out.mutable_data();
        const double *y = fnu.data();
        for (size_t f = 0; f < nfilt_; f++) {
            const double *w = weight_.data() + offset_[f], *v = y + first_[f];
            const size_t n = offset_[f + 1] - offset_[f];
            double s[4] = {0., 0., 0., 0.}; // four sums, so that the compiler can vectorise
            size_t i = 0;
            for (; i + 4 <= n; i += 4)
                for (int k = 0; k < 4; k++) s[k] += w[i + k] * v[i + k];
            for (; i < n; i++) s[0] += w[i] * v[i];
            o[f] = (s[0] + s[1]) + (s[2] + s[3]);
        }
        return out;
    }

private:
    static constexpr int NPOW = 7;

    // Weight of each spectral pixel in each filter: linear interpolation of the spectrum at the points of the
    // filter grid, which are at flam/(1+z), normalised by the weight of the points that the spectrum covers.
    void set_redshift(double z) {
        z_ = std::numeric_limits<double>::quiet_NaN();
        const double zp = 1. + z;
        if (!(zp > 0.) || !std::isfinite(zp)) throw std::invalid_argument("bad redshift");
        const size_t n = lam_.size();
        weight_.clear();
        for (size_t f = 0; f < nfilt_; f++) {
            offset_[f] = weight_.size();
            first_[f] = 0;
            const double *a = flam_.data() + start_[f], *b = flam_.data() + start_[f + 1];
            const Sums *sum = sum_.data() + start_[f] + f;
            // Points covered by the spectrum (compared in the rest frame, as in Python).
            const double *qa = std::partition_point(a, b, [&](double x) { return x / zp < lam_.front(); });
            const double *qb = std::partition_point(qa, b, [&](double x) { return x / zp <= lam_.back(); });
            const double den = sum[qb - a].w - sum[qa - a].w;
            if (qb - qa < 2 || !(den > 0.)) continue;

            size_t j = std::upper_bound(lam_.begin(), lam_.end(), *qa / zp) - lam_.begin();
            j = std::min(j > 0 ? j - 1 : 0, n - 2);
            first_[f] = j;
            const size_t jend = std::min<size_t>(
                std::upper_bound(lam_.begin(), lam_.end(), *(qb - 1) / zp) - lam_.begin(), n - 1); // past the last pixel
            const size_t base = weight_.size();
            weight_.resize(base + jend - j + 1);
            double *w = weight_.data() + base;
            const double x0 = *a, rate = (double)(b - a - 1) / (*(b - 1) - x0), norm = 1. / den, iz = 1. / zp;
            const long iqb = qb - a;
            long iq = qa - a;
            double left = 0.; // from the previous pixel
            for (; j < jend; j++) {
                // End of the points in the pixel [lam_j, lam_j+1). For evenly spaced points it is computed; rounding can
                // put a point that lies on the edge in the other pixel, where the interpolation gives the same value.
                long ie = iqb;
                if (j + 1 < jend) {
                    const double edge = lam_[j + 1] * zp;
                    if (even_[f]) {
                        const double g = (edge - x0) * rate;
                        ie = (long)g;
                        ie += (double)ie < g;
                        ie = std::min(std::max(ie, iq), iqb);
                    } else ie = std::partition_point(a + iq, qb, [&](double x) { return x < edge; }) - a;
                }
                const double w0 = sum[ie].w - sum[iq].w, w1 = sum[ie].wx - sum[iq].wx;
                // Sum of w * t, with t = (flam/(1+z) - lam_j) / (lam_j+1 - lam_j).
                const double r = (w1 + w0 * (x0 - lam_[j] * zp)) * inv_dlam_[j] * iz;
                *w++ = (left + w0 - r) * norm;
                left = r;
                iq = ie;
            }
            *w = left * norm;
        }
        offset_[nfilt_] = weight_.size();
        z_ = z;
    }

    struct Sums { double w, wx; };
    Vec lam_, flam_, inv_dlam_;
    std::vector<Sums> sum_;
    std::vector<char> even_;
    size_t nfilt_;
    std::vector<long> start_;
    Vec line_, coef_[5], pow_[NPOW];
    double norm_[NPOW] = {0.}, scale_tau_ = 1.;
    size_t i0_ = 0, i1_ = 0;
    // Weights at the last redshift.
    double z_ = std::numeric_limits<double>::quiet_NaN();
    Vec weight_;
    std::vector<size_t> first_, offset_;
};

} // namespace

PYBIND11_MODULE(_native, m) {
    m.doc() = "C++ kernels of gsf; see gsf/native.py";
    py::class_<BandGrid>(m, "BandGrid", py::module_local())
        .def(py::init<const Array &, const Array &, const Array &, const std::vector<long> &>())
        .def("set_inoue", &BandGrid::set_inoue)
        .def("transmission", &BandGrid::transmission)
        .def("bands", &BandGrid::bands);
}
