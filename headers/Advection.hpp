#pragma once
#include "PhaseSpace.hpp"
#include <vector>
#include <cmath>
#include <omp.h>

class Advection {
private:
    PhaseSpace f_tmp_;
    double L_;

    inline double pmod(double a, double b) {
        double r = std::fmod(a, b);
        return r < 0.0 ? r + b : r;
    }

    // Interpolation Cubique pour une atténuation plus réaliste
    inline double cubic_interp(double fm1, double f0, double f1, double f2, double x) {
        // x est la distance relative entre f0 et f1 (comprise entre 0 et 1)
        double c0 = f0;
        double c1 = 0.5 * (f1 - fm1);
        double c2 = fm1 - 2.5 * f0 + 2.0 * f1 - 0.5 * f2;
        double c3 = -0.5 * fm1 + 1.5 * f0 - 1.5 * f1 + 0.5 * f2;
        // Évaluation de Horner pour la performance (O(1) au lieu de faire des pow())
        return c0 + x * (c1 + x * (c2 + x * c3));
    }

public:
    Advection(int nx, int nv, double x_min, double x_max, double v_min, double v_max)
        : f_tmp_(nx, nv, x_min, x_max, v_min, v_max), L_(x_max - x_min) {}

    void advect_x(PhaseSpace& f, double dt) {
        int nx = f.nx();
        int nv = f.nv();
        double dx = f.dx();

        #pragma omp parallel for
        for (int iv = 0; iv < nv; ++iv) {
            double v = f.get_v(iv);
            for (int ix = 0; ix < nx; ++ix) {
                double x_i = f.get_x(ix);
                double x_orig = pmod(x_i - v * dt, L_);
                
                double idx_exact = x_orig / dx;
                int i0 = static_cast<int>(std::floor(idx_exact));
                double alpha = idx_exact - i0;

                // On récupère les 4 points avec la périodicité modulo (nx)
                // En C++, le vrai modulo positif s'écrit (i % n + n) % n
                int im1 = (i0 - 1 + nx) % nx;
                int i1  = (i0 + 1) % nx;
                int i2  = (i0 + 2) % nx;

                f_tmp_(ix, iv) = cubic_interp(f(im1, iv), f(i0, iv), f(i1, iv), f(i2, iv), alpha);
            }
        }

        #pragma omp parallel for
        for (int i = 0; i < nx * nv; ++i) f.data()[i] = f_tmp_.data()[i];
    }

    void advect_v(PhaseSpace& f, const std::vector<double>& E, double dt) {
        int nx = f.nx();
        int nv = f.nv();
        double dv = f.dv();
        double v_min = f.get_v(0);
        double v_max = f.get_v(nv - 1);

        #pragma omp parallel for
        for (int iv = 0; iv < nv; ++iv) {
            double v_j = f.get_v(iv);
            for (int ix = 0; ix < nx; ++ix) {
                double v_orig = v_j - E[ix] * dt;
                
                if (v_orig <= v_min || v_orig >= v_max) {
                    f_tmp_(ix, iv) = 0.0;
                } else {
                    double idv_exact = (v_orig - v_min) / dv;
                    int j0 = static_cast<int>(std::floor(idv_exact));
                    double alpha = idv_exact - j0;

                    // Frontières non-périodiques : on "clamp" les indices pour ne pas sortir du tableau
                    int jm1 = std::max(0, j0 - 1);
                    int j1  = std::min(nv - 1, j0 + 1);
                    int j2  = std::min(nv - 1, j0 + 2);

                    f_tmp_(ix, iv) = cubic_interp(f(ix, jm1), f(ix, j0), f(ix, j1), f(ix, j2), alpha);
                }
            }
        }

        #pragma omp parallel for
        for (int i = 0; i < nx * nv; ++i) f.data()[i] = f_tmp_.data()[i];
    }
};