#pragma once
#include "PhaseSpace.hpp"
#include "ThomasSolver.hpp"


class Advection {
private:
    PhaseSpace f_tmp_;
    double L_;

    KOKKOS_INLINE_FUNCTION
    double pmod(double a, double b) const {
        // Kokkos préfère fmod() natif sans le std:: pour le GPU
        double r = fmod(a, b);
        return r < 0.0 ? r + b : r;
    }

    // Fonction d'évalutation de la spline
    // On utilise les valeurs f et les courbures M pour calculer x
    KOKKOS_INLINE_FUNCTION
    double eval_spline(double x_eval, double x_start, double dx, 
                       const double* f_line, 
                       const double* M_line, int n) const {
        
        // Dans quel intervalle on se trouve ?
        double idx_exact = (x_eval - x_start) / dx;
        int i = static_cast<int>(floor(idx_exact));
        
        // Sécurité pour les bords
        if (i < 0) i = 0;
        if (i >= n - 1) i = n - 2;

        // Formule standard d'une Spline Cubique Globale
        double A = (x_start + (i + 1) * dx - x_eval) / dx;
        double B = (x_eval - (x_start + i * dx)) / dx;

        return A * f_line[i] + B * f_line[i+1] + 
               ((A*A*A - A) * M_line[i] + (B*B*B - B) * M_line[i+1]) * (dx * dx) / 6.0;
    }

    // Calcul des courbures (système tridiagonal)
    KOKKOS_INLINE_FUNCTION
    void compute_M(int n, const double* f_line, double* M_line, double dx,
                   double* a, double* b, double* c, double* d, 
                   double* c_prime, double* d_prime) const {
        
        // Initialisation de la matrice tridiagonale (sans std::vector)
        for(int i = 0; i < n; ++i) {
            a[i] = 1.0; b[i] = 4.0; c[i] = 1.0; d[i] = 0.0;
        }

        // Remplissage du vecteur d
        for (int i = 1; i < n - 1; ++i) {
            d[i] = 6.0 / (dx * dx) * (f_line[i-1] - 2.0 * f_line[i] + f_line[i+1]);
        }

        // Conditions aux limites naturelles : courbure nulle aux bords
        b[0] = 1.0; c[0] = 0.0; d[0] = 0.0;
        a[n-1] = 0.0; b[n-1] = 1.0; d[n-1] = 0.0;

        // Appel du solveur
        ThomasSolver::solve(n, a, b, c, d, M_line, c_prime, d_prime);
    }

public:
    Advection(int nx, int nv, double x_min, double x_max, double v_min, double v_max)
        : f_tmp_(nx, nv, x_min, x_max, v_min, v_max), L_(x_max - x_min) {}

    // Advection x 
    void advect_x(PhaseSpace& f, double dt) {
        int nx = f.nx();
        int nv = f.nv();
        double dx = f.dx();
        double x_min = f.get_x(0);

        // On alloue une "View" 2D (Vitesses x Espace). Chaque thread prend la ligne correspondant à sa vitesse.
        Kokkos::View<double**> work_f("wf", nv, nx);
        Kokkos::View<double**> work_M("wM", nv, nx);
        Kokkos::View<double**> work_a("wa", nv, nx);
        Kokkos::View<double**> work_b("wb", nv, nx);
        Kokkos::View<double**> work_c("wc", nv, nx);
        Kokkos::View<double**> work_d("wd", nv, nx);
        Kokkos::View<double**> work_cp("wcp", nv, nx);
        Kokkos::View<double**> work_dp("wdp", nv, nx);

        // On parallélise les vitesses -> les lignes horizontales
        Kokkos::parallel_for("AdvectX", nv, KOKKOS_LAMBDA(const int iv) {
            double v = f.get_v(iv);
            
            // Extraction des pointeurs vers la mémoire dédiée à ce thread (ligne iv)
            double* f_line = &work_f(iv, 0);
            double* M_line = &work_M(iv, 0);
            double* a = &work_a(iv, 0);
            double* b = &work_b(iv, 0);
            double* c = &work_c(iv, 0);
            double* d = &work_d(iv, 0);
            double* c_prime = &work_cp(iv, 0);
            double* d_prime = &work_dp(iv, 0);
            
            // Extraction de la ligne
            for (int ix = 0; ix < nx; ++ix) f_line[ix] = f(ix, iv);

            // Calcul des courbures avec l'algorithme
            compute_M(nx, f_line, M_line, dx, a, b, c, d, c_prime, d_prime);

            // Backward tracking/évaluation
            for (int ix = 0; ix < nx; ++ix) {
                double x_i = f.get_x(ix);
                double x_orig = pmod(x_i - v * dt, L_);
                f_tmp_(ix, iv) = eval_spline(x_orig, x_min, dx, f_line, M_line, nx);
            }
        });

        // Copie des résultats
        Kokkos::parallel_for("CopyF_X", 
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0}, {nx,nv}), 
            KOKKOS_LAMBDA(const int ix, const int iv) {
                f(ix, iv) = f_tmp_(ix, iv);
        });
    }

    // Advection v 
    void advect_v(PhaseSpace& f, const std::vector<double>& E, double dt) {
        int nx = f.nx();
        int nv = f.nv();
        double dv = f.dv();
        double v_min = f.get_v(0);
        double v_max = f.get_v(nv - 1);

        // Le std::vector E doit être copié dans une Kokkos::View pour être lisible sur GPU
        Kokkos::View<double*> E_view("E_view", nx);
        for(int ix = 0; ix < nx; ++ix) E_view(ix) = E[ix];

        // Allocations des buffers (Espace x Vitesses cette fois)
        Kokkos::View<double**> work_f("wf", nx, nv);
        Kokkos::View<double**> work_M("wM", nx, nv);
        Kokkos::View<double**> work_a("wa", nx, nv);
        Kokkos::View<double**> work_b("wb", nx, nv);
        Kokkos::View<double**> work_c("wc", nx, nv);
        Kokkos::View<double**> work_d("wd", nx, nv);
        Kokkos::View<double**> work_cp("wcp", nx, nv);
        Kokkos::View<double**> work_dp("wdp", nx, nv);

        // On parallélise sur l'espace -> les colonnes verticales
        Kokkos::parallel_for("AdvectV", nx, KOKKOS_LAMBDA(const int ix) {
            
            // Pointeurs de travail pour ce thread (colonne ix)
            double* f_col = &work_f(ix, 0);
            double* M_col = &work_M(ix, 0);
            double* a = &work_a(ix, 0);
            double* b = &work_b(ix, 0);
            double* c = &work_c(ix, 0);
            double* d = &work_d(ix, 0);
            double* c_prime = &work_cp(ix, 0);
            double* d_prime = &work_dp(ix, 0);

            // Extraction de la colonne
            for (int iv = 0; iv < nv; ++iv) f_col[iv] = f(ix, iv);

            // Calcul des courbures
            compute_M(nv, f_col, M_col, dv, a, b, c, d, c_prime, d_prime);

            // Backward tracking/évaluation
            for (int iv = 0; iv < nv; ++iv) {
                double v_j = f.get_v(iv);
                double v_orig = v_j - E_view(ix) * dt;
                
                if (v_orig <= v_min || v_orig >= v_max) {
                    f_tmp_(ix, iv) = 0.0;
                } else {
                    f_tmp_(ix, iv) = eval_spline(v_orig, v_min, dv, f_col, M_col, nv);
                }
            }
        });

        // Copie des résultats
        Kokkos::parallel_for("CopyF_V", 
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0}, {nx,nv}), 
            KOKKOS_LAMBDA(const int ix, const int iv) {
                f(ix, iv) = f_tmp_(ix, iv);
        });
    }
};