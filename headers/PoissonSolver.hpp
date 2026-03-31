#pragma once
#include <fftw3.h>
#include <vector>
#include <cmath>

class PoissonSolver {
private:
    int nx_;
    double length_; // Longueur de la boîte
    
    // Pointeurs gérés par FFTW (mémoire alignée)
    double* rho_in_;
    fftw_complex* rho_k_;
    
    // Plans FFTW
    fftw_plan plan_forward_;
    fftw_plan plan_backward_;

public:
    PoissonSolver(int nx, double length) : nx_(nx), length_(length) {
        // Allocation de la mémoire avec FFTW pour l'alignement SIMD
        rho_in_ = fftw_alloc_real(nx_);
        rho_k_  = fftw_alloc_complex(nx_ / 2 + 1);

        // Création des plans (FFTW_MEASURE optimise le plan)
        plan_forward_  = fftw_plan_dft_r2c_1d(nx_, rho_in_, rho_k_, FFTW_MEASURE);
        plan_backward_ = fftw_plan_dft_c2r_1d(nx_, rho_k_, rho_in_, FFTW_MEASURE);
    }

    ~PoissonSolver() {
        // Nettoyage
        fftw_destroy_plan(plan_forward_);
        fftw_destroy_plan(plan_backward_);
        fftw_free(rho_in_);
        fftw_free(rho_k_);
    }

    // L'idée est de prendre la densité physique, et renvoyer le champ électrique physique
    void solve(const std::vector<double>& rho_phys, std::vector<double>& E_phys) {
        // Copie dans le buffer
        for (int ix = 0; ix < nx_; ++ix) {
            rho_in_[ix] = rho_phys[ix];
        }

        // Transformer vers l'espace de Fourier
        fftw_execute(plan_forward_);

        // Résoudre Poisson dans l'espace k : E(k) = rho(k) / (i * k)
        // Note: Le mode k_m est défini par m * (2 * pi / L)
        double dkx = 2.0 * M_PI / length_;
        
        // Mode m = 0 (Composante continue) : Le champ électrique moyen est nul
        rho_k_[0][0] = 0.0; 
        rho_k_[0][1] = 0.0;

        for (int m = 1; m < nx_ / 2 + 1; ++m) {
            double km = m * dkx;
            
            // rho_k est un nombre complexe. Division par (i * km)
            // (A + iB) / (i*k) = B/k - i(A/k)
            double real_part = rho_k_[m][0];
            double imag_part = rho_k_[m][1];
            
            rho_k_[m][0] =  imag_part / km;
            rho_k_[m][1] = -real_part / km;
        }

        // Transformée inverse pour revenir dans l'espace physique
        fftw_execute(plan_backward_);

        // Copie et normalisation (FFTW ne normalise pas la FFT inverse par défaut)
        double norm_factor = 1.0 / nx_;
        for (int ix = 0; ix < nx_; ++ix) {
            E_phys[ix] = rho_in_[ix] * norm_factor;
        }
    }
};