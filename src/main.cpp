#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <fstream>

#include "PhaseSpace.hpp"
#include "PoissonSolver.hpp"
#include "Advection.hpp"

// Fonction d'initialisation (Amortissement Landau)
void init_landau(PhaseSpace& f, double alpha, double k) {
    int nx = f.nx();
    int nv = f.nv();

    std::vector<double> density_x(nx);
    for (int ix = 0; ix < nx; ++ix) {
        density_x[ix] = 1.0 + alpha * std::cos(k * f.get_x(ix));
    }

    std::vector<double> maxwellian_v(nv);
    const double inv_sqrt_2pi = 1.0 / std::sqrt(2.0 * M_PI);
    for (int iv = 0; iv < nv; ++iv) {
        double v = f.get_v(iv);
        maxwellian_v[iv] = inv_sqrt_2pi * std::exp(-0.5 * v * v);
    }

    #pragma omp parallel for
    for (int iv = 0; iv < nv; ++iv) {
        for (int ix = 0; ix < nx; ++ix) {
            f(ix, iv) = density_x[ix] * maxwellian_v[iv];
        }
    }
}

// Calculer la densité de charge rho(x)
void compute_rho(const PhaseSpace& f, std::vector<double>& rho) {
    int nx = f.nx();
    int nv = f.nv();
    double dv = f.dv();

    // On parallélise la boucle sur x
    #pragma omp parallel for
    for (int ix = 0; ix < nx; ++ix) {
        double integral = 0.0;
        // Intégrale numérique (méthode des rectangles)
        for (int iv = 0; iv < nv; ++iv) {
            integral += f(ix, iv) * dv;
        }
        // La charge totale = charge des électrons - fond d'ions (1.0)
        rho[ix] = integral - 1.0;
    }
}

// Calculer l'énergie électrostatique
double compute_electrostatic_energy(const std::vector<double>& E, double dx) {
    double energy = 0.0;
    for (double e : E) {
        energy += e * e * dx;
    }
    return 0.5 * energy; // Formule: 1/2 * integrale(E^2 dx)
}

int main() {
    // Paramètres physiques
    double k = 0.5;
    double L = 4.0 * M_PI; // Longueur de la boîte pour avoir 2 longueurs d'onde
    double alpha = 0.01;   // Amplitude de la perturbation (faible = régime linéaire)
    double vmax = 6.0;     // On coupe la Maxwellienne à 6 vitesses thermiques

    // Paramètres numériques
    int nx = 64;
    int nv = 128;

    // Fichier de sauvegarde
    std::ofstream outfile("energy.txt");
    outfile << "Time Energy\n";

    std::cout << "[1/5] Allocation de la grille 2D (" << nx << "x" << nv << ")..." << std::endl;
    PhaseSpace f(nx, nv, 0.0, L, -vmax, vmax);

    std::cout << "[2/5] Chargement du plasma (Amortissement Landau)..." << std::endl;
    init_landau(f, alpha, k);

    std::cout << "[3/5] Integration de f(x,v) pour obtenir la densite rho(x)..." << std::endl;
    std::vector<double> rho(nx, 0.0);
    compute_rho(f, rho);

    std::cout << "[4/5] Resolution de l'equation de Poisson via FFTW..." << std::endl;
    PoissonSolver poisson(nx, L);
    std::vector<double> E(nx, 0.0);
    poisson.solve(rho, E);

    std::cout << "Les 5 premieres valeurs du champ electrique initial E(x) :" << std::endl;
    for(int i = 0; i < 5; ++i) {
        std::cout << "x = " << f.get_x(i) << " \t| E = " << E[i] << std::endl;
    }

    std::cout << "[5/5] Demarrage de la boucle temporelle (Splitting de Strang)..." << std::endl;
    
    double dt = 0.1;       
    int n_steps = 100;        

    Advection advect(nx, nv, 0.0, L, -vmax, vmax);

    for (int step = 1; step <= n_steps; ++step) {
        
        // Demi-advection spatiale
        advect.advect_x(f, 0.5 * dt);

        // Calcul de E
        compute_rho(f, rho);
        poisson.solve(rho, E);

        // Sauvegarde
        double energy = compute_electrostatic_energy(E, L / nx);
        outfile << step * dt << " " << energy << "\n";

        // Advection complète en vitesse
        advect.advect_v(f, E, dt);

        // Demi-advection spatiale
        advect.advect_x(f, 0.5 * dt);

        // Vérification régulière que le code tourne
        if (step % 10 == 0) {
            std::cout << "Step " << step << "/" << n_steps 
                      << " | Temps = " << step * dt 
                      << " | E[0] = " << E[0] << std::endl;
        }
    }
    std::cout << "Export de la grille 2D finale..." << std::endl;
    std::ofstream out_f("f_final.txt");
    for (int iv = 0; iv < nv; ++iv) {
        for (int ix = 0; ix < nx; ++ix) {
            out_f << f(ix, iv) << " ";
        }
        out_f << "\n";
    }
    return 0;
}