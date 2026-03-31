#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <fstream>
#include <string>

#include "PhaseSpace.hpp"
#include "PoissonSolver.hpp"
#include "Advection.hpp"

// Fonction d'initialisation (Amortissement Landau)
void init_landau(PhaseSpace& f, double alpha, double k) {
    int nx = f.nx();
    int nv = f.nv();

    // On remplace les std::vector intermédiaires et #pragma omp 
    // par une seule méga-boucle 2D Kokkos.
    Kokkos::parallel_for("InitLandau", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, nv}), 
        KOKKOS_LAMBDA(const int ix, const int iv) 
    {
        double x = f.get_x(ix);
        double v = f.get_v(iv);

        double density_x = 1.0 + alpha * std::cos(k * x);
        const double inv_sqrt_2pi = 1.0 / std::sqrt(2.0 * M_PI);
        double maxwellian_v = inv_sqrt_2pi * std::exp(-0.5 * v * v);

        f(ix, iv) = density_x * maxwellian_v;
    });
}

// Calculer la densité de charge rho(x)
void compute_rho(const PhaseSpace& f, std::vector<double>& rho) {
    int nx = f.nx();
    int nv = f.nv();
    double dv = f.dv();
    
    // Astuce : on extrait le pointeur brut pour que le Lambda Kokkos 
    // puisse écrire dedans sans essayer de copier tout le std::vector
    double* rho_ptr = rho.data();

    // On parallélise la boucle sur x
    Kokkos::parallel_for("ComputeRho", nx, KOKKOS_LAMBDA(const int ix) {
        double integral = 0.0;
        // Intégrale numérique (méthode des rectangles)
        for (int iv = 0; iv < nv; ++iv) {
            integral += f(ix, iv) * dv;
        }
        // La charge totale = charge des électrons - fond d'ions (1.0)
        rho_ptr[ix] = integral - 1.0;
    });
}

// Calculer l'énergie électrostatique
double compute_electrostatic_energy(const std::vector<double>& E, double dx) {
    double energy = 0.0;
    for (double e : E) {
        energy += e * e * dx;
    }
    return 0.5 * energy; // Formule: 1/2 * integrale(E^2 dx)
}


int main(int argc, char* argv[]) {

Kokkos::initialize(argc, argv);
{

    // Paramètres physiques
    double k = 0.5;
    double L = 4.0 * M_PI; // Longueur de la boîte pour avoir 2 longueurs d'onde
    double alpha = 0.1;    // Amplitude de la perturbation (faible = régime linéaire)
    double vmax = 6.0;     // On coupe la Maxwellienne à 6 vitesses thermiques

    // Paramètres numériques
    int nx = 64;
    int nv = 128;

    // Fichier de sauvegarde
    std::ofstream outfile("energy.txt");
    outfile << "Time Energy\n";

    std::cout << "[1/5] Allocation de la grille 2D (" << nx << "x" << nv << ")" << std::endl;
    PhaseSpace f(nx, nv, 0.0, L, -vmax, vmax);

    std::cout << "[2/5] Chargement du plasma (Amortissement Landau)" << std::endl;
    init_landau(f, alpha, k);

    std::cout << "[3/5] Integration de f(x,v) pour obtenir la densite rho(x)" << std::endl;
    std::vector<double> rho(nx, 0.0);
    compute_rho(f, rho);

    std::cout << "[4/5] Resolution de l'equation de Poisson via FFTW" << std::endl;
    PoissonSolver poisson(nx, L);
    std::vector<double> E(nx, 0.0);
    poisson.solve(rho, E);

    std::cout << "Les 5 premieres valeurs du champ electrique initial E(x) :" << std::endl;
    for(int i = 0; i < 5; ++i) {
        std::cout << "x = " << f.get_x(i) << " \t| E = " << E[i] << std::endl;
    }

    std::cout << "[5/5] Demarrage de la boucle temporelle (Splitting de Strang)" << std::endl;
    
    double dt = 0.1;       
    int n_steps = 100;        

    Advection advect(nx, nv, 0.0, L, -vmax, vmax);

    // Timers
    double time_advect_x = 0.0, time_advect_v = 0.0, time_poisson = 0.0, time_io = 0.0;
    Kokkos::Timer global_timer;
    Kokkos::Timer local_timer;

    for (int step = 1; step <= n_steps; ++step) {
        
        // Demi-advection spatiale
        Kokkos::fence(); local_timer.reset();
        advect.advect_x(f, 0.5 * dt);
        Kokkos::fence(); time_advect_x += local_timer.seconds();

        // Calcul de E
        Kokkos::fence(); local_timer.reset();
        compute_rho(f, rho);
        poisson.solve(rho, E);
        Kokkos::fence(); time_poisson += local_timer.seconds();

        // Sauvegarde
        Kokkos::fence(); local_timer.reset();
        double energy = compute_electrostatic_energy(E, L / nx);
        outfile << step * dt << " " << energy << "\n";
        Kokkos::fence(); time_io += local_timer.seconds();

        // Advection complète en vitesse
        Kokkos::fence(); local_timer.reset();
        advect.advect_v(f, E, dt);
        Kokkos::fence(); time_advect_v += local_timer.seconds();

        // Seconde demi-advection spatiale
        Kokkos::fence(); local_timer.reset();
        advect.advect_x(f, 0.5 * dt);
        Kokkos::fence(); time_advect_x += local_timer.seconds();

        
        if (step % 5 == 0) {
            Kokkos::fence(); local_timer.reset();
            std::string filename = "f_" + std::to_string(step) + ".txt";
            std::ofstream out_f(filename);
            for (int iv = 0; iv < nv; ++iv) {
                for (int ix = 0; ix < nx; ++ix) {
                    out_f << f(ix, iv) << " ";
                }
                out_f << "\n";
            }
            Kokkos::fence(); time_io += local_timer.seconds();
        }
    }

    // Sauvegarde des performances dans un fichier
    double total_time = global_timer.seconds();
    std::ofstream perf_file("profiling.txt");
    perf_file << "Profiling KOKKOS\n";
    perf_file << "Temps total : " << total_time << " s\n";
    perf_file << "Advection X : " << time_advect_x << " s (" << (time_advect_x/total_time)*100 << "%)\n";
    perf_file << "Advection V : " << time_advect_v << " s (" << (time_advect_v/total_time)*100 << "%)\n";
    perf_file << "Poisson     : " << time_poisson << " s (" << (time_poisson/total_time)*100 << "%)\n";
    perf_file << "I/O (Disque): " << time_io << " s (" << (time_io/total_time)*100 << "%)\n";

}
Kokkos::finalize();

    return 0;
}