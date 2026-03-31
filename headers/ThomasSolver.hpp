#pragma once
#include <Kokkos_Core.hpp>

class ThomasSolver {
public:
    /* 
    Résoudre Ax = d pour une matrice tridiagonale.
    a : sous-diagonale
    b : diagonale principale
    c : sur-diagonale
    d : second membre
    x : vecteur solution
    */
    
    KOKKOS_INLINE_FUNCTION
    static void solve(int n,
                      const double* a, 
                      const double* b, 
                      const double* c, 
                      const double* d, 
                      double* x,
                      double* c_prime,
                      double* d_prime) 
    {
        if (n == 0) return;

        
        // Buffers déjà alloués via c_prime et d_prime

        // Forward Sweep
        c_prime[0] = c[0] / b[0];
        d_prime[0] = d[0] / b[0];

        for (int i = 1; i < n; ++i) {
            double m = 1.0 / (b[i] - a[i] * c_prime[i - 1]);
            c_prime[i] = c[i] * m;
            d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) * m;
        }

        // Backward Sweep (x a déjà la bonne taille via le pointeur)
        x[n - 1] = d_prime[n - 1];

        for (int i = n - 2; i >= 0; --i) {
            x[i] = d_prime[i] - c_prime[i] * x[i + 1];
        }
    }
};