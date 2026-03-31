#pragma once
#include <Kokkos_Core.hpp>

#include <cassert>
#include <cmath>

class PhaseSpace {
private:
    // Nombre de points
    int nx_;
    int nv_;
    
    // Bornes spatiales
    double x_min_;    
    double x_max_;    

    // Bornes vitesse
    double v_min_;   
    double v_max_;   
    
    // Pas
    double dx_;      
    double dv_;      

    // Tableau 1D (meilleur pour le cache)
    // Remplacement du std::vector par une vue Kokkos 1D dynamique
    Kokkos::View<double*> data_;

public:
    
    PhaseSpace(int nx, int nv, double x_min, double x_max, double v_min, double v_max)
        : nx_(nx), nv_(nv), 
          x_min_(x_min), x_max_(x_max), 
          v_min_(v_min), v_max_(v_max),
          data_("PhaseSpaceData", nx * nv) // Allocation Kokkos (initialisée à 0.0 par défaut)
    {
        // Pré-calcul des pas
        
        dx_ = (x_max_ - x_min_) / nx_;

        // En espace (périodique), nx_ points = (x_max - x_min)/nx
        // En vitesse (non périodique), (v_max - v_min)/(nv - 1)
        dv_ = (v_max_ - v_min_) / (nv_ - 1); 

        // Allocation contiguë de toute la grille
        // (Géré directement dans la liste d'initialisation par data_("nom", taille))
    }

    // Accesseur inline pour lire/écrire comme sur un tableau 2D: f(ix, iv)
    KOKKOS_INLINE_FUNCTION double& operator()(int ix, int iv) const {
        // Assertions à supprimer à terme pour ne pas ralentir le code
        assert(ix >= 0 && ix < nx_);
        assert(iv >= 0 && iv < nv_);
        
        // Row-major
        return data_(iv * nx_ + ix);
    }

    // Getters utiles pour les boucles d'advection
    KOKKOS_INLINE_FUNCTION int nx() const { return nx_; }
    KOKKOS_INLINE_FUNCTION int nv() const { return nv_; }
    KOKKOS_INLINE_FUNCTION double dx() const { return dx_; }
    KOKKOS_INLINE_FUNCTION double dv() const { return dv_; }
    
    // Convertir les indices en coordonnées physiques
    KOKKOS_INLINE_FUNCTION double get_x(int ix) const { return x_min_ + ix * dx_; }
    KOKKOS_INLINE_FUNCTION double get_v(int iv) const { return v_min_ + iv * dv_; }
    
    // Pointeur brut vers les données (très utile pour FFTW ou MPI)
    double* data() const { return data_.data(); }
};