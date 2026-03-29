#pragma once

#include <vector>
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
    std::vector<double> data_;

public:
    
    PhaseSpace(int nx, int nv, double x_min, double x_max, double v_min, double v_max)
        : nx_(nx), nv_(nv), 
          x_min_(x_min), x_max_(x_max), 
          v_min_(v_min), v_max_(v_max) 
    {
        // Pré-calcul des pas
        
        dx_ = (x_max_ - x_min_) / nx_;

        // En espace (périodique), nx_ points = (x_max - x_min)/nx
        // En vitesse (non périodique), (v_max - v_min)/(nv - 1)
        dv_ = (v_max_ - v_min_) / (nv_ - 1); 

        // Allocation contiguë de toute la grille
        data_.resize(nx_ * nv_, 0.0);
    }

    // Accesseur inline pour lire/écrire comme sur un tableau 2D: f(ix, iv)
    inline double& operator()(int ix, int iv) {
        // Assertions à supprimer pour ne pas ralentir le code
        assert(ix >= 0 && ix < nx_);
        assert(iv >= 0 && iv < nv_);
        
        // Row-major
        return data_[iv * nx_ + ix];
    }

    // Accesseur const (pour la lecture seule)
    inline const double& operator()(int ix, int iv) const {
        assert(ix >= 0 && ix < nx_);
        assert(iv >= 0 && iv < nv_);
        return data_[iv * nx_ + ix];
    }

    // Getters utiles pour les boucles d'advection
    int nx() const { return nx_; }
    int nv() const { return nv_; }
    double dx() const { return dx_; }
    double dv() const { return dv_; }
    
    // Convertir les indices en coordonnées physiques
    inline double get_x(int ix) const { return x_min_ + ix * dx_; }
    inline double get_v(int iv) const { return v_min_ + iv * dv_; }
    
    // Pointeur brut vers les données (utile pour FFTW ou MPI)
    double* data() { return data_.data(); }
    const double* data() const { return data_.data(); }
};