# MiniGysela : Solveur Vlasov-Poisson 1D1V

MiniGysela est un mini-code de simulation plasma (Vlasov-Poisson 1D en espace et 1D en vitesse) basé sur une méthode Semi-Lagrangienne. Il utilise des Splines Cubiques Globales (résolues via l'algorithme de Thomas) pour l'interpolation et est entièrement parallélisé pour le HPC grâce à la bibliothèque **Kokkos**.

## Fonctionnalités
* **Physique :** Amortissement Landau (linéaire et non-linéaire), splitting de Strang.
* **Mathématiques :** Solveur de Poisson via FFTW, advection par Splines Globales (Thomas solver in-place).
* **HPC :** Gestion mémoire et multi-threading (CPU/GPU) via `Kokkos::View` et `Kokkos::parallel_for`.
* **Analyse :** Scripts Python intégrés pour l'animation de l'espace des phases (GIF) et le profilage des performances.

---

## Dépendances

Pour compiler et exécuter ce projet, votre environnement doit disposer des outils suivants :

### Dépendances C++ / HPC
Le moyen le plus propre d'obtenir ces dépendances est d'utiliser le gestionnaire d'environnement **Spack** (`spack env create`, `spack add kokkos+openmp fftw`, `spack install`).

* **Compilateur C++** (supportant C++17 minimum, GCC ou Clang)
* **CMake** (>= 3.17)
* **Kokkos** (compilé avec le backend de votre choix, ex: OpenMP, CUDA, HIP)
* **FFTW3**
* **OpenMP**

### Dépendances Python pour l'analyse et la visualisation
* **Python 3**
* **NumPy**
* **Matplotlib**
* **Pillow** (pour l'export de l'animation en GIF)

*(Installation rapide : `pip install numpy matplotlib pillow`)*

---

## Utilisation

Le projet est fourni avec un script d'automatisation qui se charge de compiler le code C++ (via CMake) puis de lancer la simulation. L'exécution des scripts Python d'analyse temporelle et visuelle est laissée à la discrétion de l'utilisateur.

1. Accordez les droits d'exécution au script :
   ```bash
   chmod +x run.sh