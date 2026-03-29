import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("build/energy.txt", skiprows=1)
time = data[:, 0]
energy = data[:, 1]

gamma_theo = -0.1533
energy_theo = energy[0] * np.exp(2 * gamma_theo * time)

plt.figure(figsize=(8, 5))
plt.semilogy(time, energy, label="Simulation (Splines Cubiques)", color='b', linewidth=2)
plt.semilogy(time, energy_theo, label=rf"Théorie ($\gamma = {gamma_theo}$)", color='r', linestyle='--', linewidth=2)
plt.title("Amortissement Landau : Simulation vs Théorie")
plt.xlabel("Temps (t)")
plt.ylabel(r"Énergie $\frac{1}{2} \int E^2 dx$")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
# plt.savefig("landau_damping_theory.png", dpi=300)

f_final = np.loadtxt("build/f_final.txt")

plt.figure(figsize=(8, 6))
im = plt.imshow(f_final, aspect='auto', origin='lower', cmap='inferno',
                extent=[0, 4*np.pi, -6.0, 6.0])
plt.title("Espace des phases f(x,v) à la fin de la simulation")
plt.xlabel("Position (x)")
plt.ylabel("Vitesse (v)")
plt.colorbar(im, label="Densité de probabilité f(x,v)")
plt.tight_layout()
# plt.savefig("phase_space.png", dpi=300)

plt.show()