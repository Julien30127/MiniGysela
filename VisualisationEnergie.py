import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import glob
import os

L = 4.0 * np.pi
vmax = 6.0

files = glob.glob("build/f_*.txt")

if not files:
    print("Erreur : Aucun fichier f_*.txt trouvé dans le dossier build/")
    exit()

files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
print(f"{len(files)} frames trouvées ! Préparation de la caméra...")

fig, ax = plt.subplots(figsize=(10, 6))

data0 = np.loadtxt(files[0])
im = ax.imshow(data0, extent=[0, L, -vmax, vmax], origin='lower', 
               aspect='auto', cmap='inferno')

ax.set_xlabel("Position x")
ax.set_ylabel("Vitesse v")
fig.colorbar(im, label="Densité f(x,v)")

def update(frame_idx):
    file = files[frame_idx]
    step = file.split('_')[1].split('.')[0]
    
    data = np.loadtxt(file)
    im.set_array(data)
    im.set_clim(vmin=data.min(), vmax=data.max()) 
    
    ax.set_title(f"Espace des phases - Étape {step}")
    return [im]

print("Génération de l'animation...")
ani = animation.FuncAnimation(fig, update, frames=len(files), interval=100, blit=True)

ani.save("landau_cinema.gif", writer='pillow', fps=15)