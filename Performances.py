import matplotlib.pyplot as plt
import re

categories = []
times = []
total_time = 0.0

with open("build/profiling.txt", "r") as f:
    for line in f:
        if "Temps total" in line:
            total_time = float(re.search(r"Temps total\s*:\s*([\d\.]+)", line).group(1))
        elif ":" in line and "PROFILING" not in line:
            match = re.search(r"(.+?)\s*:\s*([\d\.]+)\s*s", line)
            if match:
                categories.append(match.group(1).strip())
                times.append(float(match.group(2)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f"Performances Kokkos (Temps Total : {total_time:.3f} s)", fontsize=16, fontweight='bold')

bars = ax1.bar(categories, times, color=['#00c698', '#00a1ff', '#ff5252', '#ffb020'])
ax1.set_ylabel("Temps (secondes)", fontsize=12)
ax1.set_title("Temps d'exécution par composant", fontsize=14)
ax1.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + (max(times)*0.02), f"{yval:.3f} s", 
             ha='center', va='bottom', fontweight='bold')

ax2.pie(times, labels=categories, autopct='%1.1f%%', startangle=140, 
        colors=['#00c698', '#00a1ff', '#ff5252', '#ffb020'], 
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
ax2.set_title("Répartition du temps de calcul", fontsize=14)

plt.tight_layout()
plt.savefig("profiling_plot.png", dpi=300, bbox_inches='tight')
print("Dashboard généré : profiling_plot.png")