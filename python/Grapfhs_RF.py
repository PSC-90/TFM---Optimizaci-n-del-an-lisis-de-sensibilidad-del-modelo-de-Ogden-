import os
import numpy as np
import pickle
import h5py
import matplotlib.pyplot as plt
from scipy.stats import norm, probplot

# ---------------------------------------------------------
# 0. Crear carpetas necesarias
# ---------------------------------------------------------
os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)

# ---------------------------------------------------------
# 1. Cargar datos desde HDF5
# ---------------------------------------------------------
with h5py.File('results/metrics.h5', 'r') as f:
    y_test = f['y_test'][:]
    y_pred = f['y_pred_test'][:]

# ---------------------------------------------------------
# 2. Gráfico: Predicción vs Actual
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_test, y_pred, alpha=0.6, s=50)
ax.plot([y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        'r--', lw=2)

ax.set_xlabel('Esfuerzo ANSYS (Actual)', fontsize=12)
ax.set_ylabel('Esfuerzo RF (Predicción)', fontsize=12)
ax.set_title('RF: Predicción vs Actual (GRANDES DEFORMACIONES λ=1.5-3.0)', fontsize=14)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/plot_prediction_vs_actual.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. Residuos (scatter)
# ---------------------------------------------------------
residuos = y_test - y_pred

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_pred, residuos, alpha=0.6, s=50)
ax.axhline(y=0, color='r', linestyle='--', lw=2)

ax.set_xlabel('Esfuerzo Predicho', fontsize=12)
ax.set_ylabel('Residuos', fontsize=12)
ax.set_title('RF: Análisis de Residuos (GRANDES DEFORMACIONES)', fontsize=14)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/plot_residuals.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 4 + 5. Residuos normalizados + Q–Q plot (combinados)
# ---------------------------------------------------------
z = (residuos - residuos.mean()) / residuos.std()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel 1: Histograma de residuos normalizados
ax = axes[0]
ax.hist(z, bins=40, density=True, alpha=0.6, color='gray', label='Residuos normalizados')

x_vals = np.linspace(z.min(), z.max(), 200)
ax.plot(x_vals, norm.pdf(x_vals, 0, 1), 'r--', lw=2, label='N(0,1) teórica')

ax.set_title("Histograma de Residuos Normalizados", fontsize=14)
ax.set_xlabel("z-score", fontsize=12)
ax.set_ylabel("Densidad", fontsize=12)
ax.grid(True, alpha=0.3)
ax.legend()

# Panel 2: Q–Q plot
ax = axes[1]
probplot(residuos, dist="norm", plot=ax)
ax.set_title("Q–Q Plot de Residuos", fontsize=14)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/plots/plot_residuals_normalized_and_qq.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Feature Importance (solo μ y α)
# ---------------------------------------------------------
with open('results/rf_final_model.pkl', 'rb') as f:
    rf = pickle.load(f)

importances = rf.feature_importances_[:2]  # μ y α
labels = ['μ', 'α']

idx = np.argsort(importances)
labels_sorted = np.array(labels)[idx]
importances_sorted = importances[idx]

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(labels_sorted, importances_sorted,
        color=['#1f77b4', '#ff7f0e'])

ax.set_xlabel('Importancia', fontsize=12)
ax.set_title('RF: Feature Importance', fontsize=14)

for i, v in enumerate(importances_sorted):
    ax.text(v, i, f' {v:.3f}', va='center')

plt.tight_layout()
plt.savefig('results/plots/plot_feature_importance_mu_alpha.png', dpi=150)
plt.close()

print("✔ Todos los gráficos generados en results/plots/")
