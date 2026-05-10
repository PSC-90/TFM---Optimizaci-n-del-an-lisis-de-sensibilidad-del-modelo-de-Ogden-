import numpy as np
import pandas as pd

# ============================================
# Configuración
# ============================================
N = 250

# Rangos
alpha_min, alpha_max = 1.0, 2.0
mu_min, mu_max = 0.3, 2.0
lam_min, lam_max = 0.005, 0.020

# Semilla opcional para reproducibilidad
np.random.seed(42)

# ============================================
# Generación semi-aleatoria uniforme
# ============================================
alpha = np.random.uniform(alpha_min, alpha_max, N)
mu = np.random.uniform(mu_min, mu_max, N)
lam = np.random.uniform(lam_min, lam_max, N)

# ============================================
# Construcción del DataFrame
# ============================================
df = pd.DataFrame({
    "id": np.arange(1, N+1),
    "alpha": np.round(alpha, 6),
    "mu": np.round(mu, 6),
    "lambda": np.round(lam, 6)
})

# ============================================
# Guardar Excel
# ============================================
output_file = "puntos_ogden.xlsx"
df.to_excel(output_file, index=False)

print(f"Excel generado correctamente: {output_file}")
print(df.head())
