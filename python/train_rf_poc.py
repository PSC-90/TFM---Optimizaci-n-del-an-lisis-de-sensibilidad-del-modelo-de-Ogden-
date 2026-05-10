import numpy as np
import h5py
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from datetime import datetime

import os
os.makedirs("results", exist_ok=True)
# Cargar de HDF5
print("Cargando datos de HDF5...")
data, meta = load_from_hdf5('data/synthetic_300.h5')
X = np.column_stack([data['mu'], data['alpha'], data['lambda_uniaxial']])
y = data['sigma_uniaxial']

print(f"  Datos cargados de HDF5")
print(f"  σ range: [{y.min():.2f}, {y.max():.2f}] (NO LINEALIDAD pronunciada)")

# Split y entrenar
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Métricas
y_pred = rf.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"  PoC RF (GRANDES DEFORMACIONES)")
print(f"  R²: {r2:.3f}")
print(f"  Feature Importance: μ={rf.feature_importances_[0]:.3f}, α={rf.feature_importances_[1]:.3f}")

# Guardar en HDF5
save_to_hdf5('results/poc_results.h5',
             {'feature_importance': rf.feature_importances_, 'y_pred': y_pred, 'y_test': y_test},
             {'r2': r2, 'rmse': rmse, 'date': datetime.now().isoformat(),
              'status': 'VIABLE' if r2 > 0.85 else 'REVISAR'})

if r2 > 0.85:
    print(f" RF VIABLE - CONTINÚA A ANSYS")
else:
    print(f" RF DÉBIL - REVISAR")
