import numpy as np
import pickle
import h5py
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from datetime import datetime

# ============================
# 1. Cargar datos desde HDF5
# ============================
with h5py.File('train_test_split.h5', 'r') as f:
    X_train = f['X_train'][:]
    X_test = f['X_test'][:]
    y_train = f['y_train'][:]
    y_test = f['y_test'][:]

print("  Datos cargados")
print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

# ============================
# 2. RANDOMIZER (mezclar datos)
# ============================
rng = np.random.default_rng(seed=42)
indices = rng.permutation(len(X_train))

X_train = X_train[indices]
y_train = y_train[indices]

print("  Datos mezclados aleatoriamente (randomizer aplicado)")

# ============================
# 3. K-FOLD CROSS VALIDATION
# ============================
k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)

rf_cv = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

cv_scores = cross_val_score(rf_cv, X_train, y_train, cv=kf, scoring='r2')

print(f"  K-Fold ({k} folds) completado")
print(f"  R² por fold: {cv_scores}")
print(f"  R² promedio: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ============================
# 4. Entrenar modelo final
# ============================
rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# ============================
# 5. Métricas finales
# ============================
y_pred_test = rf.predict(X_test)

r2 = r2_score(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae = mean_absolute_error(y_test, y_pred_test)

print("  RF entrenado (modelo final)")
print(f"  R² test: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")

# ============================
# 6. Guardar modelo y métricas
# ============================
os.makedirs("results", exist_ok=True)

with open('results/rf_final_model.pkl', 'wb') as f:
    pickle.dump(rf, f)

with h5py.File('results/metrics.h5', 'w') as f:
    f.create_dataset('y_test', data=y_test, compression='gzip')
    f.create_dataset('y_pred_test', data=y_pred_test, compression='gzip')

    f.attrs['r2_test'] = r2
    f.attrs['rmse'] = rmse
    f.attrs['mae'] = mae
    f.attrs['kfold_mean_r2'] = cv_scores.mean()
    f.attrs['kfold_std_r2'] = cv_scores.std()
    f.attrs['n_test'] = len(y_test)
    f.attrs['date_trained'] = datetime.now().isoformat()

print("  Modelo guardado en results/rf_final_model.pkl")
print("  Métricas guardadas en results/metrics.h5")


