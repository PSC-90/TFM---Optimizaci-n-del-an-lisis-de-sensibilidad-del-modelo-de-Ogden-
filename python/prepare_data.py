import numpy as np
import pandas as pd
import h5py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from datetime import datetime
from google.colab import files
import io
import unicodedata

# ============================================================
# 1. Normalizar nombres de columnas
# ============================================================
def normalizar_columna(col):
    col = col.strip().lower()
    col = ''.join(
        c for c in unicodedata.normalize('NFD', col)
        if unicodedata.category(c) != 'Mn'
    )
    col = col.replace('%', 'pct')
    col = col.replace('(', '').replace(')', '')
    col = col.replace(' ', '_')
    return col

# ============================================================
# 2. Subir archivo desde PC
# ============================================================
uploaded = files.upload()
filename = list(uploaded.keys())[0]

print("Archivo cargado:", filename)

# ============================================================
# 3. Detectar si es CSV o Excel
# ============================================================
if filename.lower().endswith(".csv"):
    df = pd.read_csv(
        io.BytesIO(uploaded[filename]),
        sep=",",
        decimal=",",
        engine="python"
    )
elif filename.lower().endswith((".xlsx", ".xls")):
    df = pd.read_excel(io.BytesIO(uploaded[filename]))
else:
    raise ValueError("Formato no soportado. Sube un CSV o un Excel.")

print("\nColumnas originales:", df.columns.tolist())

# Normalizar nombres
df.columns = [normalizar_columna(c) for c in df.columns]

print("Columnas normalizadas:", df.columns.tolist())
print("Muestras:", len(df))

# ============================================================
# 4. Verificar columnas necesarias
# ============================================================
columnas_necesarias = ["mu", "alpha", "deformacion_pct", "sigma_resultado"]

for col in columnas_necesarias:
    if col not in df.columns:
        raise KeyError(f"ERROR: No se encontró la columna '{col}' en el archivo.")

# ============================================================
# 5. Extraer datos
# ============================================================
mu = df["mu"].values
alpha = df["alpha"].values
deform = df["deformacion_pct"].values
sigma = df["sigma_resultado"].values

# Construir X e y
X = np.column_stack([mu, alpha, deform])
y = sigma

# ============================================================
# 6. Train/Test split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ============================================================
# 7. Escalado
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 8. Guardar en HDF5
# ============================================================
with h5py.File('train_test_split.h5', 'w') as f:
    f.create_dataset('X_train', data=X_train_scaled, compression='gzip')
    f.create_dataset('X_test', data=X_test_scaled, compression='gzip')
    f.create_dataset('y_train', data=y_train, compression='gzip')
    f.create_dataset('y_test', data=y_test, compression='gzip')

    f.attrs['scaler_mean'] = scaler.mean_.tolist()
    f.attrs['scaler_scale'] = scaler.scale_.tolist()
    f.attrs['n_train'] = len(X_train)
    f.attrs['n_test'] = len(X_test)
    f.attrs['date_split'] = datetime.now().isoformat()

print("\nArchivo guardado como: train_test_split.h5")
