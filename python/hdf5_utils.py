"""Utilidades para manejo eficiente de HDF5"""

import h5py
import numpy as np
from datetime import datetime

def save_to_hdf5(filename, data_dict, metadata_dict=None, mode='w'):
    """
    Guardar datos en HDF5 con metadatos

    Args:
        filename: ruta archivo .h5
        data_dict: {'nombre': array, ...}
        metadata_dict: {'key': valor, ...}
        mode: 'w' (crear) o 'a' (append)

    Ejemplo:
        data = {'mu': np.array([0.5, 0.7]), 'sigma': np.array([1.2, 2.3])}
        meta = {'units': 'MPa', 'date': '2025-03-20'}
        save_to_hdf5('results.h5', data, meta)
    """
    with h5py.File(filename, mode) as f:
        for name, data in data_dict.items():
            if name not in f:
                f.create_dataset(name, data=data, compression='gzip', compression_opts=9)

        if metadata_dict:
            for key, value in metadata_dict.items():
                if isinstance(value, (list, np.ndarray)):
                    f.attrs[key] = str(value)
                else:
                    f.attrs[key] = value

    print(f"Datos guardados en {filename}")

def load_from_hdf5(filename, datasets=None):
    """Cargar datos y metadatos de HDF5"""
    data_dict = {}
    metadata_dict = {}

    with h5py.File(filename, 'r') as f:
        datasets_to_load = datasets if datasets else list(f.keys())
        for name in datasets_to_load:
            if name in f:
                data_dict[name] = f[name][:]

        for key, value in f.attrs.items():
            metadata_dict[key] = value

    return data_dict, metadata_dict

def print_hdf5_structure(filename):
    """Imprimir estructura y metadatos de archivo HDF5"""
    print(f"\n Estructura de {filename}:")
    with h5py.File(filename, 'r') as f:
        print(f"  Datasets: {list(f.keys())}")
        for name in f.keys():
            print(f"    {name}: {f[name].shape} {f[name].dtype}")

        print(f"  Metadatos:")
        for key, value in f.attrs.items():
            print(f"    {key}: {value}")
