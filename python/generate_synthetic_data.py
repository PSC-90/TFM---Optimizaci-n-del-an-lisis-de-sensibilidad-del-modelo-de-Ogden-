import os
os.makedirs("data", exist_ok=True)

import numpy as np
import h5py

from datetime import datetime

np.random.seed(42)
n_samples = 300

mu_samples = np.random.uniform(0.3, 2.0, n_samples)
alpha_samples = np.random.uniform(1.0, 2.0, n_samples)

lambda_uniaxial = np.random.uniform(1.5, 3.0, n_samples)
lambda_biaxial = np.random.uniform(1.4, 2.5, n_samples)
gamma_shear = np.random.uniform(0.5, 2.0, n_samples)

sigma_uni = np.array([ogden_stress_uniaxial(l, m, a)
                      for l, m, a in zip(lambda_uniaxial, mu_samples, alpha_samples)])
sigma_bi = np.array([ogden_stress_biaxial(l, m, a)
                     for l, m, a in zip(lambda_biaxial, mu_samples, alpha_samples)])
sigma_sh = np.array([ogden_stress_shear(g, m, a)
                     for g, m, a in zip(gamma_shear, mu_samples, alpha_samples)])

with h5py.File('data/synthetic_300.h5', 'w') as f:
    f.create_dataset('mu', data=mu_samples, compression='gzip', compression_opts=9)
    f.create_dataset('alpha', data=alpha_samples, compression='gzip', compression_opts=9)
    f.create_dataset('lambda_uniaxial', data=lambda_uniaxial, compression='gzip', compression_opts=9)
    f.create_dataset('sigma_uniaxial', data=sigma_uni, compression='gzip', compression_opts=9)
    f.create_dataset('lambda_biaxial', data=lambda_biaxial, compression='gzip', compression_opts=9)
    f.create_dataset('sigma_biaxial', data=sigma_bi, compression='gzip', compression_opts=9)
    f.create_dataset('gamma_shear', data=gamma_shear, compression='gzip', compression_opts=9)
    f.create_dataset('sigma_shear', data=sigma_sh, compression='gzip', compression_opts=9)

    f.attrs['n_samples'] = 300
    f.attrs['model'] = 'Ogden_single_term'
    f.attrs['deformation_type'] = 'GRANDES_DEFORMACIONES'
    f.attrs['lambda_range_uni'] = str([lambda_uniaxial.min(), lambda_uniaxial.max()])
    f.attrs['sigma_range_uni'] = str([sigma_uni.min(), sigma_uni.max()])
    f.attrs['units'] = 'MPa'
    f.attrs['date_created'] = datetime.now().isoformat()
    f.attrs['purpose'] = 'PoC: RF vs Sobol en NO LINEALIDAD extrema'


print_hdf5_structure('data/synthetic_300.h5')
