import h5py
with h5py.File('results/poc_results.h5', 'r') as f:
    rf_imp = f['feature_importance'][:]
with h5py.File('results/sobol_analysis.h5', 'r') as f:
    sobol_s1 = f['S1'][:]
print(f"RF ranking: {np.argsort(rf_imp[:2])} | Sobol ranking: {np.argsort(sobol_s1)}")
