import numpy as np

def ogden_stress_uniaxial(lambda_uni, mu, alpha):
    """Esfuerzo uniaxial Ogden (λ = 1.5-3.0 GRANDES)"""
    sigma = 2 * mu * (lambda_uni**alpha - lambda_uni**(-alpha/2))
    return sigma

def ogden_stress_biaxial(lambda_bi, mu, alpha):
    """Esfuerzo biaxial equi-biaxial"""
    sigma = 2 * mu * (lambda_bi**alpha - lambda_bi**(-2*alpha))
    return sigma

def ogden_stress_shear(gamma, mu, alpha):
    """Esfuerzo cortante NO LINEAL"""
    sigma_shear = mu * gamma * np.sqrt(1 + gamma**2)
    return sigma_shear
