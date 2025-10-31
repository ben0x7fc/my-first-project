#!/usr/bin/env python3

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import scipy.integrate as integrate

T = 78.3 # K
k = 8.617333262145e-5 # eV/K

#Decent Initial Guess
E_g = 1.64
E_fe = .101
E_fh = .079
scale = 10

def fermi_func(E_photon, E_fe, E_fh, scale, E_g):
    E_photon = np.maximum(E_photon, E_g)
    logsum = np.log(1+np.exp((E_photon-E_g-E_fe)/(k*T))) \
           - np.log(1+np.exp(E_fh/(k*T))) \
           - np.log(1+np.exp(-E_fe/(k*T))) \
           + np.log(1+np.exp((-E_photon+E_g+E_fh)/(k*T)))
    return scale*k*T/(np.exp((E_photon-E_g-E_fh-E_fe)/(k*T))-1)*logsum

# def D_e(E):
#     return np.heaviside(E, 1)

# def D_h(E_photon, E):
#     return 1-np.heaviside(E-E_photon+E_g, 1)

# def fermi_integrand(E, E_photon, E_fe, E_fh, scale, E_g):
#     return scale / ( (1+np.exp((E-E_fe)/(k*T))) * (1+np.exp((E_photon-E-E_g-E_fh)/(k*T))) ) \
#            * D_e(E)*D_h(E_photon, E)

# def fermi_func(E_photon, E_fe, E_fh, scale, E_g):
#     inf = 4
#     return integrate.quad_vec(fermi_integrand, 0, inf, args=(E_photon, E_fe, E_fh, scale, E_g))[0]

# E_photon = np.linspace(1.6, 2, 100)
# plt.plot(E_photon, fermi_func(E_photon, E_fe, E_fh, scale, E_g))
# plt.show()