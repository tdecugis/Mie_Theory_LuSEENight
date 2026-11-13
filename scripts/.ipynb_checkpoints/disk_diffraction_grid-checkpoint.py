#disk diffraction grid function


import numpy as np
import scipy.optimize as opt
from scipy.interpolate import interp1d
import scipy.special as sc
import matplotlib
import matplotlib.pyplot as plt
import math
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap
from multiprocessing import Pool
import time
import pandas as pd

def simplommel_V(u, v, R):
    '''
    IN: u and v, two positive real numbers where v < u, and R the upper bound for the remainder for our approximation of the Lommel Function

    OUT: the sum of the squares of V0 and V1, which represent the lommel functions V0(u,v) and V1(u,v) respectively
    '''
    
    V0, V1 =  np.zeros(len(v)),  np.zeros(len(v))

    for m in range(0, R):
        V0 += ((-1)**m) * ((v/u)**(2 * m)) * sc.jv(2 * m, v)
        V1 += ((-1)**m) * ((v/u)**(1 + 2*m)) * sc.jv(1 + 2*m, v)
    return V0**2 + V1**2

#int(math.log(R)/(2*math.log(v/u))) + 1, formula for lommel_V intensity

def simplommel_U(u, v, R):
    
    U1, U2 =  np.zeros(len(v)),  np.zeros(len(v))

    for m in range(0, R):
        U1 += ((-1)**m) * ((u/v)**(1 + 2*m)) * sc.jv(1 + 2*m, v)
        U2 += ((-1)**m) * ((u/v)**(2 + 2*m)) * sc.jv(2 + 2*m, v)
    return 1 + U1**2 + U2**2 - 2 * U1 * np.sin((u**2 + v**2)/(2*u)) + 2*U2*np.cos((u**2 + v**2)/(2*u))


def circ_diff_intensity_test(z, s, d, k, f = lambda x: 1, r=1738, num_terms = 1000):
    '''
    IN: 
    -z: an array describing the distances of the plane from the disk we wish to calculate, so a plane at 500 km, 1000 km, etc… from disk
    -s: an array describing positions on each plane with theta = 90°, so only varying on one axis
    -d: the distance between the wave source and the disk
    -k: the wavenumber 2pi/lambda
    -r: the radius of the disk, by default simply the radius of the Moon, in km
    -num_terms: number of terms used in lommel function series calculation

    OUT:
    -intensities: An array with the intensities mapped to each point on the z-axis
    '''
    intensities = []
    for a_z in z:
        u = k*r**2 * (a_z + d)/ (a_z*d) 
        v = k*r * s / a_z
        A = f(a_z)
        #(a_z**2 + s**2 + d**2)
        A = (a_z**2 + s**2 + d**2)/((a_z + d)**2)
        I_a_z = np.where(v/u <= 1, A*simplommel_V(u, v, num_terms), A*simplommel_U(u, v, num_terms))

        intensities.append(I_a_z)
    return intensities

def intensity_shadow_edge(z, s, d, num_terms = 100, r = 1738):
    intensities = []
    for a_z in z:
        u = k*r**2 * (a_z + d)/ (a_z*d) 
        v = k*r * s / a_z
        I_a_z = (1/(4*(z+d**2)))*(1 + sc.jv(0, v)**2 + 2*sc.jv(0, v)*np.cos(v))
    return I_a_z