from __future__ import division
from past.utils import old_div
import numpy as np 
import matplotlib.pyplot as plt
from scipy import optimize

######################################################################
def planck_radiance(wavelength,BT):
    # input: wavelength is the wavelength in micron
    #        BT is the brightness Temperature
    # output: the Radiance in W/(m2.sr.um) 
    #
    #      Quantity      Sym.     Value          Unit         Relative
    #                                                      uncertainty (ppm)
    #    -------------------------------------------------------------------
    #     speed of light   c    299792458          m/s          exact
    #      in a vacuum
    #
    #        Planck        h    6.6260755(40)   1.0e-34Js       0.60
    #       constant
    #
    #       Boltzmann      k    1.380658(12)    1.0e-index      8.5
    #       constant

    c = 299792458.e0
    h = 6.6260755e-34 
    k = 1.380658e-23

    # constant
    c1 =  2*h*c*c  # [W.m2]
    c2 =  old_div(h*c,k)    # [K.m]

    L = np.zeros(wavelength.shape)
    idx___ok = np.where(BT > 0)
    idx_nook = np.where(BT == 0)

    L[idx___ok] = old_div(c1, ( (wavelength[idx___ok]*1.e-6)**5 * ( np.exp(old_div(c2,(wavelength[idx___ok]*1.e-6*BT[idx___ok])) ) - 1 ) )) * 1.e-6
    L[idx_nook] = 0.

    return L


######################################################################
def planck_temperature(wavelength,radiance):
    # input: wavelength is the wavelength in micron
    #        Rad is the Radianace W/(m2.sr.um)
    # output: the Brightness Temperature
    #
    #      Quantity      Sym.     Value          Unit         Relative
    #                                                      uncertainty (ppm)
    #    -------------------------------------------------------------------
    #     speed of light   c    299792458          m/s          exact
    #      in a vacuum
    #
    #        Planck        h    6.6260755(40)   1.0e-34Js       0.60
    #       constant
    #
    #       Boltzmann      k    1.380658(12)    1.0e-23J/K      8.5
    #       constant
    
    c = 299792458.e0
    h = 6.6260755e-34 
    k = 1.380658e-23

    # constant
    c1 =  2*h*c*c  # [W.m2]
    c2 =  old_div(h*c,k)    # [K.m]
    
    BT = np.zeros(wavelength.shape)
    idx___ok = np.where(radiance > 0)
    idx_nook = np.where(radiance == 0)

    BT[idx___ok] = old_div(c2, ( wavelength[idx___ok]*1.e-6 * np.log( old_div(c1,( (wavelength[idx___ok]*1.e-6)**5 * radiance[idx___ok]*1.e6 )) + 1 ) ))
    BT[idx_nook] = 0.

    return BT


#################################################
def RadianceFireTemperaturemodel(temperature, coeff):
    return coeff * temperature**4


#################################################
def residuals(coeff_in):
    
    temperature = np.arange(700,1200,10)
    wavelength = np.zeros(temperature.shape[0])+3.9

    radiance = planck_radiance(wavelength,temperature)

    error = (radiance - RadianceFireTemperaturemodel(temperature, coeff_in) )

    return (error**2).sum()


##################################################


            
my_range =  tuple(1.e-10,1.e-5)
coeff_0 = np.array([1.e-8]) 
coeff_out_bfg = optimize.fmin_l_bfgs_b ( residuals, xo, approx_grad=True, bounds=myranges_bfg, iprint=-1,epsilon=0.001)


plt.plot(temperature, radiance)
plt.show()



