import sys
import os
import glob
import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
import importlib
import math 
import pdb

case='kero'
databasename = 'fluid_Gas_4D_Erez_L010cm'
imbckgrd = plt.imread("../../data_static/HadiBordbarRes/jqsrtFig5Top-12-7000.png")

wl, radiance_wl, wn, radiance_wn = np.load('wlnradianceln_{:s}_{:s}.npy'.format(case,databasename))
rad = np.load('radianceAll_{:s}_{:s}.npy'.format(case,databasename))

#plot spectra
fig = plt.figure()
ax = plt.subplot(111)

im = ax.imshow(imbckgrd, extent=[0, 7000, 0, 12])
#[ax.scatter( wn[it], radiance_wn[it], s=10, c='tab:blue', alpha=.01) for it in range(wn.shape[0])]
ax.scatter( wn[0], radiance_wn.mean(axis=0), s=10, c='k', label='DART') 
#for ii in range(wn.shape[0]):
#    ax.annotate('{:02d}'.format(1000+50*ii), ( wn[ii], radiance_wn[ii]) ) 


spectra_exp = np.array([[801.6352689617604, 3.0184218926318724],
[892.8672836108035, 3.430502942485534],
[944.1852918508903, 3.8447406161910873],
[1001.205301006542, 4.227956085257899],
[1075.3313129088895, 4.6176888242068],
[1138.0533229801065, 4.994387023391523],
[1186.4971518969003, 5.335777162355965]])
    
#ax.plot(spectra_exp[:,0], spectra_exp[:,1], c='0.2', label='jqsrt exp')

#ax.legend()
ax.set_xlim(0,8000)
ax.set_ylim(0,12.5)
ax.set_ylabel('W/m2/str/cm-1')
ax.set_xlabel('cm-1')
ax.legend()

x0,x1 = 0,7000 #ax.get_xlim()
y0,y1 = 0, 12  #ax.get_ylim()
ax.imshow(imbckgrd, extent=[x0, x1, y0, y1], aspect='auto')

#fig.savefig(('./wnradiancen2_{:s}_{:s}.png'.format(case,databasename)))
plt.show()
#plt.close(fig)

