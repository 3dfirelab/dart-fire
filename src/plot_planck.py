import numpy as np 
import matplotlib.pyplot as plt
import sys
import importlib


sys.path.append('./tools/')
import spectralTools
importlib.reload(spectralTools)



wl = np.linspace(1.1,10,100)
#wn = np.linspace(100,8000,100)
#wl = 1.e4/wn
T = 900. #K

radwl = spectralTools.planck_radiance_wn(wl,np.array([T]*len(wl)))

idxmir  = np.abs(wl-4).argmin()
idxlwir = np.abs(wl-10).argmin()


print(radwl[idxmir], radwl[idxlwir])


ax = plt.subplot(121)
#ax.plot(wl,radwn,'o-')
#ax = ax.twiny()
ax.plot(wl,radwl)
ax.set_ylim(0,14.e3)
#ax = plt.subplot(122)
#wn = 1.e4/wl
#ax.plot(wn,radwn,c='orange')
#ax.set_ylim(0,14.e3)
plt.show()
