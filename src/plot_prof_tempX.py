import numpy as np 
import matplotlib.pyplot as plt
import glob 
import sys
import pdb
import os
import pandas 
from scipy import interpolate

sys.path.append('./tools/')
import myPickle



###########################
if __name__ == '__main__':
###########################


    inputDir = '/mnt/data/FDS/Acetone_03circ2/Postproc/3DFire/' 

    if not(os.path.isfile(inputDir+'profData.npy') ):
        files = sorted(glob.glob(inputDir+'*.pbz2'))

        Yh2o=[]
        Yco2=[]
        Yco=[]
        temp=[]
        xh2o_ref=[]
        xco2_ref=[]
        xco_ref=[]
        fv=[]

        #for file_ in np.array(files)[(np.random.choice(len(files), min([len(files),15]), replace=False))]:
        for file_ in files: 

            print(file_)
            xs,ys,zs,wind_speed,Firescene = myPickle.decompress(file_)
            Firescene = Firescene.view(np.recarray)

            nx = Firescene.Temp.shape[0]
            ny = Firescene.Temp.shape[1]
            nxb = int(nx/2)-1 
            nxe = int(nx/2)+1 
            nyb = int(ny/2)-1 
            nye = int(ny/2)+1 

            temp.append(     Firescene.Temp[nxb:nxe,nyb:nye,:].mean(axis=(0,1)))
            xh2o_ref.append( Firescene.xH2O[nxb:nxe,nyb:nye,:].mean(axis=(0,1)))
            xco_ref.append(  Firescene.xCO[nxb:nxe,nyb:nye,:].mean(axis=(0,1)))
            xco2_ref.append( Firescene.xCO2[nxb:nxe,nyb:nye,:].mean(axis=(0,1)))
            fv.append(       Firescene.fv[nxb:nxe,nyb:nye,:].mean(axis=(0,1)))

            '''
            #Yh2o.append(nc['MASS FRACTION WATER VAPOR'][:,:,:])
            #Yco2.append(nc['MASS FRACTION CARBON DIOXIDE'][:,:,:])
            #Yco.append( nc['MASS FRACTION CARBON MONOXIDE'][:,:,:])
            temp.append(nc['TEMPERATURE'][:,:,:])

            xh2o_ref.append(nc['VOLUME FRACTION WATER VAPOR'][:,:,:])
            xco2_ref.append(nc['VOLUME FRACTION CARBON DIOXIDE'][:,:,:])
            xco_ref.append( nc['VOLUME FRACTION CARBON MONOXIDE'][:,:,:])
            
            fv.append( nc['AEROSOL VOLUME FRACTION SOOT'][:,:,:])
            '''
        #Yh2o = np.array(Yh2o)
        #Yco2 = np.array(Yco2)
        #Yco  = np.array(Yco )

        xh2o_ref = np.array(xh2o_ref)
        xco2_ref = np.array(xco2_ref)
        xco_ref  = np.array(xco_ref )
        temp     = np.array(temp)
        fv       = np.array(fv)

        np.save(inputDir+'profData.npy', [xh2o_ref, xco2_ref, xco_ref, temp, fv] )
        np.save(inputDir+'profZS.npy', zs )

   
    else : 
        xh2o_ref, xco2_ref, xco_ref, temp, fv = np.load(inputDir+'profData.npy')
        zs = np.load(inputDir+'profZS.npy')



    #plot
    fig = plt.figure(figsize=(12,6))


    #temp -= 273.14
    ax = plt.subplot(231)
    ax.plot(temp.mean(axis=0), zs)
    ax.set_ylabel('T(K)')
    ax.set_title('solid=mean, fill=min-max,' )
    try:
        ax.fill_betweenx( zs, temp.min(axis=0), temp.max(axis=0), alpha=0.4)
    except: 
        pass

    ax = plt.subplot(232)
    ax.plot( fv.mean(axis=0), zs, c='r')
    ax.set_ylabel('fv')
    try:
        ax.fill_betweenx(zs, fv.min(axis=0), fv.max(axis=0), color='r', alpha=0.4)
    except: 
        pass
    
    ax = plt.subplot(233)
    ax.plot(xh2o_ref.mean(axis=0),zs, c='k')
    ax.set_ylabel('xH2O')
    try: 
        ax.fill_betweenx(zs, xh2o_ref.min(axis=0), xh2o_ref.max(axis=0), color='k', alpha=0.4)
    except: 
        pass

    ax = plt.subplot(234)
    ax.plot(xco_ref.mean(axis=0),zs, c='g')
    ax.set_ylabel('xCO')
    try:
        ax.fill_betweenx(zs, xco_ref.min(axis=0), xco_ref.max(axis=0), color='g', alpha=0.4)
    except: 
        pass

    ax = plt.subplot(235)
    ax.plot(xco2_ref.mean(axis=0), zs, c='b')
    ax.set_ylabel('xCO2')
    try:
        ax.fill_betweenx(zs, xco2_ref.min(axis=0), xco2_ref.max(axis=0), color='b', alpha=0.4)
    except: 
        pass


    plt.show()
    sys.exit()
    fig.savefig(inputDir+'profData.png')
    plt.close(fig)


