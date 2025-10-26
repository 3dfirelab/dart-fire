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


    #inputDir = '/media/paugam/arpeich/FDS/Erez_Kerosene2/Postproc/3DFire/' 
    inputDir = '/media/paugam/arpeich/FDS/Erez_Kerosene2/Postproc/3DFire_spectr/' 
    files = sorted(glob.glob(inputDir+'*.pbz2'))

    if not(os.path.isfile(inputDir+'lineData.npy') ):

        Yh2o=[]
        Yco2=[]
        Yco=[]
        temp=[]
        xh2o_ref=[]
        xco2_ref=[]
        xco_ref=[]
        fv=[]

        time_fds = []
        timeArr = np.load(inputDir.replace('3DFire')+'../FromModels/timeSeries.npy')


        #for file_ in np.array(files)[(np.random.choice(len(files), min([len(files),15]), replace=False))]:
        for file_ in files: 

            print(file_)
            xs,ys,zs,wind_speed,Firescene = myPickle.decompress(file_)
            iik = np.abs(zs-0.401).argmin() # kero
            Firescene = Firescene.view(np.recarray)

            temp.append(     Firescene.Temp[:,200,iik])
            xh2o_ref.append( Firescene.xH2O[:,200,iik])
            xco_ref.append(  Firescene.xCO[ :,200,iik])
            xco2_ref.append( Firescene.xCO2[:,200,iik])
            fv.append(       Firescene.fv[  :,200,iik])

            #get exact time from FDS
            time_file =        float(os.path.basename(file_.replace('.pickle.pbz2','')).split('_')[2]) \
                        + 0.01*float(os.path.basename(file_.replace('.pickle.pbz2','')).split('_')[3])
            idxt = np.abs(timeArr['time']-time_file).argmin()
            time_fds.append(timeArr['time'][idxt])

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
        time_fds = np.array(time_fds)

        np.save(inputDir+'lineData.npy', [xh2o_ref, xco2_ref, xco_ref, temp, fv] )
        np.save(inputDir+'lineXS.npy', xs )
        np.save(inputDir+'lineTime.npy', time_fds )

   
    else : 
        xh2o_ref, xco2_ref, xco_ref, temp, fv = np.load(inputDir+'lineData.npy')
        xs = np.load(inputDir+'lineXS.npy')
        time_fds = np.load(inputDir+'lineTime.npy')



    #set line with data extracted from bordar paper
    df = pandas.read_csv('./KERO/Bordar_fv.csv', header=None) 
    f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
    fv_b = f(xs) 
    
    df = pandas.read_csv('./KERO/Bordar_temp.csv', header=None) 
    f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
    temp_b = f(xs) 
    
    df = pandas.read_csv('./KERO/Bordar_xCO.csv', header=None) 
    f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
    xCO_b = f(xs) 

    df = pandas.read_csv('./KERO/Bordar_xCO2.csv', header=None) 
    f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
    xCO2_b = f(xs) 

    df = pandas.read_csv('./KERO/Bordar_xH2O.csv', header=None) 
    f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
    xH2O_b = f(xs) 



    #plot
    fig = plt.figure(figsize=(15,6))


    temp -= 273.14
    ax = plt.subplot(231)
    ax.plot(xs, temp.mean(axis=0))
    ax.plot(xs, temp_b, c='b', linestyle=':')
    ax.set_ylabel('T(C)')
    ax.set_title('solid=mean, fill=min-max, dashed=Bordbar')
    try:
        #ax.fill_between(xs, temp.mean(axis=0)-temp.std(axis=0), temp.mean(axis=0)+temp.std(axis=0), alpha=0.4)
        ax.fill_between(xs, temp.min(axis=0), temp.max(axis=0), alpha=0.4)
    except: 
        pass

    ax = plt.subplot(232)
    ax.plot(xs, fv.mean(axis=0), c='r')
    ax.plot(xs, fv_b, c='r', linestyle=':')
    ax.set_ylabel('fv')
    try:
        ax.fill_between(xs, fv.min(axis=0), fv.max(axis=0), color='r', alpha=0.4)
    except: 
        pass
    
    ax = plt.subplot(233)
    ax.plot(xs, xh2o_ref.mean(axis=0), c='k')
    ax.plot(xs, xH2O_b, c='k', linestyle=':')
    ax.set_ylabel('xH2O')
    try: 
        ax.fill_between(xs, xh2o_ref.min(axis=0), xh2o_ref.max(axis=0), color='k', alpha=0.4)
    except: 
        pass

    ax = plt.subplot(234)
    ax.plot(xs, xco_ref.mean(axis=0), c='g')
    ax.plot(xs, xCO_b, c='g', linestyle=':')
    ax.set_ylabel('xCO')
    try:
        ax.fill_between(xs, xco_ref.min(axis=0), xco_ref.max(axis=0), color='g', alpha=0.4)
    except: 
        pass

    ax = plt.subplot(235)
    ax.plot(xs, xco2_ref.mean(axis=0), c='b')
    ax.plot(xs, xCO2_b, c='b', linestyle=':')
    ax.set_ylabel('xCO2')
    try:
        ax.fill_between(xs, xco2_ref.min(axis=0), xco2_ref.max(axis=0), color='b', alpha=0.4)
    except: 
        pass


    #plt.show()
    #sys.exit()
    fig.savefig(inputDir+'lineData.png')
    plt.close(fig)


