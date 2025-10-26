import numpy as np 
import argparse
import socket
import importlib
import os
import pandas 
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
from netCDF4 import Dataset

################################
if __name__ == '__main__':
################################


    parser = argparse.ArgumentParser(description='this is the driver of the FireScene generator algo.')
    parser.add_argument('-i','--input', help='Input simulation name',required=True)
    args = parser.parse_args()

    #define FireName
    if args.input.isdigit():
        if args.input == '1':
            FireName = 'test'
        elif args.input == '2':
            FireName = 'fireFlux'
        elif args.input == '3':
            FireName = 'knp14_skukuza6'
        else:
            print('number not defined')
            sys.exit()
    else:
        FireName = args.input

    inputConfig =importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()

    #adapt to computer
    if socket.gethostname() == 'pc70682':
        inputConfig.params_model['input_dir']  =  inputConfig.params_model['input_dir'].replace('/mnt/data/','/home/paugam/disc/MoritzData/')
        inputConfig.params_model['output_dir'] =  inputConfig.params_model['output_dir'].replace('/mnt/data/','/home/paugam/disc/MoritzData/')
        inputConfig.params_2DFS['root']        =  inputConfig.params_2DFS['root'].replace('/mnt/data/','/home/paugam/disc/MoritzData/')

    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'):
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']

    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in']
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/'
    DARTimageflag = '_{:s}'.format(inputConfig.params_DART['dart_config_bands'])\
                    if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''
    image_outDir  = root_postproc + 'DART_image{:s}/'.format(DARTimageflag)


    #load FRP
    frp_pp = np.load(image_outDir+'frpPostprocessed.npy'); frp_pp     = frp_pp.view(np.recarray)


    #load MLR
    file_ = '{:s}/../{:s}_hrr.csv'.format(root_postproc,inputConfig.params_2DFS['fire_name'])
    df_hrr = pandas.read_csv(file_, header=1, sep=',')


    #load fuel info
    ncfuel = Dataset(root_postproc+'outputFile/Fuel/{:s}_fuels.nc'.format(inputConfig.params_2DFS['fire_name']))
    part = np.zeros(ncfuel['time'].shape[0],
                    dtype=np.dtype([('time',float),('MassDry',float),('MassChar',float),('MassAsh',float),('MassWater',float)]))  
    part = part.view(np.recarray)
    for itime, time in enumerate(ncfuel['time'][:]):
        part.time[itime] = time
        for key in part.dtype.names: 
            if key == 'time': continue
            part[key][itime] = ncfuel[key][itime,:,:,:].data.sum()


    
    mpl.rcdefaults()
    mpl.rcParams['text.usetex'] = True
    #mpl.rcParams['font.size'] = 16.
    #mpl.rcParams['axes.linewidth'] = 1
    #mpl.rcParams['axes.labelsize'] = 14.
    #mpl.rcParams['xtick.labelsize'] = 14.
    #mpl.rcParams['ytick.labelsize'] = 14.
    mpl.rcParams['figure.subplot.left'] = .05
    mpl.rcParams['figure.subplot.right'] = .95
    mpl.rcParams['figure.subplot.top'] = .9
    mpl.rcParams['figure.subplot.bottom'] = .1
    mpl.rcParams['figure.subplot.hspace'] = 0.02
    mpl.rcParams['figure.subplot.wspace'] = 0.3
    fig_georef = plt.figure(2, figsize=(13,5)) 


    ax = plt.subplot(121)
    ax.plot(frp_pp.time,frp_pp.modelled,'o-',label='FRP - DART') 
    ax.set_ylabel('FRP (MW)')
    ax.set_xlabel('time (s)')
    ax.plot(df_hrr['Time'],.14*df_hrr['HRR']*1.e-3,label='Rad=.14xHRR',c='orange') 
    ax.legend(loc=2)

    
    bx = ax.twinx()
    bx.plot(df_hrr['Time'],df_hrr['MLR_CELLULOSE'],label='MLR',c='m') 
    bx.set_ylabel('Mass Loss Rate (kg/s)')
    bx.legend(loc=0)
    
   


    HRR = np.array(df_hrr['HRR'])
    MLR_celluluse = np.array(df_hrr['MLR_CELLULOSE'])
    time_ = np.array(df_hrr['Time'])
    mlr = []; hrr = []; radFDS=[]
    for time in frp_pp.time:
        idx_ = np.abs(time_-time).argmin()
        mlr.append(MLR_celluluse[idx_])
        hrr.append(HRR[idx_])
        radFDS.append(.14*HRR[idx_]*1.e-3)
        print ( time, time_[idx_])
    mlr = np.array(mlr)
    radFDS = np.array(radFDS)

    ax = plt.subplot(122)
    ax.scatter(frp_pp.modelled, mlr, label= 'MLR($FRP_{DART}$)')
    ax.scatter(radFDS, mlr , label='MLR($RAD_{FDS}$)', c='orange')
    xx = np.array([ min([frp_pp.modelled.min(),radFDS.min()]),  max([frp_pp.modelled.max(),radFDS.max()]) ])
    ax.plot(xx, 0.368*xx, label=r'MLR=$\beta_{cf}$FRP', c='k')
    ax.legend()
    ax.set_xlabel('FRP (MW)')
    ax.set_ylabel('MLR (kg/s)')
    plt.show()
