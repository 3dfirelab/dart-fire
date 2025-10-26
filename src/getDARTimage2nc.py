import numpy as np 
from netCDF4 import Dataset
import importlib 
import argparse
import os 
import glob 
import socket
import sys
import math



##########################################
if __name__ == '__main__':
##########################################

    parser = argparse.ArgumentParser(description='this is the driver of the FireScene generator algo.')
    parser.add_argument('-i','--input', help='Input simulation name',required=True)
    parser.add_argument('-s','--flag_restart', help='True = restart after last DART simulation completed',required=False)
    parser.add_argument('-p','--parallel', help='flag for multiprocessing',required=False)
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

    #define flag_parallel
    if args.parallel is None:
        flag_parallel = True
    else:
        if  args.parallel in ['true', 'TRUE' , 'True' , '1', 't', 'y', 'yes', 'yeah', 'yup', 'certainly', 'uh-huh']:
            flag_parallel = True
        else:
            flag_parallel = False

    #define flag_restart
    if args.flag_restart is None:
        flag_restart = True
    else:
        if  args.flag_restart in ['true', 'TRUE' , 'True' , '1', 't', 'y', 'yes', 'yeah', 'yup', 'certainly', 'uh-huh']:
            flag_restart = True
        else:
            flag_restart = False


    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('run for ', FireName)
    print('         flag_parallel:', flag_parallel)
    print('         flag_restart :', flag_restart)
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    inputConfig =importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()
    
    #adapt to computer
    if socket.gethostname() == 'pc70682':
        inputConfig.params_model['input_dir']  =  inputConfig.params_model['input_dir'].replace('/mnt/data/','/home/paugam/disc/MoritzData/')
        inputConfig.params_model['output_dir'] =  inputConfig.params_model['output_dir'].replace('/mnt/data/','/home/paugam/disc/MoritzData/')
        inputConfig.params_2DFS['root']        =  inputConfig.params_2DFS['root'].replace('/mnt/data/','/home/paugam/disc/MoritzData/')

    if socket.gethostname() == 'coreff':
        inputConfig.params_model['input_dir'] = inputConfig.params_model['input_dir'].replace('/mnt/data/FDS/', '/home/paugam/Data/FDS/')
        inputConfig.params_model['output_dir'] = inputConfig.params_model['output_dir'].replace('/mnt/data/FDS/', '/home/paugam/Data/FDS/')

    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'):
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']

    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in']
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/'
    DARTimageflag = '_{:s}'.format(inputConfig.params_DART['dart_config_bands']) if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''

    image_outDir  = root_postproc + 'DART_image{:s}/OneImage/'.format(DARTimageflag)

    dircameras = sorted(glob.glob(image_outDir+'*/'))

    for icam, dir_ in enumerate(dircameras):
        npyfiles = sorted(glob.glob(dir_+'*.npy'))
        if len(npyfiles)==0: continue
        bts = []
        times = []
        for ifile, file_ in enumerate(npyfiles):

            bt, rad = np.load(file_)
            bts.append(bt)
            time = (np.array(file_.split('.')[0].split('_')[-3:-1], dtype=float) * np.array([1,1.e-2])).sum()
            times.append(time)

            if ifile == 0:
                cameraInfo = np.load(root_postproc + '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s/cameraInfo.npy'.format(DARTimageflag, 
                                     *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1]) )
                cameraInfo = cameraInfo.view(np.recarray)
            
        bts = np.dstack(bts)
        

        #save netcdf
        
        filename_out = os.path.join(dir_,FireName+".nc")
        if os.path.isfile(filename_out):
            os.remove(filename_out)
        
        ncfile = Dataset(filename_out,'w')
        ncfile.description = 'simulated Infra Red images simulated with DART'
        # Global attributes
        setattr(ncfile, 'created', 'R. Paugam')
        setattr(ncfile, 'company', '')
        setattr(ncfile, 'title', 'DART simulated Brightness Temperature')
        setattr(ncfile, 'camera_name', cameraInfo.name[icam])
        setattr(ncfile, 'camera_focal', cameraInfo.focal[icam])
        setattr(ncfile, 'camera_fov', cameraInfo.fov[icam])
        setattr(ncfile, 'camera_sizeX', cameraInfo.sizeX[icam])
        setattr(ncfile, 'camera_sizeY', cameraInfo.sizeY[icam])

        ii = np.arange(bts.shape[0])
        jj = np.arange(bts.shape[1])

        # dimensions
        ncfile.createDimension('i',ii.shape[0])
        ncfile.createDimension('j',jj.shape[0])
        ncfile.createDimension('time',None)

        # variables
        ncx = ncfile.createVariable('i', 'f8', ('i',))
        setattr(ncx, 'long_name', 'i')
        setattr(ncx, 'standard_name', 'i')
        setattr(ncx, 'units','px')

        ncy = ncfile.createVariable('j', 'f8', ('j',))
        setattr(ncy, 'long_name', 'j')
        setattr(ncy, 'standard_name', 'j')
        setattr(ncy, 'units','px')

        ncTime = ncfile.createVariable('time', 'f8', ('time',))
        setattr(ncTime, 'long_name', 'time')
        setattr(ncTime, 'standard_name', 'time')
        setattr(ncTime, 'units','seconds since fire ignition')

        ncBT    = ncfile.createVariable('BT',    'f8', ('time', 'j', 'i',))
        setattr(ncBT, 'long_name', 'Brightness Temperature')
        setattr(ncBT, 'standard_name', 'BT')
        setattr(ncBT, 'units', 'K')
        setattr(ncBT, 'valid_min',  bts.min())
        setattr(ncBT, 'valid_max',  bts.max())
    
        ncx[:] = ii
        ncy[:] = jj

        def for_display_in_netcdf(arr):
            nx,ny = arr.shape
            return np.swapaxes(arr,0,1)

        for itime,time in enumerate(times):
            ncTime[itime] = times[itime]
            ncBT[itime,:,:]       = for_display_in_netcdf(bts[:,:,itime])

        ncfile.close()



