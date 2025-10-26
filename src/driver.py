from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
path_src = '/home/paugam/Src/'
import numpy as np
#import imp
import importlib
import sys
import os
import pdb 
import datetime
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import argparse
import asciitable
import cv2
from PIL import Image, ImageDraw
import operator
import math
import shutil 
import f90nml 
import pickle 
from scipy import ndimage, interpolate 
import glob
import socket 
import pandas

#import warnings
#warnings.filterwarnings("error") # this catch too many warning
np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning) # to stop at  VisibleDeprecationWarning
#np.warnings.filterwarnings('error', category=RuntimeWarning) # to stop at  RuntimeWarning like divide / 0

#homebrewed
import fireScene2D as fS2D
import fireScene3D as fS3D
sys.path.append('./windData/')
import read_sonicData as wind 
sys.path.append('./nadir_vis_image/')
import geoRef_vis  as visible
import geoRef_vis_ff2  as visible2
sys.path.append('./tools/')
import myPickle

import create_fuel_map as fuel
import load_MesoNH_scene as mesoNH 
import load_FDS_scene as FDS
#import cornerFireLocator as tracker
import rteModel
#import dart_tools
#import dart_tools_dao
import postprocessing_rt_output as pp
import plot_line_rad 

sys.path.append(path_src+'FireScene/data_static/')


'''
    #constant 
    delta_Hc = 20.696   # MJ/kg - heat of combustion
    emission_f_CO2 = 1665.    # g/kg
    emission_f_CO  = 101.     # g/kg
    soot_yield = 0.02   # g/g
    eps = 1.e-4
    #u_ambient = [-2.8,0]
    #T_ambient = 293.
    T_ground = 1373. # K  Wang et al 2009 using data from kremens et al 2003  
    #Lz_plot = .30
    RHO_SOOT = 1850. # kg/m3
    #veg_sv,veg_bulkD,veg_D = [1000.,10.,500.]
    #flag_txt       = False
    #flag_netcdf    = False
    #flag_plots_xml = False
    
    
    nx,ny = firefront2D.shape
    dy = dx
    dz = dx*.3 # first guess
    nz = int(round(Lz/dz,0))
    dz = 1.*Lz/nz
    z = np.arange(0.5,nz+.5,1)
    z = z*dz

    print 'call build_3DFirescene'
    return build_3DFirescene('mirCam',time,nx,ny,nz,x,y,z,dx,dy,dz,firefront2D,u_ambient,T_ambient,\
                             delta_Hc,emission_f_CO2,emission_f_CO,soot_yield,\
                             RHO_SOOT,veg_spec,\
                             eps,T_ground,name_simu,outputDir,\
                             ff_line=None,yc=None,\
                             flag_netcdf=flag_netcdf,flag_write_netcdf=flag_write_netcdf,flag_txt=flag_txt,flag_plots_xml=flag_plots_xml,getbox=getbox,
                             scale='small',burn_name=burn_flag)



    xs,ys,zs,maskPlot,Firescene= mirCam_firescene(firefront2D_in,x_in,y_in,dx_in,wind_atTime,T_ambient,\
                                                       Lz,                                   \
                                                       name_simu,burn_flag,                     \
                                                       veg_spec,                                \
                                                       time,                                    \
                                                       flag_txt=False,flag_netcdf=True, flag_write_netcdf=flag_write_netcdf,\
                                                       flag_plots_xml=True,outputDir='../data_out/') 
            dxs = xs[1]-xs[0]
            dys = ys[1]-ys[0]        
            dzs = zs[1]-zs[0]

            flag_write_netcdf = 'append'

            #for histogram
            mask_x_grid, mask_y_grid, mask_regime = mask_fire_regime(x,y,firefront2D,plotmask)
            # 1 for cooling
            # 2 for flaming
'''
#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)


#####################################################
def get_input4FireScene3D(time, inputConfig, dir_fireScene2d, diag_res_cte, ff_flow, mean_wind, flag_get_atmos=False):
   
    #save front info in dir_fireScene2d
    fireScene2D = np.array(np.zeros(ff_flow.shape),dtype=([('front',float),('frp',float),('temp',float),]))
    fireScene2D = fireScene2D.view(np.recarray)
   
    maskfront_ = np.where((ff_flow.arrivalTime>=0)&(ff_flow.arrivalTime<=time), 1, 0)
    img_, contours,hierarchy  = cv2.findContours(np.array(maskfront_, dtype=np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    front_ = np.zeros_like(maskfront_)
    for ic, contour in enumerate(contours):
        polygon =[ tuple( pt[0][::-1] ) for pt in contour ]
        if len(contour)>3:
            img = Image.new('L', front_.shape , 0)
            ImageDraw.Draw(img).polygon(polygon, outline=1, fill=0)
            idx_ = np.where(np.copy(img).T ==1 )
            front_[idx_] = 1
   
    fireScene2D.front = front_

    #%%%%%%%%%%%%%%
    #need to load FRP and Temp
    print ('NEED TO LOAD FRP AND TEMP in fireScene2D')
    #%%%%%%%%%%%%%%
    
    np.savez(dir_fireScene2d +'fireScene_' + inputConfig.params_2DFS['fire_name']                                                      \
                           + '_t_{:04d}_{:02d}.npz'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ),\
                           time=time,fs2d=fireScene2D                                                                                  ) 


    atmScene = None
    dir_atmScene  = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/FromModels/'
    timeInfo_atmScene = np.load(dir_atmScene+'timeSeries.npy'); timeInfo_atmScene = timeInfo_atmScene.view(np.recarray)
    if 'filenameRaw' in timeInfo_atmScene.dtype.names:
        file_atmSceneRaw = dir_atmScene + timeInfo_atmScene.filenameRaw[np.abs(timeInfo_atmScene.time-time).argmin()] + '.pbz2'
    else: 
        file_atmSceneRaw = None
    if 'filename' in timeInfo_atmScene.dtype.names:
        file_atmScene = dir_atmScene + timeInfo_atmScene.filename[np.abs(timeInfo_atmScene.time-time).argmin()] + '.pbz2'
    else: 
        file_atmScene = None

    if flag_get_atmos:  
        if os.path.isfile( file_atmScene ):
            flagAtm = 'atmIsScaled'
            #data = np.load(file_atmScene , allow_pickle=True)
            data = myPickle.decompress(file_atmScene) 
            time_out, atmScene = data[0], data[1]
        
        elif os.path.isfile( file_atmSceneRaw ):
            flagAtm = 'atmIsNotScaled'
            #data = np.load(file_atmSceneRaw , allow_pickle=True)
            data = myPickle.decompress(file_atmSceneRaw) 
            time_out, atmScene = data[0], data[1]

    
    #rescale according to input config
    ##################################
    if inputConfig.params_3DFS['scaling_ratio_3Dfs'] >  1:
        fields_time                    = ['front', 'frp', 'temp']
        type_fields_time               = [np.float] * len(fields_time)
        flag_interpolation_fields_time = ['max','conservative', 'skip']

        #init array
        type_fieds_all = [(field,type_field) for field,type_field in zip(fields_time,type_fields_time)]
        fireScene2D_new  = np.zeros([nx_diag, ny_diag], dtype=np.dtype(type_fieds_all) )
        fireScene2D_new = fireScene2D_new.view(np.recarray) 

        # and fill them up
        for [field, flag_interpolation_field] in zip(fields_time,flag_interpolation_fields_time):
            if flag_interpolation_field == 'skip':
                continue
            fireScene2D_new[field] = fS2D.downgrade_resolution_4nadir(fireScene2D[field], diag_res_cte , flag_interpolation=flag_interpolation_field )

        #update array
        fireScene2D = fireScene2D_new

    if flagAtm !=  'atmIsScaled':
        #rescale MesoNH to fireScene2D with inputConfig.params_3DFS['Lz']
        Lz   =  inputConfig.params_3DFS['Lz']
        dz   =  inputConfig.params_3DFS['dz']
        
        grid_edge = np.zeros([atmScene.shape[0]+1,atmScene.shape[1]+1,atmScene.shape[2]+1],dtype=np.dtype([('x',float),('y',float),('z',float)]))
        grid_edge = grid_edge.view(np.recarray)
        dx_, dy_, dz_ = atmScene.xc[1,1,1]-atmScene.xc[0,0,0], atmScene.yc[1,1,1]-atmScene.yc[0,0,0], atmScene.zc[1,1,1]-atmScene.zc[0,0,0]
        grid_edge.x[:-1,:-1,:-1] =  atmScene.xc - dx_/2
        grid_edge.y[:-1,:-1,:-1] =  atmScene.yc - dy_/2
        grid_edge.z[:-1,:-1,:-1] =  atmScene.zc - dz_/2
        
        grid_edge.x[-1,:,:] =  grid_edge.x[-2,:,:] + dx_
        grid_edge.y[-1,:,:] =  grid_edge.y[-2,:,:] 
        grid_edge.z[-1,:,:] =  grid_edge.z[-2,:,:] 

        grid_edge.x[:,-1,:] =  grid_edge.x[:,-2,:] 
        grid_edge.y[:,-1,:] =  grid_edge.y[:,-2,:] + dy_
        grid_edge.z[:,-1,:] =  grid_edge.z[:,-2,:] 

        grid_edge.x[:,:,-1] =  grid_edge.x[:,:,-2] 
        grid_edge.y[:,:,-1] =  grid_edge.y[:,:,-2] 
        grid_edge.z[:,:,-1] =  grid_edge.z[:,:,-2] + dz_
      
        atmScene, _ = mesoNH.interp_mesonh(atmScene, grid_edge, None, None, Lz, dz, flag_returnOnlyAtm=True, diag_grid=diag_res_cte)

    #load local wind 
    ###################
    print('generate surfrace wind from MNH')
    
    # if no wind available we assume wind speed = ROS  
    if atmScene is not None:
        height_wind_measure = inputConfig.params_model['height_wind_measure']
    else:
        height_wind_measure = None
    wind_speed = fS3D.local_wind(fireScene2D, ff_flow, mean_wind, time, atmScene, height_wind_measure)

    np.save('mm_wind_speed',wind_speed)
    
    
    #print('*********** LOAD wind speed **************')
    #wind_speed = np.load('mm_wind_speed.npy')

    return fireScene2D, atmScene, wind_speed


########################################
def load_devcdata(filein, iicut=None):
    #filein = '/media/paugam/arpeich/FDS/Erez_Kerosene_Hadi/Erez_Kerosene_1_75m_RF_0_3_2stepSoot_devc.csv'

    df = pandas.read_csv(filein, na_values=['**********'], header=[1], skiprows=0, )
    if iicut is not None:
        df = df.iloc[:iicut]

    keepkey = []
    for key in list(df):
        if '0_4' in key: 
            if key.split('0_')[0] not in keepkey:
                keepkey.append(key.split('0_')[0])

    xs = np.arange(-1.95,2.0,.1)
    xs = np.append(xs,[2.0])
    xs = np.append([-2.0],xs)
    n = xs.shape[0]

    nt = np.where((df['Time']>=10) & (df['Time']<=20))[0].shape[0]
    item = ([0]*len(keepkey))
    los = np.zeros( [nt,n] ,dtype=np.dtype([(tmp,float) for tmp in keepkey]))
    los = los.view(np.recarray)
    time = np.zeros(nt)

    it=0
    for ii, row in df.iterrows():
        if row['Time']<10: continue
         
        time[it] = row['Time']

        for key in keepkey:
            for ix, x in enumerate(xs):
                dfkey = '{:s}0_4.{:d}'.format(key,ix)
                if row[dfkey] != '**********':
                    los[key][it,ix] = row[dfkey]

        it+=1

    #correct to time stamp
    time_c = np.copy(time)
    time_u = np.unique(time)
    for iu, time_u_ in enumerate(time_u):
        idx_ = np.where(time==time_u_)
        if iu < len(time_u)-1:
            incr = (time_u[iu+1]-time_u_)/len(idx_[0])
        #else keep the same incr for the last
        for ii in idx_[0]:
            time[ii]+= (ii-idx_[0][0])*incr
  
    los['T']+=273.14

    return xs, time, los


###############################################################
def generate_3DFirescene(time_in, timeSeries, mean_wind, ff_flow, inputConfig, dir_fireScene2d, dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh, \
                         flag_3DfireScene, flag_write_netcdf, flag_parallel, flag_get_atmos=True):
    
    if flag_3DfireScene:

        print('')
        print('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
        print('Generate Scene for {:s}'.format(FireName))
        print('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
        #render 3D fire scene 
        # if all from FDS
        Firescene = None
        if 'params_model' in list(inputConfig.__dict__.keys()):
       
            if not(inputConfig.params_model['onlyAtm']):
                if (flag_model_obs == 'Model')                           &\
                   (inputConfig.params_model['Atm_model_name'] == 'FDS') &\
                   (inputConfig.params_model['flag_out_3DFS_from_FDS'])  : #&\
                    
                    tmp = np.load(dir_fireScene2d +'FDSScene_mesh.npz', allow_pickle=True)
                    grid_e, grid_n, zs = tmp['grid_e'], tmp['grid_n'], tmp['zg_b']
                    
                    xs = grid_e[:,0]
                    ys= grid_n[0,:]
                    
                    if time_in < 0: 
                        time_saved_ = np.load(dir_fireScene2d +'timeSeries.npy')
                        time = time_saved_[0][0]
                        print('reference time is {:3f}s'.format(time) )
                    else: 
                        time = time_in

                    time__ = np.load(dir_fireScene2d +'FDSScene_time_' + inputConfig.params_2DFS['fire_name']                         \
                               + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1]), )[0]
                    Firescene = np.load(dir_fireScene2d +'FDSScene_' + inputConfig.params_2DFS['fire_name']                         \
                               + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1]), )
                    Firescene = Firescene.view(np.recarray)
                    
                    if time__ != time: 
                        print('check time in fds scene, stop here')
                        pdb.set_trace()
                    
                    if ff_flow.flatten().shape[0] != Firescene[:,:,0].flatten().shape[0]:
                        nratioH = int(np.sqrt(Firescene[:,:,0].flatten().shape[0]/ff_flow.flatten().shape[0]))
                        newdim = int(Firescene.shape[0]/nratioH), int(Firescene.shape[1]/nratioH)
                        nratioV = int(Firescene.shape[2]/z_mesh.shape[0])
                        Firescene_old = np.copy(Firescene)                                                      ; Firescene_old = Firescene_old.view(np.recarray)
                        Firescene = np.zeros([newdim[0], newdim[1], z_mesh.shape[0]] ,dtype=Firescene_old.dtype); Firescene     = Firescene.view(np.recarray)
                        for fieldname in Firescene.dtype.names:
                            Firescene[fieldname] = ndimage.zoom(Firescene_old[fieldname],(1./nratioH, 1./nratioH, 1./nratioV),mode='nearest', order=1) 

                      
                        #plt.imshow(Firescene.Temp[:,:,-1].T, origin='lower')
                        #plt.show()
                        #pdb.set_trace()

                    #set wind speed to zeros
                    wind_speed = np.zeros_like(Firescene.Temp[:,:,0])
            
                    if 'fds_poolFire_kero_spectr' in FireName:
                    #if FireName == 'fdsExample_multiproc':
                        mask_ftir = np.zeros_like(Firescene.Temp)
                        iij = np.abs(ys-0.0).argmin()
                        iik = np.abs(zs-0.401).argmin() # kero
                        #iik = np.abs(zs-0.121).argmin() #fdsExample
                        print('fds_poolFire_kero')
                        print(iij, iik)
                        print(ys[iij], zs[iik])
                        print(ys[iij+1], zs[iik+1])
                        mask_ftir[:,iij,iik] = 1
                       
                        Firescene.Temp[np.where(mask_ftir!=1)] = 0.0
                        Firescene.Temp_grd = 0.0
                        
                        '''
                        #use only two digit data as in hadi devc
                        ####
                        def twodigit(xx):
                            xxout = np.zeros_like(xx)
                            for i, x in enumerate(xx): 
                                xxout[i] = float('{:.2e}'.format(x))
                            return xxout
                        
                        Firescene.Temp[:,iij,iik] = twodigit(Firescene.Temp[:,iij,iik])
                        Firescene.xCO2[:,iij,iik] = twodigit(Firescene.xCO2[:,iij,iik])
                        Firescene.xCO[:,iij,iik]  = twodigit(Firescene.xCO[:,iij,iik])
                        Firescene.xH2O[:,iij,iik] = twodigit(Firescene.xH2O[:,iij,iik])
                        Firescene.fv[:,iij,iik]   = twodigit(Firescene.fv[:,iij,iik])
                        '''

                        if '_devc' in FireName:
                            #use hadi devc data
                            ####
                            #filein = '/media/paugam/arpeich/FDS/Erez_Kerosene_Hadi/Erez_Kerosene_1_75m_RF_0_3_2stepSoot_devc.csv'
                            filein = '/media/paugam/arpeich/FDS/Erez_Kerosene2/M2D175RF3_devc.csv'
                            xlos, tlos, los = load_devcdata(filein, iicut=2001)
                            ilost = np.abs(tlos-time_in).argmin()

                            f = interpolate.interp1d(xlos,los['T'][ilost], kind='nearest', bounds_error=False, fill_value=(los['T'][ilost][0], los['T'][ilost][-1]))
                            Firescene.Temp[:,iij,iik] = f(xs)[::-1]
                            
                            f = interpolate.interp1d(xlos,los.CD[ilost], kind='nearest', bounds_error=False, fill_value=(los['CD'][ilost][0], los['CD'][ilost][-1]))
                            Firescene.xCO2[:,iij,iik] = f(xs)[::-1]

                            f = interpolate.interp1d(xlos,los.CM[ilost], kind='nearest', bounds_error=False, fill_value=(los['CM'][ilost][0], los['CM'][ilost][-1]))
                            Firescene.xCO[:,iij,iik]  = f(xs)[::-1]
                        
                            f = interpolate.interp1d(xlos,los.WV[ilost], kind='nearest', bounds_error=False, fill_value=(los['WV'][ilost][0], los['WV'][ilost][-1]))
                            Firescene.xH2O[:,iij,iik] = f(xs)[::-1] 

                            f = interpolate.interp1d(xlos,los.ST[ilost], kind='nearest', bounds_error=False, fill_value=(los['ST'][ilost][0], los['ST'][ilost][-1]))
                            Firescene.fv[:,iij,iik]   = f(xs)[::-1]

                        '''
                        fig = plt.figure(figsize=(12,6))
                        ax = plt.subplot(121)
                        ax.plot(xs, Firescene.Temp[:,iij,iik])
                        ax = plt.subplot(122)
                        ax.plot(xs, Firescene.fv[:,iij,iik])
                        ax.set_title('time={:.2f}'.format(time_in))
                        fig.savefig('prof_t{:04d}.png'.format(int(time_in*100)))
                        plt.close(fig)

                        #this is to correct for the interplation at the center
                        Firescene.Temp[200,200,iik] = Firescene.Temp[201,200,iik]
                        Firescene.xCO2[200,200,iik] = Firescene.xCO2[201,200,iik]
                        Firescene.xCO[200,200,iik] = Firescene.xCO[201,200,iik]
                        Firescene.xH2O[200,200,iik] = Firescene.xH2O[201,200,iik]
                        Firescene.fv[200,200,iik] = Firescene.fv[201,200,iik]

                        Firescene.Temp = 0.0
                        Firescene.xCO2 = 0.0
                        Firescene.xCO  = 0.0
                        Firescene.xH2O = 0.0
                        Firescene.fv   = 0.0

                        #set line with data extracted from bordar paper
                        df = pandas.read_csv('./KERO/Bordar_fv.csv', header=None) 
                        f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
                        Firescene.fv[np.where(mask_ftir==1)] = f(xs) 
                        
                        df = pandas.read_csv('./KERO/Bordar_temp.csv', header=None) 
                        f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
                        Firescene.Temp[np.where(mask_ftir==1)] = f(xs) + 273.14
                        
                        df = pandas.read_csv('./KERO/Bordar_xCO.csv', header=None) 
                        f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
                        Firescene.xCO[np.where(mask_ftir==1)] = f(xs) 

                        df = pandas.read_csv('./KERO/Bordar_xCO2.csv', header=None) 
                        f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
                        Firescene.xCO2[np.where(mask_ftir==1)] = f(xs) 

                        df = pandas.read_csv('./KERO/Bordar_xH2O.csv', header=None) 
                        f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[1]), bounds_error=False) 
                        Firescene.xH2O[np.where(mask_ftir==1)] = f(xs) 
                        '''

                        #Firescene.Temp *= 1.2

                    

                    if False: #FireName == 'fdsExample_multiproc':
                        mask_ftir = np.zeros_like(Firescene.Temp)
                        iij = np.abs(ys-0.01).argmin()
                        iik = np.abs(zs-0.08).argmin()
                        print('fds_poolFire_kero')
                        print(iij, iik)
                        print(ys[iij], zs[iik])
                        print(ys[iij+1], zs[iik+1])
                        mask_ftir[:,iij,iik] = 1
                        Firescene.Temp[np.where(mask_ftir!=1)] = 0.0
                        Firescene.Temp_grd = 0.0


                    key_temp_veg = 'Temp_veg'
                    if 'lux_vegModel' in inputConfig.params_DART.keys():
                        if inputConfig.params_DART['lux_vegModel'] == 'turbid': key_temp_veg = 'Temp_veg2'

                    specsSimu = 0
                    if ('onlyGas' in inputConfig.params_model.keys()):
                        if inputConfig.params_model['onlyGas']:
                            print ('##########  Keep only GAS from FDS FIELD   ############')
                            #Firescene.fv = 0
                            Firescene.Temp_grd = 0
                            if inputConfig.params_DART['lux_vegModel'] == 'fluid':
                                Firescene[key_temp_veg] = 0
                            elif inputConfig.params_DART['lux_vegModel'] == 'turbid':
                                Firescene.MassDry = 0
                                Firescene.MassChar = 0
                            specsSimu += 1 
                    if ('onlyGrd' in inputConfig.params_model.keys()):
                        if inputConfig.params_model['onlyGrd']:
                            print ('##########  Keep only ground from FDS FIELD   ############')
                            print ('Temp_grd min={:} max={:}'.format(Firescene.Temp_grd.min(), Firescene.Temp_grd.max()))
                            Firescene.fv = 0
                            if inputConfig.params_DART['lux_vegModel'] == 'fluid':
                                Firescene[key_temp_veg] = 0
                            elif inputConfig.params_DART['lux_vegModel'] == 'turbid':
                                Firescene.MassDry = 0
                                Firescene.MassChar = 0
                            inputConfig.params_model['removeGas'] = True
                            Firescene.xCO = 0
                            Firescene.xH2O = 0
                            Firescene.xCO2 = 0
                            Firescene.Temp[:,:,:] = 0.
                            specsSimu += 1 
                   
                    

                    if ('onlyVeg' in inputConfig.params_model.keys()):
                        if inputConfig.params_model['onlyVeg']:
                            print ('##########  Keep only Vegetation from FDS FIELD   ############')
                            
                            #Firescene.Temp[:,:,:-1] = 0.

                            Firescene.fv = 0
                            #Firescene.Temp_grd = 0
                            #Firescene.Temp_veg[np.where(Firescene.Temp_veg<500)] = 0
                            inputConfig.params_model['removeGas'] = True
                            Firescene.xCO = 0
                            Firescene.xH2O = 0
                            Firescene.xCO2 = 0
                            specsSimu += 1 

                    if ('onlySoot' in inputConfig.params_model.keys()):
                        if inputConfig.params_model['onlySoot']:
                            print ('##########  Keep only Soot from FDS FIELD   ############')
                            #Firescene.Temp_grd = 0
                            if inputConfig.params_DART['lux_vegModel'] == 'fluid':
                                Firescene[key_temp_veg] = 0
                            elif inputConfig.params_DART['lux_vegModel'] == 'turbid':
                                Firescene.MassDry = 0
                                Firescene.MassChar = 0
                            inputConfig.params_model['removeGas'] = True
                            Firescene.xCO = 0
                            Firescene.xH2O = 0
                            Firescene.xCO2 = 0
                            specsSimu += 1 

                    if specsSimu > 1: 
                        print('bad choice of only flag')
                        print('stop here')
                        sys.exit()


                    if (time_in <= -1) :
                        print ('- REMOVE GAS and soot from FDS FIELD' )
                        print ('- RESET ALL TEMP TO BACKGROUND TEMPERATURE ')
                        Firescene.CO = 0
                        Firescene.H2O = 0
                        Firescene.CO2 = 0
                        Firescene.fv = 0
                        try:
                            temp_bckgrd  = Firescene.Temp[np.where(Firescene.Temp>274)][0]
                        except: 
                            temp_bckgrd = np.unique(Firescene.Temp)[0]
                        idx_ = np.where(Firescene.Temp >=temp_bckgrd)
                        Firescene.Temp[idx_] = temp_bckgrd 
                        Firescene.Temp_veg = temp_bckgrd 
                        Firescene.Temp_veg2 = temp_bckgrd 
                        print ('- BACKGROUND TEMPERATURE = {:.3f}'.format(temp_bckgrd))


                    if (time_in <= -2) :
                        Firescene.Temp_grd = temp_bckgrd
                        print ('- TEMPERATURE to ZEROS')
                        print ('- TEMPERATURE VEG to ZEROS')
                        # remove the vegetation 
                        Firescene.Temp_veg = 0 
                        Firescene.kappa_veg = 0
                        Firescene.Temp     = 0 
  
                    if (time_in == -2) :
                        idx_ = np.where( diag_res_cte.plotMask == 2)   
                        Firescene.Temp_grd[idx_] = 750
                        

        if Firescene is None: #not been in the if above
            
            #get wind atm and wind for fs3d
            #if flag_removeFlame: 
            #    time_2dfs = timeSeries.time[0]
            #else:
            time_2dfs = time_in
            fireScene2D, atmScene, wind_speed = get_input4FireScene3D(time_2dfs, inputConfig, dir_fireScene2d, diag_res_cte,                               \
                                                                      ff_flow, mean_wind, flag_get_atmos=flag_get_atmos )
            
            fuelMask, fuelMap = fuel.create_mask_map(flag_model_obs, inputConfig, z_mesh, diag_res_cte, flag_plot=inputConfig.params_2DFS['flag_plot_2dfs_diag'])

            xs,ys,zs,Firescene = fS3D.FireScene3D(FireName, inputConfig, time_in, fireScene2D, atmScene,  \
                                                           ff_flow, wind_speed, fuelMask, fuelMap,                    \
                                                           diag_res_cte,z_mesh,                                       \
                                                           [dx_diag_res,dy_diag_res,dz_diag_res],   \
                                                           inputConfig.params_3DFS['T_ambient'] + 273.15,             \
                                                           flag_write_netcdf = flag_write_netcdf,                     \
                                                           flag_parallel=flag_parallel,                               \
                                                           flag_netcdf=inputConfig.params_3DFS['flag_netcdf'],        \
                                                           )

        #save wind and 3d scene
        #np.save(dir_3DFS+ '3DfS_t_{:04d}_{:02d}'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1] ) ,\
        #        [xs,ys,zs,wind_speed,Firescene] )
        myPickle.compress(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.pickle'.format( *np.array(math.modf(round(time_in,2))*np.array([100,1]),dtype=int)[::-1] ), [xs,ys,zs,wind_speed,Firescene])
        #with open(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.pickle'.format( *np.array(math.modf(round(time_in,2))*np.array([100,1]),dtype=int)[::-1] ), 'wb') as outfile:
        #    pickle.dump([xs,ys,zs,wind_speed,Firescene], outfile, pickle.HIGHEST_PROTOCOL)
   


    else:
        try:
            #with open(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.pickle'.format( *np.array(math.modf(round(time_in,2))*np.array([100,1]),dtype=int)[::-1] ), 'rb') as infile:
            #    xs,ys,zs,wind_speed,Firescene = pickle.load(infile)
            xs,ys,zs,wind_speed,Firescene = myPickle.decompress(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.pickle.pbz2'.format( *np.array(math.modf(round(time_in,2))*np.array([100,1]),dtype=int)[::-1] ))
        except:
            xs,ys,zs,wind_speed,Firescene = np.load(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.npy'.                                                        \
                                                              format( *np.array(math.modf(round(time_in,2))*np.array([100,1]),dtype=int)[::-1] ),\
                                                    allow_pickle=True, encoding='latin1')

    return time_in, xs,ys,zs,Firescene


#####################################################################
def test_isotropie(inputConfig,FireName,dir_fireScene2d,timeSeries,ff_flow, mean_wind, \
                   diag_res_cte, dx_diag_res,dy_diag_res,dz_diag_res, z_mesh,                       \
                   cameraInfo_sensitivity,                                             \
                   flag_3DfireScene,flag_write_netcdf,flag_parallel):
    
    '''
    run DART simulation with all plot at 100K above ambient
    '''

    time_dummy_foregrd = -2
    time_dummy_backgrd = -3 
    flag_test_geo = True
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 
    flag_RTE_model     = inputConfig.params_run['flag_RTE_model']
    flag_run_RTE_model = inputConfig.params_run['flag_run_RTE_model']

    if not flag_run_RTE_model:
        return time_dummy_foregrd, time_dummy_backgrd

    #run simulation with 750 K on grd only 
    #--------------------------------
    center = diag_res_cte.grid_e.mean()+dx_diag_res/2, diag_res_cte.grid_n.mean()+dy_diag_res/2
    idx_ = np.where( (np.abs(diag_res_cte.grid_e-center[0])<=0.25) & (np.abs(diag_res_cte.grid_n-center[1])<=0.25) ) 
    diag_res_cte.plotMask = 0
    diag_res_cte.plotMask[idx_] = 2

    
    #define fire scene, remove only flame now
    time_dummy = time_dummy_foregrd
    time_dummy, xs,ys,zs,Firescene = generate_3DFirescene(time_dummy,timeSeries, mean_wind, ff_flow, inputConfig, dir_fireScene2d, dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh, \
                                              flag_3DfireScene, flag_write_netcdf, flag_parallel, flag_get_atmos=False)
    flag_write_netcdf = 'append'

    #add 100K on the plot area
    #idx = np.where(diag_res_cte.plotMask ==2 )
    #tmp = np.zeros(diag_res_cte.shape) 
    #tmp[idx] = 750.
    #Firescene.Temp_grd = 0.1
    #Firescene.Temp_grd[:,:,0] = tmp

    if flag_RTE_model == 'DART':
        flag2run = 'all' 
        if inputConfig.params_DART['useDAO']: flag2run = 'onlyDart'

        if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_foregrd,2))[0])):
            print('')
            print('>>>>>>>>>>>>')
            print('BB')
            print('>>>>>>>>>>>>')
            cameraInfo = cameraInfo_sensitivity
            fS3D.dump_dart_xml(inputConfig,time_dummy_foregrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene, \
                               inputConfig.params_3DFS['T_ambient']+273.15,cameraInfo,flag_parallel, flag_set_up_box4_RadFlux=False, flag_test_geo=flag_test_geo                       )
            rteModel.run_dart(inputConfig,root_postproc,FireName,time_requested=round(time_dummy_foregrd,2),flag_test_geo=flag_test_geo, flag2run=flag2run)
        
        if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_foregrd,2), getFRP=True)[0])):
            print('')
            print('>>>>>>>>>>>>')
            print('BB box')
            print('>>>>>>>>>>>>')
            #plus run the simulation with the box
            fS3D.dump_dart_xml(inputConfig,time_dummy_foregrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene, \
                               inputConfig.params_3DFS['T_ambient']+273.15,None, flag_parallel, flag_set_up_box4_RadFlux=True,flag_test_geo=flag_test_geo)
            rteModel.run_dart(inputConfig,root_postproc,                                                                                   \
                              FireName,time_requested=round(time_dummy_foregrd,2),flag_set_up_box4_RadFlux=True,flag_test_geo=flag_test_geo, flag2run=flag2run)
    
    elif flag_RTE_model == 'SRTE39':
        print('not set up yet')
        pdb.set_trace()
    
    else:
        print('missing RTE model flag')
        pdb.set_trace()

    #run background simulation scene 
    #--------------------------------
    #define the background fire scene
    time_dummy = time_dummy_backgrd
    time_dummy, xs,ys,zs,Firescene = generate_3DFirescene(time_dummy,timeSeries, mean_wind, ff_flow, inputConfig, dir_fireScene2d, dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh, \
                                              flag_3DfireScene, flag_write_netcdf, flag_parallel, flag_get_atmos=False)
    flag_write_netcdf = 'append'
    
    #remove ground
    #idx = np.where(diag_res_cte.plotMask ==2 )
    #tmp = np.zeros(diag_res_cte.shape) + 0.1
    #Firescene.Temp_grd = 0.1
    #Firescene.Temp_grd[:,:,0] = tmp

    #run DART 
    #--
    if flag_RTE_model == 'DART':
        
        flag2run = 'all' 
        if inputConfig.params_DART['useDAO']: flag2run = 'onlyDart'
        
        if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_backgrd,2))[0])):
            print('')
            print('>>>>>>>>>>>>')
            print('BB background')
            print('>>>>>>>>>>>>')
            cameraInfo = cameraInfo_sensitivity
            fS3D.dump_dart_xml(inputConfig,time_dummy_backgrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene,\
                               inputConfig.params_3DFS['T_ambient']+273.15, cameraInfo, flag_parallel, flag_test_geo=flag_test_geo)

            #call DART            
            rteModel.run_dart(inputConfig,root_postproc,FireName,time_requested=round(time_dummy_backgrd,2),flag_test_geo=flag_test_geo, flag2run=flag2run)

        if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_backgrd,2), getFRP=True)[0])):
            print('')
            print('>>>>>>>>>>>>')
            print('BB background box')
            print('>>>>>>>>>>>>')
            #plus run the simulation with the box
            fS3D.dump_dart_xml(inputConfig,time_dummy_backgrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene,\
                               inputConfig.params_3DFS['T_ambient']+273.15,None,flag_parallel,flag_set_up_box4_RadFlux=True,flag_test_geo=flag_test_geo)
            #call DART            
            rteModel.run_dart(inputConfig,root_postproc,FireName,time_requested=round(time_dummy_backgrd,2),flag_set_up_box4_RadFlux=True,\
                              flag_test_geo=flag_test_geo, flag2run=flag2run)
    
    elif flag_RTE_model == 'SRTE39':
        print('not set up yet')
        pdb.set_trace()
    
    else:
        print('missing RTE model flag')
        pdb.set_trace()


    return time_dummy_foregrd, time_dummy_backgrd

##############################
def existing_camera_loc(cameraInfo_4modelConf, ii):
    
    idx = np.where(
            ( cameraInfo_4modelConf.x == cameraInfo_4modelConf.x[ii] ) &
            ( cameraInfo_4modelConf.y == cameraInfo_4modelConf.y[ii] ) &
            ( cameraInfo_4modelConf.z == cameraInfo_4modelConf.z[ii] ) &
            ( cameraInfo_4modelConf.phi == cameraInfo_4modelConf.phi[ii] ) &
            ( cameraInfo_4modelConf.theta == cameraInfo_4modelConf.theta[ii] ) &
            ( cameraInfo_4modelConf.rot_intr == cameraInfo_4modelConf.rot_intr[ii] ) &
            ( cameraInfo_4modelConf.sizeX == cameraInfo_4modelConf.sizeX[ii] ) &
            ( cameraInfo_4modelConf.sizeY == cameraInfo_4modelConf.sizeY[ii] ) &
            ( cameraInfo_4modelConf.type == cameraInfo_4modelConf.type[ii] ) &
            ( cameraInfo_4modelConf.imgHeight == cameraInfo_4modelConf.imgHeight[ii] ) &
            ( cameraInfo_4modelConf.imgWidth == cameraInfo_4modelConf.imgWidth[ii] ) &
            ( cameraInfo_4modelConf.focal == cameraInfo_4modelConf.focal[ii] ) &
            ( cameraInfo_4modelConf.fov == cameraInfo_4modelConf.fov[ii] ) &
            ( cameraInfo_4modelConf.nx == cameraInfo_4modelConf.nx[ii] ) &
            ( cameraInfo_4modelConf.ny == cameraInfo_4modelConf.ny[ii] ) &
            ( cameraInfo_4modelConf.fishEyeNbrPix == cameraInfo_4modelConf.fishEyeNbrPix[ii] ) &
            ( cameraInfo_4modelConf.fishEyeZenithMax == cameraInfo_4modelConf.fishEyeZenithMax[ii] ) &
            ( cameraInfo_4modelConf.fishEyeZenithMin == cameraInfo_4modelConf.fishEyeZenithMin[ii] ) &
            ( cameraInfo_4modelConf.fishEyeradius == cameraInfo_4modelConf.fishEyeradius[ii] ) &
            ( cameraInfo_4modelConf.fishEyeTheta == cameraInfo_4modelConf.fishEyeTheta[ii] ) 
            )

    tmp = idx[0][np.where(idx[0]!=ii)] 
    if len(tmp)>0: 
        return tmp[0]
    else:
        return -999

##############################
def runFireScene(inputConfig, FireName, flag_parallel, flag_restart):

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
    image_outDir  = root_postproc + 'DART_image{:s}/'.format(DARTimageflag)

    if ('onlyGas' in inputConfig.params_model.keys()):
        if inputConfig.params_model['onlyGas']:
            image_outDir =  image_outDir.replace('_image/','_image_onlyGas/')

    if ('onlyGrd' in inputConfig.params_model.keys()):
        if inputConfig.params_model['onlyGrd']:
            image_outDir =  image_outDir.replace('_image/','_image_onlyGrd/')
    
    if ('onlyVeg' in inputConfig.params_model.keys()):
        if inputConfig.params_model['onlyVeg']:
            image_outDir =  image_outDir.replace('_image/','_image_onlyVeg/')

    if ('onlySoot' in inputConfig.params_model.keys()):
        if inputConfig.params_model['onlySoot']:
            image_outDir =  image_outDir.replace('_image/','_image_onlySoot/')

    flag_process_vis_image   =  inputConfig.params_run['flag_process_vis_image']
    flag_cornerFire_tracker  =  inputConfig.params_run['flag_cornerFire_tracker']
    flag_2DfireScene         =  inputConfig.params_run['flag_2DfireScene']   # this controls also loading output from model like FDS
    flag_AtmScene         =  inputConfig.params_run['flag_AtmScene']   # this controls also loading output from model like FDS
    flag_3DfireScene         =  inputConfig.params_run['flag_3DfireScene']
    flag_RTE_model           =  inputConfig.params_run['flag_RTE_model']
    flag_run_RTE_model       =  inputConfig.params_run['flag_run_RTE_model']
    flag_process_DART_output =  inputConfig.params_run['flag_process_DART_output']
    flag_plot_DART_output    =  inputConfig.params_run['flag_plot_DART_output']
    
    global dir_3DFS
    dir_3DFS      = root_postproc + inputConfig.params_3DFS['dir_output']

    #clean DART image dir if necessary
    OneIma_outDir =  image_outDir + 'OneImage/'
    if os.path.isdir(OneIma_outDir) & flag_process_DART_output & (not inputConfig.params_DART['flag_run_sensitivity']):
        shutil.rmtree(OneIma_outDir)
    ensure_dir(OneIma_outDir)

    if inputConfig.params_DART['flag_run_sensitivity'] & (not(inputConfig.params_sensAna['flag_test_isotropie_on_homogene_plot'])): 
        SensAna_outDir_image =  image_outDir + 'SensImage/'
        SensAna_outDir_data  =  image_outDir + 'SensData/'
        if flag_process_DART_output:
            if os.path.isdir(SensAna_outDir_image) : shutil.rmtree(SensAna_outDir_image)
            if os.path.isdir(SensAna_outDir_data ) & (not(flag_restart)) : shutil.rmtree(SensAna_outDir_data)
        if flag_plot_DART_output: 
            if os.path.isdir(SensAna_outDir_image) : shutil.rmtree(SensAna_outDir_image)

        ensure_dir(SensAna_outDir_image)
        ensure_dir(SensAna_outDir_data)
    elif inputConfig.params_sensAna['flag_test_isotropie_on_homogene_plot']:
        SensAna_outDir_image_test =  image_outDir + 'SensImage_Test/'
        if os.path.isdir(SensAna_outDir_image_test) : shutil.rmtree(SensAna_outDir_image_test)

    global flag_model_obs
    flag_model_obs = 'Obs'
    if inputConfig.params_2DFS['dataInputType'] == 'model':
        flag_model_obs = 'Model'
   

    #load ignition time
    ###################
    if flag_model_obs == 'Obs':
        file_ignition_time = root_data + 'ignition_time.dat'
        f = open(file_ignition_time,'r')
        lines = f.readlines()
        ignitionTime = datetime.datetime.strptime( inputConfig.params_2DFS['fire_date'] +'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
        endTime      = datetime.datetime.strptime( inputConfig.params_2DFS['fire_date'] +'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")


    if inputConfig.params_model['Atm_model_name'] == 'FDS': 
        fds_nml = f90nml.read(inputConfig.params_model['input_dir']+inputConfig.params_model['input_fds_config_file'])
        try:
            inputConfig.params_3DFS['Chi_r'] = fds_nml['COMB']['RADIATIVE_FRACTION']
        except:
            inputConfig.params_3DFS['Chi_r'] = 0.35 



    # generate 2D fire scene from MIR camera imageries
    ###############################################
    #clean
    print('********* no cleaning 2D product************')
    if False: #not(flag_restart):
        if (flag_2DfireScene) & (os.path.isdir(inputConfig.params_model['output_dir'] + 'FromModels/')): 
            shutil.rmtree(inputConfig.params_model['output_dir'] + 'FromModels/')
        if (flag_2DfireScene) & (os.path.isdir(inputConfig.params_model['output_dir'] + 'outputFile/')):
            
            if (os.path.isdir(inputConfig.params_model['output_dir'] + 'outputFile/FRP_fuelBed/')): 
                    shutil.rmtree(inputConfig.params_model['output_dir'] + 'outputFile/FRP_fuelBed/')
            if (os.path.isdir(inputConfig.params_model['output_dir'] + 'outputFile/FRP_pict/')): 
                shutil.rmtree(inputConfig.params_model['output_dir'] + 'outputFile/FRP_pict/')
            if (os.path.isdir(inputConfig.params_model['output_dir'] + 'outputFile/Netcdf/')): 
                shutil.rmtree(inputConfig.params_model['output_dir'] + 'outputFile/Netcdf/')
            for file_ in glob.glob(inputConfig.params_model['output_dir'] + 'outputFile/*.dat'):
                os.remove(file_)
            for file_ in glob.glob(inputConfig.params_model['output_dir'] + 'outputFile/*.log'):
                os.remove(file_)
        if (flag_3DfireScene) & (os.path.isdir(inputConfig.params_model['output_dir'] + dir_3DFS)): 
            shutil.rmtree(inputConfig.params_model['output_dir'] + dir_3DFS)

    if flag_model_obs == 'Obs':
        dir_fireScene2d = root_postproc + 'FromObs/'
        if (flag_2DfireScene) | (not(os.path.isfile(dir_fireScene2d+'timeSeries.npy'))):
            dir_fireScene2d = fS2D.FireScene2D(FireName,inputConfig, flag_restart, flag_parallel = flag_parallel, flag_clean_all=False)
        
        if 'params_model' in list(inputConfig.__dict__.keys()):
            if flag_AtmScene:
                diag_res_cte = np.load(dir_fireScene2d+'/'+inputConfig.params_2DFS['fire_name']+'_workArray_diag_res_cte.npy')
                diag_res_cte = diag_res_cte.view(np.recarray)
                #if inputConfig.params_3DFS['scaling_ratio_3Dfs'] >  1:  
                #    dx_diag_res, dy_diag_res =  dx_diag_res/inputConfig.params_3DFS['scaling_ratio_3Dfs'], dy_diag_res/inputConfig.params_3DFS['scaling_ratio_3Dfs']
                mesoNH.process_modelOutput(inputConfig, flag_plot=False, flag_returnOnlyAtm=True, diag_grid = diag_res_cte)
             



    else: #we deal with model output
        if flag_2DfireScene:
                
            #print 'load model scene is commented, stop now'
            #sys.exit()
            if inputConfig.params_model['Atm_model_name'] == 'MesoNH':
                dir_fireScene2d = mesoNH.process_modelOutput(inputConfig, flag_plot=False, flag_returnOnlyAtm=False)
            elif inputConfig.params_model['Atm_model_name'] == 'FDS':

                dir_fireScene2d = FDS.process_modelOutput(inputConfig, FireName, flag_plot=True, flag_parallel=flag_parallel)
            else:
                print('missing model name')
                pdb.set_trace()
        
        else:
            dir_fireScene2d = inputConfig.params_model['output_dir'] + 'FromModels/'


    #load time line of the 2D fire Scene.
    #####################################   
    if not os.path.isfile(dir_fireScene2d+'timeSeries.npy'): 
        print('The 2D Fire Scene directory is missing some file, stop here')
        pdb.set_trace()
    timeSeries = np.load(dir_fireScene2d+'timeSeries.npy')
    timeSeries = timeSeries.view(np.recarray)
   

    #load wind measure
    ##################
    if inputConfig.params_3DFS['wind_files'] is not None: 
        wind_file = []
        for file_ in inputConfig.params_3DFS['wind_files']:
            wind_file.append( root_data +\
                              inputConfig.params_3DFS['dir_wind_measure'] + file_ )
        
        wind_var = inputConfig.params_3DFS['wind_var']
        wind_data = wind.read_2Dsonic(wind_file, wind_var, ignitionTime, timeSeries.time)
         
        nbre_measure = len(wind_file)
        mean_wind = np.zeros(len(wind_data),dtype=np.dtype([('time',float),('u',float),('v',float),('direction',float),('speed',float)]))    
        mean_wind = mean_wind.view(np.recarray)
        mean_wind.time = wind_data.time
        for i_time in range(len(wind_data)):
            mean_wind.u[i_time] ,mean_wind.v[i_time] = [  1./nbre_measure * sum([ wind_data['u'+name_][i_time] for name_ in wind_var ]), \
                                                          1./nbre_measure * sum([ wind_data['v'+name_][i_time] for name_ in wind_var ])  ]
        mean_wind.speed, mean_wind.direction =  wind.transform2SpeedDirection(timeSeries.time,np.vstack((mean_wind.u,mean_wind.v)))
    
    elif inputConfig.params_3DFS['cte_wind'][0] != 'na':
        nbre_measure = timeSeries.shape[0]
        mean_wind = np.zeros(nbre_measure,dtype=np.dtype([('time',float),('u',float),('v',float),('direction',float),('speed',float)]))    
        mean_wind = mean_wind.view(np.recarray)

        mean_wind.time = timeSeries.time
        
        for i_wind in range(nbre_measure):
            mean_wind.u[i_wind] = inputConfig.params_3DFS['cte_wind'][0]
            mean_wind.v[i_wind] = inputConfig.params_3DFS['cte_wind'][1]
            
            mean_wind.u[i_wind] = mean_wind.u[i_wind]
            mean_wind.v[i_wind] = mean_wind.v[i_wind]
        mean_wind.speed, mean_wind.direction =  wind.transform2SpeedDirection(timeSeries.time,np.vstack((mean_wind.u,mean_wind.v)))
    
    else:
        mean_wind = None


    #load array for the temporal loop 
    #################################
    diag_res_cte = np.load(dir_fireScene2d+'/'+inputConfig.params_2DFS['fire_name']+'_workArray_diag_res_cte.npy')
    diag_res_cte = diag_res_cte.view(np.recarray)
    dx_diag_res, dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]
   
    #high_res_cte = np.load(root_postproc+inputConfig.params_2DFS['dir_MIR']+'/'+inputConfig.params_2DFS['fire_name']+'_workArray_high_res_cte.npy')
    #high_res_cte = high_res_cte.view(np.recarray)
    #dx_high_res,dy_high_res = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]
    
    #load fi normal and fd map.
    ff_flow = np.load(dir_fireScene2d+'ff_flow.npy') 
    ff_flow = ff_flow.view(np.recarray)
  
    #resample 2D firescene for each field if asked
    ##############################################
    if inputConfig.params_3DFS['scaling_ratio_3Dfs'] >  1:
        fields_diag                    = ['plotMask', 'residenceTime', 'arrivalTime']
        type_fields_diag                = [np.float] * len(fields_diag)
        flag_interpolation_fields_diag = ['max','max','max']

        fields_ff_flow                    = ['normal_x',  'normal_y', 'ros',    'fi',          'flameDepth']
        type_fields_ff_flow                = [np.float] * len(fields_ff_flow)
        flag_interpolation_fields_ff_flow = ['average',   'average',  'average','conservative','max'       ]

        nx_diag_ = int( old_div((old_div(diag_res_cte.grid_e.shape[0],inputConfig.params_3DFS['scaling_ratio_3Dfs'])), 2) * 2 + 1)
        ny_diag_ = int( old_div((old_div(diag_res_cte.grid_e.shape[1],inputConfig.params_3DFS['scaling_ratio_3Dfs'])), 2) * 2 + 1) 

        x_diag_ = np.linspace(diag_res_cte.grid_e.min(), diag_res_cte.grid_e.max()+dx_diag_res , nx_diag_ )
        y_diag_ = np.linspace(diag_res_cte.grid_n.min(), diag_res_cte.grid_n.max()+dy_diag_res , ny_diag_ )

        nx_diag = nx_diag_ - 1; ny_diag = ny_diag_ - 1
        
        x_diag = x_diag_[:-1]
        y_diag = y_diag_[:-1]
        dx_diag = np.round(x_diag[1]-x_diag[0], 2)
        dy_diag = np.round(y_diag[1]-y_diag[0], 2)
        x_diag = x_diag[0] + dx_diag*np.arange(x_diag.shape[0]) # round resolution to 2 digit
        y_diag = y_diag[0] + dy_diag*np.arange(y_diag.shape[0])
        
        xv, yv = np.meshgrid(x_diag, y_diag)
    
        #init array
        type_fieds_all = [('grid_e',float),('grid_n',float)]+[(field,type_field) for field,type_field in zip(fields_diag,type_fields_diag)]
        diag_res_cte_new  = np.zeros([nx_diag, ny_diag], dtype=np.dtype(type_fieds_all) )
        diag_res_cte_new = diag_res_cte_new.view(np.recarray) 

        type_fieds_all = [(field,type_field) for field,type_field in zip(fields_ff_flow,type_fields_ff_flow)]
        ff_flow_new  = np.zeros([nx_diag, ny_diag], dtype=np.dtype(type_fieds_all)      )
        ff_flow_new = ff_flow_new.view(np.recarray) 

        # and fill them up
        diag_res_cte_new.grid_e, diag_res_cte_new.grid_n  = xv.T, yv.T
        
        for [field, flag_interpolation_field] in zip(fields_diag,flag_interpolation_fields_diag):
            if flag_interpolation_field == 'skip':
                continue
            diag_res_cte_new[field] = fS2D.downgrade_resolution_4nadir(diag_res_cte[field], diag_res_cte_new , flag_interpolation=flag_interpolation_field )

        for [field, flag_interpolation_field] in zip(fields_ff_flow,flag_interpolation_fields_ff_flow):
            if flag_interpolation_field == 'skip':
                continue
            ff_flow_new[field] = fS2D.downgrade_resolution_4nadir(ff_flow[field], diag_res_cte_new , flag_interpolation=flag_interpolation_field )

        #update array
        diag_res_cte = diag_res_cte_new
        ff_flow      = ff_flow_new 
        dx_diag_res,dy_diag_res = np.round(diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0],2), np.round(diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0],2)

    elif inputConfig.params_3DFS['scaling_ratio_3Dfs'] < 1:
        print("this is not an option, params_3DFS['scaling_ratio_3Dfs'] need to be >= 1 currently =", params_3DFS['scaling_ratio_3Dfs'])
        pdb.set_trace() 


    if inputConfig.params_run['flag_only_Georef']:
        print('')
        print('=============================')
        print('finshed here, only did georef')
        sys.exit()


    #create vertical mesh for fireScene3D
    #####################################
    time_tmp = timeSeries.time[0]
    flag_atmScene_present = os.path.isfile(dir_fireScene2d + 'atmScene_' + inputConfig.params_2DFS['fire_name']                                    \
                                                           + '_t_{:04d}_{:02d}.pbz2'.format(*np.array(math.modf(round(time_tmp,2))*np.array([100,1]),\
                                                                                           dtype=int)[::-1] )                                    ) 
    flag_fdsScene_present = os.path.isfile(dir_fireScene2d + 'FDSScene_' + inputConfig.params_2DFS['fire_name']                                    \
                                                           + '_t_{:04d}_{:02d}.npy'.format(*np.array(math.modf(round(time_tmp,2))*np.array([100,1]),\
                                                                                           dtype=int)[::-1] )                                    )
    dz_diag_res = -999.
    if inputConfig.params_3DFS['dz'] < 0: 

        if flag_fdsScene_present:
            tmp = np.load(dir_fireScene2d+'FDSScene_mesh.npz', allow_pickle=True)
            grid_e_fds, grid_n_fds, z_mesh = tmp['grid_e'], tmp['grid_n'], tmp['zg_b']
            dz_diag_res = z_mesh[1]-z_mesh[0]

        elif flag_atmScene_present:
            #time_out, atmScene = np.load(dir_fireScene2d + 'atmScene_' + inputConfig.params_2DFS['fire_name'] + '_t_{:04d}_{:02d}.npy'.                            \
            #                                                                                                      format(*np.array(                                \
            #                                                                                                                       math.modf(round(time_tmp,2))    \
            #                                                                                                                       *np.array([100,1]),dtype=int    \
            #                                                                                                                       )[::-1]),allow_pickle=True      )
            time_out, atmScene = myPickle.decompress(dir_fireScene2d + 'atmScene_' + inputConfig.params_2DFS['fire_name'] + '_t_{:04d}_{:02d}.npy'.                            \
                                                                                                                  format(*np.array(                                \
                                                                                                                                   math.modf(round(time_tmp,2))    \
                                                                                                                                   *np.array([100,1]),dtype=int    \
                                                                                                                                   )[::-1]))

            z_mesh = atmScene.zc[0,0,:]
            dz_diag_res = z_mesh[1]-z_mesh[0]
            
            print('z_mesh = ' ,  z_mesh)
            print('dz_diag_res = ', dz_diag_res)
            print('check vertical mesh here, it should be starting at 0. I remove inputConfig.params_3DFS["dz"]/2')
            print(' in z_mesh = atmScene.zc[0,0,:] - inputConfig.params_3DFS["dz"]/2') 
            print(' and I think it should be homogenous') 
            pdb.set_trace()

        Lz =  (z_mesh[-1] - z_mesh[0]) + dz_diag_res

    else:
        print('use vertical grid size set in config file, dz = {:}'.format(inputConfig.params_3DFS['dz']))
        dz_diag_res = inputConfig.params_3DFS['dz']
        if flag_fdsScene_present:
            tmp = np.load(dir_fireScene2d+'FDSScene_mesh.npz', allow_pickle=True)
            grid_e_fds, grid_n_fds, z_mesh = tmp['grid_e'], tmp['grid_n'], tmp['zg_b']
            Lz = (z_mesh[-1]-z_mesh[0])+  (z_mesh[1]-z_mesh[0]) # assume homogeneous vertical mesh 
        else:
            Lz = inputConfig.params_3DFS['Lz']
        
        z_mesh = np.arange(0, Lz, dz_diag_res)

    Lx = diag_res_cte.grid_e.max()-diag_res_cte.grid_e.min()+dx_diag_res 
    Ly = diag_res_cte.grid_n.max()-diag_res_cte.grid_n.min()+dy_diag_res 
    
    print('Domain dimension:') 
    print('      Lx=', Lx, ' dx =', dx_diag_res, ' nx=',diag_res_cte.grid_e.shape[0] )
    print('      Ly=', Ly, ' dy =', dy_diag_res, ' ny=',diag_res_cte.grid_e.shape[1])
    print('      Lz=', Lz, ' dz =', dz_diag_res, ' ny=',z_mesh.shape[0])
    print('')
    print('Domain origin:') 
    print('      x0=', diag_res_cte.grid_e[0,0] )
    print('      y0=', diag_res_cte.grid_n[0,0] )
    print('      z0,1,2=', z_mesh[0:3] )
    print('')

    inputConfig.params_3DFS['Lx'] = Lx
    inputConfig.params_3DFS['Ly'] = Ly
    inputConfig.params_3DFS['Lz'] = Lz

    #grab info from FDS config if we use FDS scene
    if flag_fdsScene_present:
        fds_nml = f90nml.read(inputConfig.params_model['input_dir']+inputConfig.params_model['input_fds_config_file'])
        try:
            inputConfig.params_3DFS['T_ambient'] = fds_nml['MISC']['TMPA']
        except:
            inputConfig.params_3DFS['T_ambient'] = 20 


    if flag_3DfireScene:
        #create fuel mask and fuel map
        ##############################
        fuelMask, fuelMap = fuel.create_mask_map(flag_model_obs, inputConfig, z_mesh, diag_res_cte, flag_plot=inputConfig.params_2DFS['flag_plot_2dfs_diag'])


    #create time serie of fuel consumption
    # we ll think about that later, 
    # for now fuel consumption is evaluated in fireScene3D from a simple gaussian shape FRP integration using the residence time.


    #create dir

    ensure_dir(dir_3DFS)


    #load camera information 
    if flag_model_obs == 'Obs':
        #camera info is processed in load_good_mir_frame_selection
        camera_obs_info = np.load( root_postproc+inputConfig.params_2DFS['dir_MIR']+ 'Georef3_SH/mir_pose.npy')
        camera_obs_info = camera_obs_info.view(np.recarray)
       
        print('obs: assume agema550 with large view angle lens')
        camera_params_info = np.load('../data_static/CameraInfo/camera_params_info_'+\
                                     'AGEMA_va_40'+\
                                     '.npy', allow_pickle=True)[0]


    i_3Dframe = 0
    time_analysis = inputConfig.params_3DFS['time_analysis']
    if time_analysis[0] == 'all':
        time_analysis = np.round(timeSeries.time,0)
    flag_write_netcdf = 'init'
  
    
    ############################
    # initialiaze temporal loop.
    ############################
    # create array to save processed frp for sens of OneImage configuration
    # and run the background RT simulation if sens
    ratio_reso_sens = []
    time_dummy_bckgrd = -999
   

    if inputConfig.params_DART['flag_run_sensitivity']:
        Lyx = min([diag_res_cte.grid_e[-1,0]-diag_res_cte.grid_e[0,0] + dx_diag_res, 
                   diag_res_cte.grid_n[0,-1]-diag_res_cte.grid_n[0,0] + dx_diag_res]) 
        #Lyx = z_mesh.max() - dx_diag_res*.01
        nx_cam = int( int( np.round(Lyx/dx_diag_res +1,0) )/2) * 2
        for i in range(1,nx_cam+1):
            if (i!= 1) & (float(nx_cam)/i == float(old_div(nx_cam,i))):
                ratio_reso_sens.append(i)
        #and select only the closest to the selection of inputConfig
        ratio_reso_sens_all =  np.copy(ratio_reso_sens)
        ratio_reso_sens     = []
        for reso_wanted in inputConfig.params_sensAna['selection_reso_2_run']:
            idx = np.abs(0.5*(dx_diag_res+dy_diag_res)*ratio_reso_sens_all-reso_wanted).argmin()
            ratio_reso_sens.append( ratio_reso_sens_all[idx])
            ratio_reso_sens_all = np.delete(ratio_reso_sens_all, [idx], None)
            if len(ratio_reso_sens_all) == 0 : break 
        ratio_reso_sens = [1] + ratio_reso_sens
        nbre_reso = len(ratio_reso_sens) 
      
        mode_frpDerivation = ['Raw','Geo']

        cameraInfo_sensitivity = fS3D.camera_on_hemisphere(inputConfig,diag_res_cte,z_mesh)
        nbre_cam = len(cameraInfo_sensitivity)
        fields = [('time',float),('true',float)]
        item=(0,0)
        frp_pp = np.array([item]*len(time_analysis),dtype = np.dtype(fields))
        frp_pp = frp_pp.view(np.recarray)
        
        fields_cam = []
        for i_cam in range(nbre_cam):
            for reso in ratio_reso_sens: 
                for mode_ in mode_frpDerivation:
                    fields_cam.append( ('cam{:04d}_resolution{:03d}_mode{:s}'.format(i_cam,reso,mode_),float) )
        frp_pp_cam = np.zeros([len(time_analysis),2],dtype = np.dtype(fields_cam)) # 2 is for direct frp or georef frp
        frp_pp_cam = frp_pp_cam.view(np.recarray)
        
        #to test for frp distribution 
        #############################
        if inputConfig.params_sensAna['flag_test_isotropie_on_homogene_plot']:
            time_dummy_foregrd, time_dummy_backgrd =                                               \
                test_isotropie(inputConfig,FireName,dir_fireScene2d,timeSeries,ff_flow, mean_wind, \
                               diag_res_cte, dx_diag_res,dy_diag_res,dz_diag_res,z_mesh,                       \
                               cameraInfo_sensitivity,                                            \
                               flag_3DfireScene ,flag_write_netcdf,flag_parallel)
        
            result_sens, dummy = pp.process_dart_output(inputConfig, FireName, flag_model_obs, time_dummy_foregrd, \
                                                        root_postproc, diag_res_cte, z_mesh, image_outDir, ratio_reso_sens,\
                                                        flag_time_bckgrd=time_dummy_backgrd                        ) 

            print('stop here for test geometry configuration')
            sys.exit()
     

        #run background simulation scene  
        #############################
        if (inputConfig.params_sensAna['run_backgrd_simulation']) : 
           
            #define the background fire scene
            time_dummy = -1 #599.856 #MERDE
            time_dummy_bckgrd, xs,ys,zs,Firescene = generate_3DFirescene(time_dummy, timeSeries, mean_wind, ff_flow, inputConfig, dir_fireScene2d, dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh, \
                                                      flag_3DfireScene, flag_write_netcdf, flag_parallel, flag_get_atmos=False)
            flag_write_netcdf = 'append'

            #run SRTE 
            #--
            if flag_run_RTE_model & (flag_RTE_model == 'SRTE39'):
                rteModel.run_srte39()
                pdb.set_trace()

            #run DART 
            #--
            if flag_run_RTE_model & (flag_RTE_model == 'DART'):
                cameraInfo = cameraInfo_sensitivity
               
                flag2run = 'all' 
                if inputConfig.params_DART['useDAO']: flag2run = 'onlyDart'       
        
                if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_bckgrd,2))[0])):
                    print('')
                    print('>>>>>>>>>>>>')
                    print('{:s} background'.format(FireName))
                    print('>>>>>>>>>>>>')
                    fS3D.dump_dart_xml(inputConfig,time_dummy_bckgrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene,\
                                       inputConfig.params_3DFS['T_ambient']+273.15,cameraInfo, flag_parallel)
                    #call DART            
                    rteModel.run_dart(inputConfig,root_postproc,FireName,time_requested=round(time_dummy_bckgrd,2),flag2run=flag2run)
               
                if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_bckgrd,2), getFRP=True)[0])):
                    print('')
                    print('>>>>>>>>>>>>')
                    print('{:s} background box'.format(FireName))
                    print('>>>>>>>>>>>>')
                    #plus run the simulation with the box
                    fS3D.dump_dart_xml(inputConfig,time_dummy_bckgrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene,\
                                       inputConfig.params_3DFS['T_ambient']+273.15,None,flag_parallel, flag_set_up_box4_RadFlux=True)
                    #call DART            
                    rteModel.run_dart(inputConfig,root_postproc,FireName,time_requested=round(time_dummy_bckgrd,2),flag_set_up_box4_RadFlux=True,flag2run=flag2run)


    else:
        item = (0,0,0,0)
        frp_pp = np.array([item]*len(time_analysis),dtype = np.dtype([('time',float),('modelled',float),('modelled_f',float),('obs',float)]))
        frp_pp = frp_pp.view(np.recarray)




    #set camera if we are using model input
    if inputConfig.params_DART['flag_model_image']:

        nbre_camera_per_loc = [ len(xx) for xx in inputConfig.params_DART['image_info_conf_file'] ]
        nbre_image_loc = len( inputConfig.params_DART['image_info_loc_x'] )
        
        item= (0,0,0,0,0,0,0,0,'mm',-999,-999,-999,-999,-999,-999,-999,-999,-999,-999,-999,'mm','mm',-999)
        cameraInfo_4modelConf = np.array([item]*np.array(nbre_camera_per_loc).sum(),dtype=np.dtype([('x',float),('y',float),('z',float),\
                                                       ('phi',float),('theta',float),('rot_intr',float),('sizeX',float),('sizeY',float),('type','<20U'),
                                                       ('imgHeight',float),('imgWidth',float),('focal',float),('fov',float),('nx',float),('ny',float), 
                                                       ('fishEyeNbrPix', int), ('fishEyeZenithMax', float), ('fishEyeZenithMin', float), 
                                                       ('fishEyeradius', float), ('fishEyeTheta', float), ('srf', 'U200'), ('name','U100'),('dart_icam',int) ]))
        cameraInfo_4modelConf = cameraInfo_4modelConf.view(np.recarray)
       

        if diag_res_cte.plotMask.max() == 0: 
            idx_plot = np.where(diag_res_cte.plotMask == 0)
        else:
            idx_plot = np.where(diag_res_cte.plotMask == 2)
        plot_center = np.array([diag_res_cte.grid_e[idx_plot].mean(), diag_res_cte.grid_n[idx_plot].mean(),0])

        i_image = 0
        for i_image_loc in range(nbre_image_loc):
            for ii_camera in range(nbre_camera_per_loc[i_image_loc]):

                cameraInfo_4modelConf.type[i_image] = inputConfig.params_DART['image_info_type'][i_image_loc]
                
                cameraInfo_4modelConf.x[i_image] = inputConfig.params_DART['image_info_loc_x'][i_image_loc]
                cameraInfo_4modelConf.y[i_image] = inputConfig.params_DART['image_info_loc_y'][i_image_loc]
                cameraInfo_4modelConf.z[i_image] = inputConfig.params_DART['image_info_loc_z'][i_image_loc]
                
                cameraInfo_4modelConf.phi[i_image]      = inputConfig.params_DART['image_info_angle_phi'][i_image_loc]
                cameraInfo_4modelConf.theta[i_image]    = inputConfig.params_DART['image_info_angle_theta'][i_image_loc]
                cameraInfo_4modelConf.rot_intr[i_image] = inputConfig.params_DART['image_info_angle_rot_intr'][i_image_loc]

                cameraInfo_4modelConf.name[i_image]     = inputConfig.params_DART['image_info_conf_file'][i_image_loc][ii_camera]
                if cameraInfo_4modelConf.name[i_image] in inputConfig.params_DART.keys():
                    camera_params_info =  inputConfig.params_DART[cameraInfo_4modelConf.name[i_image]]
                else:
                    try:
                        camera_params_info = np.load('../data_static/CameraInfo/camera_params_info_'+\
                                                             cameraInfo_4modelConf.name[i_image]+\
                                                             '.npy', allow_pickle=True)[0]
                    except: 
                        pdb.set_trace()
                try:
                    if 'srf' in camera_params_info.keys(): cameraInfo_4modelConf.srf[i_image] = camera_params_info['srf']
                except: 
                    pdb.set_trace()
                
                if (cameraInfo_4modelConf.srf[i_image] == 'mm') & (cameraInfo_4modelConf.type[i_image] != 'insideSceneOrtho'): pdb.set_trace()

                if cameraInfo_4modelConf.type[i_image] == 'pinhole':
                    nx__ = camera_params_info['nx']; ny__ = camera_params_info['ny']; fov = camera_params_info['lens'] 
                    distance_2_plotCenter = np.sqrt( ((np.array([cameraInfo_4modelConf.x[i_image],cameraInfo_4modelConf.y[i_image],cameraInfo_4modelConf.z[i_image]]) - plot_center)**2).sum())
                    ifov = old_div(old_div(fov*math.pi,180), nx__)
                    pixel_size = 2. * distance_2_plotCenter * math.tan(.5*ifov)
                    cameraInfo_4modelConf.sizeX[i_image] =  -999. #pixel_size * nx__
                    cameraInfo_4modelConf.sizeY[i_image] = -999.  #pixel_size * ny__

                    cameraInfo_4modelConf.fov[i_image] = fov
                    cameraInfo_4modelConf.nx[i_image]  = nx__
                    cameraInfo_4modelConf.ny[i_image]  = ny__

                elif cameraInfo_4modelConf.type[i_image] == 'insideScenePinHole':
                    nx__ = camera_params_info['nx']; ny__ = camera_params_info['ny']; fov = camera_params_info['lens']; focal = camera_params_info['focal'] 
                    cameraInfo_4modelConf.sizeX[i_image] = nx__
                    cameraInfo_4modelConf.sizeY[i_image] = ny__
                    
                    cameraInfo_4modelConf.focal[i_image]     = focal
                    cameraInfo_4modelConf.imgWidth[i_image]  = 2. * np.tan( fov*math.pi/180. / 2. ) * cameraInfo_4modelConf.focal[i_image]
                    cameraInfo_4modelConf.imgHeight[i_image] = 1.*ny__/nx__ * cameraInfo_4modelConf.imgWidth[i_image]
                
                elif cameraInfo_4modelConf.type[i_image] == 'insideSceneFishEye':
                    cameraInfo_4modelConf.fishEyeNbrPix[i_image] = camera_params_info['nbrPix']
                    
                    cameraInfo_4modelConf.fishEyeZenithMax[i_image] = camera_params_info['zenithMax']
                    cameraInfo_4modelConf.fishEyeZenithMin[i_image]     = camera_params_info['zenithMin']
                    
                    cameraInfo_4modelConf.fishEyeradius[i_image]  = camera_params_info['radius']
                    cameraInfo_4modelConf.fishEyeTheta[i_image] = camera_params_info['theta']
                
                elif cameraInfo_4modelConf.type[i_image] == 'insideSceneOrtho':
                    nx__ = camera_params_info['nx']; ny__ = camera_params_info['ny']
                    cameraInfo_4modelConf.sizeX[i_image] = nx__
                    cameraInfo_4modelConf.sizeY[i_image] = ny__

                    cameraInfo_4modelConf.imgWidth[i_image]  = camera_params_info['focalW']
                    cameraInfo_4modelConf.imgHeight[i_image] = camera_params_info['focalH']

                cameraInfo_4modelConf.dart_icam[i_image] = existing_camera_loc(cameraInfo_4modelConf,i_image)

                ensure_dir(OneIma_outDir+'camera{:03d}/'.format(i_image))
                i_image += 1
    
    
    if 'run_backgrd_simulation_with_markup' in inputConfig.params_DART.keys():
        if (inputConfig.params_DART['run_backgrd_simulation_with_markup']):
            #define the background fire scene
            time_dummy = -5 #599.856 #MERDE
            time_dummy_bckgrd, xs,ys,zs,Firescene = generate_3DFirescene(time_dummy, timeSeries, mean_wind, ff_flow, inputConfig, dir_fireScene2d, dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh, \
                                                      flag_3DfireScene, flag_write_netcdf, flag_parallel, flag_get_atmos=False)
            flag_write_netcdf = 'append'

            #run SRTE 
            #--
            if flag_run_RTE_model & (flag_RTE_model == 'SRTE39'):
                rteModel.run_srte39()
                pdb.set_trace()

            #run DART 
            #--
            if flag_run_RTE_model & (flag_RTE_model == 'DART'):
                cameraInfo = cameraInfo_4modelConf
               
                flag2run = 'all' 
                if inputConfig.params_DART['useDAO']: flag2run = 'onlyDart'       
                
                ensure_dir(root_postproc + '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s/'.\
                                           format(DARTimageflag, *np.array(math.modf(round(time_dummy,2))*np.array([100,1]),dtype=int)[::-1]))
                np.save(root_postproc + '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s/cameraInfo'.\
                                        format(DARTimageflag, *np.array(math.modf(round(time_dummy,2))*np.array([100,1]),dtype=int)[::-1]),  cameraInfo)  
                
                if (not(flag_restart)) | (not(rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time_dummy_bckgrd,2))[0])):
                    print('')
                    print('>>>>>>>>>>>>')
                    print('{:s} background'.format(FireName))
                    print('>>>>>>>>>>>>')
                    fS3D.dump_dart_xml(inputConfig,time_dummy_bckgrd,-999,-999,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene,\
                                       inputConfig.params_3DFS['T_ambient']+273.15,cameraInfo, flag_parallel)
                    #call DART            
                    rteModel.run_dart(inputConfig,root_postproc,FireName,time_requested=round(time_dummy_bckgrd,2),flag2run=flag2run)


            result_sens_, result_oneImage_ = pp.process_dart_output(flag_restart, inputConfig, FireName, flag_model_obs, time_dummy, \
                                                                    root_postproc, diag_res_cte, z_mesh, image_outDir, ratio_reso_sens,
                                                                    flag_time_bckgrd=time_dummy_bckgrd, flag_plot_bt = True ) 


    if 'flag_run_radiometerFlux' in inputConfig.params_DART.keys():
        if inputConfig.params_DART['flag_run_radiometerFlux']:
            nbre_fisheye = 0
            for camtype_ in cameraInfo_4modelConf.type:
                if 'insideSceneFishEye' in camtype_:
                    nbre_fisheye += 1 
            if nbre_fisheye == 0: 
                print('setup fisheye to run radiometerFlux in flag_model_image')
                print('#########   stop here    ##########')
                sys.exit()
            radiometerFlux = np.zeros([len(time_analysis),nbre_fisheye],dtype = np.dtype([('time',float),('value',float),('icam',float)]))
            radiometerFlux = radiometerFlux.view(np.recarray)

            radiometerFlux_arr = []


    ####################
    #start temporal loop
    ####################
    time00 = timeSeries.time[0]
    for i_time, time in enumerate(timeSeries.time):
       
        #if abs(time-85) > 1: continue
        if i_time>=1: 
            if time < timeSeries.time[i_time-1]: 
                continue

        if i_3Dframe >= len(time_analysis) : 
            continue
        if (round(time,0) < time_analysis[i_3Dframe]):
            continue
        else:
            i_3Dframe += 1
     
        print('')
        print('')
        print('time = ', time)
        print('')
        
        if inputConfig.params_DART['flag_run_sensitivity']:
            test_simu_done = (rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time,2))[0]) &\
                             (rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time,2),getFRP=True)[0]) 
        else:
            test_simu_done = rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time,2))[0] 

        if ((flag_run_RTE_model) & (not(flag_restart)) & (test_simu_done)) | (not(test_simu_done)): 
      
            if not(flag_restart):
                dir_SavedMaket, dir_DARTsimu = rteModel.test_if_dartSim_done(inputConfig, root_postproc, FireName, time_requested=round(time,2))[1:]
                if os.path.isdir(dir_SavedMaket):
                    shutil.rmtree(dir_SavedMaket)
                if os.path.isdir(dir_DARTsimu):
                    shutil.rmtree(dir_DARTsimu)

            # generate 3D fire scene from 2D fire scene extracted previously
            ################################
            time, xs,ys,zs,Firescene = generate_3DFirescene(time, timeSeries, mean_wind, ff_flow,                                  \
                                                      inputConfig, dir_fireScene2d,dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh,    \
                                                      flag_3DfireScene, flag_write_netcdf, flag_parallel, flag_get_atmos=True)
            #run SRTE 
            ################################
            if flag_run_RTE_model & (flag_RTE_model == 'SRTE39'):
                print('...')
                rteModel.run_srte39()
                pdb.set_trace()
           

            #run DART 
            ################################
            if flag_run_RTE_model & (flag_RTE_model == 'DART'):
                #dump DART xml files
                print('')
                print('>>>>>>>>>>>>')
                print('{:s}'.format(FireName))
                print('>>>>>>>>>>>>')
                if inputConfig.params_DART['flag_update_DART_maket']:

                    #define cameraInfo for DART
                    if inputConfig.params_DART['flag_run_sensitivity']:
                        print('set up all camera location for sensitivity study')
                        cameraInfo = cameraInfo_sensitivity
                    else: 
                        if flag_model_obs == 'Obs':
                            item= (0,0,0,0,0,0,0,0,'pinhole',0,0,0,0,'mm')
                            cameraInfo = np.array([item]*1,dtype=np.dtype([('x',float),('y',float),('z',float),\
                                                                           ('phi',float),('theta',float),('rot_intr',float),('sizeX',float),('sizeY',float), ('type','<20U'),
                                                                           ('focal',float),('fov',float),('nx',float),('ny',float), ('srf', 'U200')]))
                            cameraInfo = cameraInfo.view(np.recarray)
                            
                            idx_obscam = np.abs(camera_obs_info.time - time).argmin()
                            
                            cameraInfo.x[0] = camera_obs_info.x_image[idx_obscam] - diag_res_cte.grid_e[0,0]
                            cameraInfo.y[0] = camera_obs_info.y_image[idx_obscam] - diag_res_cte.grid_n[0,0]
                            cameraInfo.z[0] = camera_obs_info.z_image[idx_obscam]
                            
                            azimuthAngle = camera_obs_info.azimuthAngle_image[idx_obscam] + 180
                            if azimuthAngle >= 360:
                                azimuthAngle = azimuthAngle - 360
                            cameraInfo.phi[0] = azimuthAngle
                            cameraInfo.theta[0] = camera_obs_info.viewAngle_image[idx_obscam]
                            cameraInfo.rot_intr[0] = camera_obs_info.tilt_image[idx_obscam]

                            #if inputConfig.params_DART['flag_camera_rotated']:
                            #    nx__ = camera_params_info['ny']; ny__ = camera_params_info['nx'] 
                            #else:
                            #    nx__ = camera_params_info['nx']; ny__ = camera_params_info['ny'] 
                            nx__ = camera_params_info['nx']; ny__ = camera_params_info['ny']; fov = camera_params_info['lens']

                            cameraInfo.sizeX[0] = -999. #camera_obs_info.pixelSize_image[idx_obscam] * nx__
                            cameraInfo.sizeY[0] = -999. #camera_obs_info.pixelSize_image[idx_obscam] * ny__
                            
                            cameraInfo.fov[0] = fov
                            cameraInfo.nx[0]  = nx__
                            cameraInfo.ny[0]  = ny__
                            
                            cameraInfo.srf[0]  = camera_obs_info.srf[idx_obscam] 

                        elif inputConfig.params_DART['flag_model_image']:
                            cameraInfo = cameraInfo_4modelConf
                            
                        else:
                            cameraInfo = None
                            
                        #save camera info
                        DARTimageflag = '{:s}_'.format(inputConfig.params_DART['dart_config_bands']) \
                                        if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''

                        ensure_dir(root_postproc + '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s/'.\
                                                   format(DARTimageflag, *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1]))
                        np.save(root_postproc + '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s/cameraInfo'.\
                                                format(DARTimageflag, *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1]),  cameraInfo)

                    fS3D.dump_dart_xml(inputConfig,time,time00,i_time,FireName,dx_diag_res,dy_diag_res,dz_diag_res, xs,ys,zs,Firescene,\
                                       inputConfig.params_3DFS['T_ambient']+273.15,cameraInfo, flag_parallel)
                #call DART            
                flag2run = 'all' 
                if inputConfig.params_DART['useDAO']: flag2run = 'onlyDart'
                Firescene = None # free memory
                rteModel.run_dart(inputConfig, root_postproc, FireName, time_requested=round(time,2),flag2run=flag2run)

                #plus run for the radiative plus integration
                if inputConfig.params_DART['flag_run_sensitivity']:
                    print('')
                    print('>>>>>>>>>>>>')
                    print('{:s} box'.format(FireName))
                    print('>>>>>>>>>>>>')
                    #flag_3DfireScene=False below -- relaod Firescene
                    time, xs,ys,zs,Firescene = generate_3DFirescene(time, timeSeries, mean_wind, ff_flow,                                                        \
                                                                    inputConfig, dir_fireScene2d,dx_diag_res, dy_diag_res, dz_diag_res, diag_res_cte, z_mesh,    \
                                                                    False, flag_write_netcdf, flag_parallel, flag_get_atmos=True)

                    fS3D.dump_dart_xml(inputConfig,time,time00,i_time,FireName,dx_diag_res,dy_diag_res,dz_diag_res,xs,ys,zs,Firescene,\
                                       inputConfig.params_3DFS['T_ambient']+273.15,None,flag_parallel,flag_set_up_box4_RadFlux=True)

                    #call DART            
                    Firescene = None # free memory
                    rteModel.run_dart(inputConfig, root_postproc, FireName, time_requested=round(time,2), flag_set_up_box4_RadFlux=True,flag2run=flag2run)
        
        flag_write_netcdf = 'append'
      
        # Process DART/SRTE output
        ################################
        if flag_process_DART_output:
            result_sens_, result_oneImage_ = pp.process_dart_output(flag_restart, inputConfig, FireName, flag_model_obs, time, \
                                                                    root_postproc, diag_res_cte, z_mesh, image_outDir, ratio_reso_sens,
                                                                    flag_time_bckgrd=time_dummy_bckgrd, flag_plot_bt = True ) 
            #spectrometer
            if ('flag_run_radiometerFlux' in inputConfig.params_DART.keys()) & (not(inputConfig.params_DART['flag_run_sensitivity'])):
                if inputConfig.params_DART['flag_run_radiometerFlux']:
                    if inputConfig.params_DART['spectralbandConfigName'] != 'largeIR': 
                        print('bad spectral bands setup, stop here')
                        sys.exit()
                    radiometer_outDir = root_postproc + 'DART_radiometer/'
                    ensure_dir(radiometer_outDir)

                    print ('compute radiometer heat flux')
                    output = pp.compute_radiometerFlux(inputConfig, root_postproc, FireName, time)
                   

                    for out in output:
                        radiometerFlux.time[i_3Dframe-1,out[1]]  = time
                        radiometerFlux.value[i_3Dframe-1,out[1]] = out[2]
                    
                        radiometerFlux_arr.append([i_3Dframe-1,out[0],out[1],time,out[2],out[3],out[4]])

            #save processed frp
            if inputConfig.params_DART['flag_run_sensitivity']:
                frp_pp.time[i_3Dframe-1] = time
                frp_pp.true[i_3Dframe-1] = result_sens_[0]
                for i_cam in range(nbre_cam):
                    for i_reso in range(nbre_reso):
                        for i_mode in range(2):
                            fields_cam_ = 'cam{:04d}_resolution{:03d}_mode{:s}'.format(i_cam,ratio_reso_sens[i_reso],mode_frpDerivation[i_mode]) 

                            frp_pp_cam[fields_cam_][i_3Dframe-1,0] = result_sens_[1][i_cam,i_reso,i_mode,0]  # frp value
                            frp_pp_cam[fields_cam_][i_3Dframe-1,1] = result_sens_[1][i_cam,i_reso,i_mode,1]  # std
            
            else:
                frp_pp.time[i_3Dframe-1]       = time
                frp_pp.modelled[i_3Dframe-1]   = result_oneImage_[0]
                frp_pp.modelled_f[i_3Dframe-1] = result_oneImage_[1]
                frp_pp.obs[i_3Dframe-1]        = result_oneImage_[2]
    
    ###################
    #end loop over time   
    ###################

    #save frp_pp if we just process it or load it
    if flag_process_DART_output: # save frp_pp
        if inputConfig.params_DART['flag_run_sensitivity']:
            np.save(image_outDir+'frpPostprocessed_sens',frp_pp)
            np.save(image_outDir+'frpPostprocessed_sens_cam',frp_pp_cam)
        else:
            np.save(image_outDir+'frpPostprocessed',frp_pp)

    if ('flag_run_radiometerFlux' in inputConfig.params_DART.keys()) & (not(inputConfig.params_DART['flag_run_sensitivity'])):
        if inputConfig.params_DART['flag_run_radiometerFlux']:
            np.save(radiometer_outDir+'radiometerFlux',radiometerFlux)
            pp.saveAndPlot_radiometerFlux(inputConfig, root_postproc, FireName, radiometerFlux, radiometerFlux_arr)

    if (flag_plot_DART_output) : # load for use in the plotting section below
        if inputConfig.params_DART['flag_run_sensitivity']:
            frp_pp     = np.load(image_outDir+'frpPostprocessed_sens.npy')    ; frp_pp     = frp_pp.view(np.recarray)
            frp_pp_cam = np.load(image_outDir+'frpPostprocessed_sens_cam.npy'); frp_pp_cam = frp_pp_cam.view(np.recarray)
        else:
            frp_pp = np.load(image_outDir+'frpPostprocessed.npy'); frp_pp     = frp_pp.view(np.recarray)

    if not(flag_plot_DART_output): 
        print('finished here')
        sys.exit()



    #plot 
    #####
    if flag_plot_DART_output:
        
        if 'flag_plot_spectra' in inputConfig.params_DART.keys():
            if inputConfig.params_DART['flag_plot_spectra']:
                print('Plot specta: ...', end='')
                plot_line_rad.plot_spectra(inputConfig, FireName)
                print('done')



        #plot result of the sensitivity configuration run
        ######----######
        if (inputConfig.params_DART['flag_run_sensitivity']):
           
            reso_selection = [operator.itemgetter(ii)(ratio_reso_sens) \
                              for ii in ([0]+inputConfig.params_sensAna['selection_reso_2_plot_in_angular_dist']) ]
            nbre_cam = len(cameraInfo_sensitivity)
            
            #diplay camera location
            #######################
            mpl.rcdefaults()
            mpl.rcParams['text.usetex'] = True
            mpl.rcParams['font.family'] = 'Comic Sans MS'
            mpl.rcParams['axes.linewidth'] = 1
            mpl.rcParams['axes.labelsize'] = 16.
            mpl.rcParams['legend.fontsize'] = 'small'
            mpl.rcParams['legend.fancybox'] = True
            mpl.rcParams['font.size'] = 14.
            mpl.rcParams['xtick.labelsize'] = 16.
            mpl.rcParams['ytick.labelsize'] = 16.
            mpl.rcParams['figure.subplot.left'] = .02
            mpl.rcParams['figure.subplot.right'] = .98
            mpl.rcParams['figure.subplot.top'] = .96
            mpl.rcParams['figure.subplot.bottom'] = .08
            mpl.rcParams['figure.subplot.hspace'] = 0.1
            mpl.rcParams['figure.subplot.wspace'] = 0.18
            fig = plt.figure(figsize=(8,8))
            ax = fig.add_subplot(111, projection='3d')
            origin_scene = [diag_res_cte.grid_e[0,0],diag_res_cte.grid_n[0,0]]
            ax.scatter(origin_scene[0]+cameraInfo_sensitivity.x,origin_scene[1]+cameraInfo_sensitivity.y,cameraInfo_sensitivity.z,c='k')
            #idx=np.where(diag_res_cte.plotMask==2)
            X=diag_res_cte.grid_e#[idx]
            Y=diag_res_cte.grid_n#[idx]
            Z=diag_res_cte.arrivalTime#[idx]
            ax.contour(X, Y, Z, zdir='z', offset=0, levels=np.linspace(0.01,Z.max(),50),cmap=plt.cm.jet)
            ax.set_xlim(diag_res_cte.grid_e.min(), diag_res_cte.grid_e.max())
            ax.set_ylim(diag_res_cte.grid_n.min(), diag_res_cte.grid_n.max())
            ax.set_zlim(0, 1.1*cameraInfo_sensitivity.z.max())   
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_zlabel('z')
            #ax.axes.set_aspect('equal')
            fig.text(.1,.9,r'zenith angle max: $\theta={:3.1f}^o$'.format(cameraInfo_sensitivity.theta.max()))
            
            fig.savefig(SensAna_outDir_image+'cameraConfig.png')
            plt.close(fig)
          
            #write camera info in text file
            f = open(SensAna_outDir_image+'cameraConfig.txt','w')
            lines = []
            for i_cam in range(nbre_cam):
                lines.append('icam = {:03d}  theta={:4.2f}    phi={:4.2f}\n'.format(i_cam, cameraInfo_sensitivity.theta[i_cam],   \
                                                                                          cameraInfo_sensitivity.phi[i_cam]     ))
            for line in lines:
                    f.write(line)
            f.close()


            #plot simulated image
            ####################
            for i_time, time_ff in enumerate(frp_pp.time):
                if time_analysis[i_time] in  inputConfig.params_sensAna['selection_time_for_possible_image']:
                    time_info = 't{:03d}_{:02d}'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1])
                    for i_cam in range(nbre_cam):
                        #plot image
                        pp.plot_SimuImage(SensAna_outDir_data,SensAna_outDir_image,time_ff,i_cam,reso_selection) 
                        #create video
                        pp.create_animation(SensAna_outDir_image,'bt_'+time_info+'_icam{:03d}'.format(i_cam), \
                                            'possible_bt_'+time_info+'_icam{:03d}'.format(i_cam),extension='.png')
           

            if len(frp_pp.time)>1: 
                # effect of resolution
                ######################
                #plot time series
                #---------------
                #for only Nadir
                title= SensAna_outDir_image + FireName+'_frp_nadir.png'
                pp.plot_sensitivity_result_frp_timeSerie_viewAngle(inputConfig, root_postproc, FireName, cameraInfo_sensitivity, \
                                                                   frp_pp, frp_pp_cam, np.mean([dx_diag_res,dy_diag_res]),       \
                                                                   mode_selection='Raw',                                         \
                                                                   reso_selection=reso_selection,                                \
                                                                   i_cam_selection=[0],image_title=title                         )
                #for each view anle
                #---------------
                for viewAngle in list(set(cameraInfo_sensitivity.theta)):
                    if viewAngle == 0:  # done above
                        continue
                    idx_cam = np.where(cameraInfo_sensitivity.theta==viewAngle)[0]
                    title=SensAna_outDir_image +FireName+ r'frp_theta_{:03d}.png'.format(int(np.round(viewAngle,0)))
                    pp.plot_sensitivity_result_frp_timeSerie_viewAngle(inputConfig, root_postproc, FireName, cameraInfo_sensitivity,  \
                                                                       frp_pp, frp_pp_cam, np.mean([dx_diag_res,dy_diag_res]),        \
                                                                       mode_selection='Raw',                                          \
                                                                       reso_selection=reso_selection,                                 \
                                                                       i_cam_selection=idx_cam,                                       \
                                                                       image_title=title                                              )

            # effect of view Angle and resolution
            ########################
            for i_time, time_ff in enumerate(frp_pp.time):
                
                if i_time>=1: 
                    if time_ff < frp_pp.time[i_time-1]: 
                        continue

                run_name_original= 't_{:03d}_{:02d}_s'.format(*np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1])+ '_sens'
                run_name          = run_name_original.replace('t_',FireName+'_')
                run_name_box      = run_name + '_sens_box'
               
                #load 2D fire scene
                data = np.load(dir_fireScene2d + 'fireScene_'         +\
                                inputConfig.params_2DFS['fire_name'] +\
                                '_t_{:04d}_{:02d}.npz'.format( *np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1] ) ) 
                time_out, fireScene2D = data['time'], data['fs2d']
                fireScene2D = fireScene2D.view(np.recarray)

                if inputConfig.params_3DFS['scaling_ratio_3Dfs'] >  1:
                    fields_time                    = ['front', 'frp', 'temp']
                    type_fields_time                = [np.float] * len(fields_time)
                    flag_interpolation_fields_time = ['max','conservative', 'skip']

                    #init array
                    type_fieds_all = [(field,type_field) for field,type_field in zip(fields_time,type_fields_time)]
                    fireScene2D_new  = np.zeros([nx_diag, ny_diag], dtype=np.dtype(type_fieds_all) )
                    fireScene2D_new = fireScene2D_new.view(np.recarray) 

                    # and fill them up
                    for [field, flag_interpolation_field] in zip(fields_time,flag_interpolation_fields_time):
                        if flag_interpolation_field == 'skip':
                            continue
                        fireScene2D_new[field] = fS2D.downgrade_resolution_4nadir(fireScene2D[field], diag_res_cte , flag_interpolation=flag_interpolation_field )

                    #update array
                    fireScene2D = fireScene2D_new

                
                #load 3D fire scene
                #xs,ys,zs,wind_speed,firescene3d = np.load(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.npy'.\
                #                                        format( *np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1] ))
                #with open(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.pickle'.format( *np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1] ), 'rb') as infile:
                #    xs,ys,zs,wind_speed,firescene3d = pickle.load(infile)
                
                xs,ys,zs,wind_speed,firescene3d = myPickle.decompress(dir_3DFS+ '3DfS_t_{:04d}_{:02d}.pickle.pbz2'.format( \
                                                                      *np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1] ) )
    

                #plot frp distribution / FRP nadir
                #---------------
                title     = SensAna_outDir_image +FireName+ 'frp_frpNadir_angularDistrib_t_{:03d}_{:02d}.png'.\
                                                            format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1])
                pp.plot_sensitivity_result_frp_frpNadir_angular_distribution(inputConfig,root_postproc,FireName,time_ff,cameraInfo_sensitivity,\
                                                                           fireScene2D,firescene3d,diag_res_cte,frp_pp,frp_pp_cam,                       \
                                                                           mode_selection='Raw',                                             \
                                                                           reso_selection=reso_selection,image_title=[title])

                #plot frp distribution / FRP box
                #---------------
                title     = SensAna_outDir_image +FireName+ 'frp_frpBox_angularDistrib_t_{:03d}_{:02d}.png'.\
                                                            format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1])
                title_std = SensAna_outDir_image +FireName+ 'frp_frpBox_std_angularDistrib_t_{:03d}_{:02d}.png'.\
                                                            format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1])
                pp.plot_sensitivity_result_frp_frpBox_angular_distribution(inputConfig,root_postproc,FireName,time_ff,cameraInfo_sensitivity,\
                                                                           fireScene2D,firescene3d,diag_res_cte,frp_pp,frp_pp_cam,                       \
                                                                           mode_selection='Raw',                                             \
                                                                           reso_selection=reso_selection,image_title=[title,title_std])

        '''
        MISSING VIS IMAGE IN pp.plot_raw_BT_images_comparison
        #plot raw obs and modelled images for OneImage configuration run
        ######----######
        if (not inputConfig.params_DART['flag_run_sensitivity']) & (flag_model_obs == 'Obs'):
            path_mir                   = root_postproc+inputConfig.params_2DFS['dir_MIR']
            dir_out_mir_georef_npy     = path_mir + 'Georef3_{:s}/npy/'.format('SH')
            for i_time, time_ff in enumerate(frp_pp.time):
           
                run_name_original= 't_{:03d}_{:02d}_s'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1])
                run_name          = run_name_original.replace('t_',FireName+'_')

                #to access raw images
                time_saved    = np.load(dir_out_mir_georef_npy+'../mir_time_info.npy')
                MIRname_saved = np.load(dir_out_mir_georef_npy+'../mir_selection_filename.npy')

                #load camera info
                if os.path.isfile(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy'):
                    cameraInfo = np.load(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy')
                    cameraInfo = cameraInfo.view(np.recarray)
                else:
                    cameraInfo = None

                pp.plot_raw_BT_images_comparison(inputConfig,root_postproc,FireName,time_ff,cameraInfo,\
                                                 time_saved,MIRname_saved,image_outDir,diag_res_cte,frp_pp)  

            pp.create_animation(OneIma_outDir,'bt_modelled_observed_raw_t_',FireName+'_bt_modelled_observed_raw',extension='.png')
        
        '''

##########################################
if __name__ == '__main__':
##########################################
    sys.settrace

    #importlib.reload(tracker)
    importlib.reload(fS3D)
    importlib.reload(fS2D)
    importlib.reload(visible)
    importlib.reload(visible2)
    importlib.reload(fuel)
    importlib.reload(mesoNH)
    importlib.reload(FDS)
    importlib.reload(rteModel)
    #importlib.reload(dart_tools)
    importlib.reload(pp)
    #importlib.reload(dart_tools_dao)
    importlib.reload(plot_line_rad)

    #FireName = 'test' 
    #FireName = 'fireFlux' 
    #FireName = 'knp14_skukuza6' 
    #FireName = 'rose_172' 
    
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

    print ('WARNING: ')
    print ('    * in vegT_FREm2_gaussian, clip on residence time (line 382 to avoide /0)')
    #print ('    * in FireScene3D residence time x5 in "time_since_ff > 5*Rt_here" to avoid too many dead front')
    print ('')
    print ('')
    inputConfig =importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()
    
    runFireScene(inputConfig,FireName,flag_parallel,flag_restart)

