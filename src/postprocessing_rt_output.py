from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
import numpy as np
import imp
import sys
import os
import pdb 
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
import argparse
import asciitable
import cv2
from scipy import interpolate, ndimage
import subprocess
import pandas
from PIL import Image, ImageDraw
import multiprocessing
from scipy import stats
import math 
from mpl_toolkits.axes_grid1 import make_axes_locatable
import glob 
import shutil 
import importlib 

#homebrewed
import dart_tools
import fireScene3D as fS3D
import fireScene2D as fS2D
import lambertianEqual
sys.path.append('./tools/')
import spectralTools
import agema as camera_mir
import tools_orthoIrCam as toolsORC

#from internenette
from cameraCalculator import CameraCalculator

# Dart parameters
DART_HOME = ""  # set here the default path of your DART folder
DART_HOME = os.path.expanduser(DART_HOME)
if len(DART_HOME) == 0:
    try:
        DART_HOME = os.environ['DART_HOME']
    except KeyError:
        DART_HOME = None
if DART_HOME is None:
    raise EnvironmentError("You need to set your DART_HOME path, either by setting the variable above or through system environment.")

DART_LOCAL = ""  # set here the default path of your DART folder
DART_LOCAL = os.path.expanduser(DART_LOCAL)
if len(DART_LOCAL) == 0:
    try:
        DART_LOCAL = os.environ['DART_LOCAL']
    except KeyError:
        DART_LOCAL = None
if DART_LOCAL is None:
    raise EnvironmentError("You need to set your DART_LOCAL path, either by setting the variable above or through system environment.")


#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)


###########################################
def plot_georef_image(inputConfig,root_postproc,):
    
    #load grids generated in FireScene2D
    high_res_cte = np.load(root_postproc+inputConfig.params_2DFS['dir_MIR']+'/'+inputConfig.params_2DFS['cameraName']+'_workArray_high_res_cte.npy')
    high_res_cte = high_res_cte.view(np.recarray)
    
    dx_high_res,dy_high_res = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]
    dx_diag_res,dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]

    #load visible frame info
    path_vis = root_postproc + inputConfig.params_2DFS['dir_vis']
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(path_vis + 'time_filename.txt')
    image_name      = np.array(data['col1'])
    time_image_name = np.array(data['col2'])

    nbre_frame = len(image_name)
    item = ('mm',0.)
    frame_vis = np.array([item]*nbre_frame,dtype=([('filename','S100'),('time_ignition',float)]))
    frame_vis = frame_vis.view(np.recarray)
    for i in range(nbre_frame):
        frame_vis.time_ignition[i] = float(time_image_name[i])
    frame_vis.filename =  image_name


    #create outdir directory
    ensure_dir(image_outDir)
    
    #load DART result 
    dart_nadir = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_requested=round(time,2))

    #load firescene
    time_out, fireScene2D = np.load(dir_fireScene2d + 'fireScene_' + inputConfig.params_2DFS['cameraName'] + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) ) 
    if time != time_out:
        pdb.set_trace()

    #load visible
    if flag_model_obs == 'Obs':
        idx_vis = np.abs( time - frame_vis.time_ignition).argmin()
        delta_t_vis = time - frame_vis.time_ignition[idx_vis]
        img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis])
        img_vis = img_vis[:,:,::-1] # inverse colorband
        # and inverse y axis
        for i in range(img_vis.shape[2]):
            img_vis[:,:,i] = img_vis[:,:,i][::-1]

    extent          = (diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx_diag_res,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy_diag_res)
    extent_high_res = (high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res)
    

    if flag_model_obs == 'Obs':
        field = 'temp'
        Tmin = min([dart_nadir.Trad.min(), fireScene2D.temp.min()])
        Tmax = max([dart_nadir.Trad.max(), fireScene2D.temp.max()])
        
        fig = plt.figure(figsize=(20,8))
        
        #dart T
        ax = plt.subplot(131)
        ax.imshow(np.ma.masked_where(dart_nadir.Trad <= fireScene2D.temp.min(),dart_nadir.Trad).T, origin='lower',interpolation='nearest',vmin=Tmin,vmax=Tmax, extent=extent)
        ax.imshow(np.ma.masked_where(dart_nadir.Trad >  fireScene2D.temp.min(),dart_nadir.Trad).T, origin='lower',interpolation='nearest',vmin=Tmin,vmax=Tmax, extent=extent)#,alpha=.7)
        ax.set_title('time_ff = {:3.1f}'.format(time))

        #Obs T
        ax = plt.subplot(132)
        im = ax.imshow(np.ma.masked_where(fireScene2D[field] == fireScene2D[field].min(),fireScene2D[field]).T, origin='lower',interpolation='nearest',vmin=Tmin,vmax=Tmax, extent=extent)
        ax.set_title('min T camera = {:3.1f} K'.format(fireScene2D.temp.min()))

        #colorbar
        cbaxes = fig.add_axes([0.3, 0.06, 0.4, 0.03])
        cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
        #cbar = fig.colorbar(im,ticks=levels_Temp,orientation='horizontal',cax = cbaxes)
        #cbar.ax.set_xticklabels([str(tick) for tick in levels_Temp],color='w')
        fig.text(.73, .06,'MIR BT (K)',color='k',size='18')

        #visible
        ax = plt.subplot(133)
        ax.imshow(img_vis,interpolation='nearest',origin='lower', extent=extent_high_res)
        ax.set_title(r'time_ff - time_vis = {:4.3f} s'.format(delta_t_vis))

        fig.savefig(image_outDir + 'DART_Trad_nadir_t_{:04d}_{:02d}'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) )
        plt.close(fig)
   
    else:
        field = 'front'
        Tmin = dart_nadir.Trad.min()
        Tmax = dart_nadir.Trad.max()
    
        fig = plt.figure(figsize=(8,12))
        ax = plt.subplot(111)
        im = ax.imshow(dart_nadir.Trad.T, origin='lower',interpolation='nearest',vmin=Tmin,vmax=Tmax)
        ax.imshow(np.ma.masked_where(fireScene2D[field] == fireScene2D[field].min(),fireScene2D[field]).T, origin='lower',interpolation='nearest', cmap=cm.Greys_r)
        plt.colorbar(im)
        
        fig.savefig(image_outDir + 'DART_Trad_nadir_t_{:04d}_{:02d}'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) )
        plt.close(fig)


##########################################
def apply_filter_clip_2_model_radiance(inputConfig, time_ff, time_saved, MIRname_saved, root_postproc, radiance):
    
    path_mir                   = root_postproc+inputConfig.params_2DFS['dir_MIR']
    dir_out_mir_georef_frame   = path_mir + 'Frames3/'
 
    filter_transmission = 0.3
    
    idx_MirFrame = np.abs(time_saved- time_ff).argmin()
    MIRname_nbre  = int(MIRname_saved[idx_MirFrame].split('.npy')[0].split('_')[-2])
    
    frameMir = camera_mir.load_existing_file(dir_out_mir_georef_frame + 'frameMIR{:06d}.nc'.format(MIRname_nbre))
    MIRname_id = int(os.path.basename(frameMir.mir_filename).split('.')[0].split('_')[1]) 
    mat_file_ = frameMir.mir_filename.replace('/space/paugam/data/2014_SouthAfrica/',inputConfig.params_2DFS['root'])

    #root_postproc + inputConfig.params_2DFS['dir_MIR']+'/MAT/SEQ{:06d}.MAT'.format(MIRname_nbre)
    rad_raw, temp_raw, rad_min_detected, is_filter_on = fS2D.load_raw_rad_bt(None, mat_file_,MIRname_saved[idx_MirFrame],inputConfig.params_2DFS['filter_on'],\
                                                                             inputConfig.params_2DFS['filter_first_last_frame'],                        \
                                                                             flag='return_min_radiance_filter_status'                                   )

    if is_filter_on:
        filter_transmission_here = filter_transmission
    else:
        filter_transmission_here = 1.
    
    #apply filter
    radiance_f = np.copy(filter_transmission_here * radiance)

    #apply threshold temperature detection
    idx_filter = np.where( (radiance_f > 0) & (radiance_f < rad_min_detected ) )
    radiance_f[idx_filter] = rad_min_detected

    return old_div(radiance_f, filter_transmission_here)


######################################################
def shrink_sum(data, rows, cols):
    return data.reshape(rows, old_div(data.shape[0],rows), cols, old_div(data.shape[1],cols)).sum(axis=1).sum(axis=2)


##########################################
def downgrade_resolution_4OffNadir(ratio_reso, arr, arr_bckgrd, M, arr_extented_pixel_map, arr_extented_pixel_size, pixel_shift):

    nx , ny = arr.shape

    # increase extension of the image so that could move the resample image on the original frame
    # add around the original image a layer equal to the new pixel resolution 
    ##pixel_map, pixel_size = fS2D.get_map_size_pixels(np.zeros([nx,ny]) , M , extra_layer=ratio_reso)
    pixel_map  = arr_extented_pixel_map
    pixel_size = arr_extented_pixel_size
    new_arr = np.zeros([arr.shape[0]+2*ratio_reso,arr.shape[1]+2*ratio_reso]) + arr_bckgrd
    new_arr[ratio_reso:-ratio_reso,ratio_reso:-ratio_reso] = arr[:,:]

    #apply shift and keep only image + extra layer on the right and bottom
    arr_shifted        =    new_arr[pixel_shift[0]:-(ratio_reso)+pixel_shift[0], pixel_shift[1]:-(ratio_reso)+pixel_shift[1]]
    pixel_size_shifted = pixel_size[pixel_shift[0]:-(ratio_reso)+pixel_shift[0], pixel_shift[1]:-(ratio_reso)+pixel_shift[1]]

    new_nx = old_div(nx, ratio_reso)
    new_ny = old_div(ny, ratio_reso)

    idx_new_grid_point_x, idx_new_grid_point_y = np.meshgrid(np.arange(-1,new_nx+1),np.arange(-1,new_ny+1))
    idx_new_grid_point_x = ratio_reso * idx_new_grid_point_x.T + pixel_shift[0]
    idx_new_grid_point_y = ratio_reso * idx_new_grid_point_y.T + pixel_shift[1]

    #plt.scatter(pixel_map.reshape(pixel_map.shape[0]*pixel_map.shape[1],2)[:,0], pixel_map.reshape(pixel_map.shape[0]*pixel_map.shape[1],2)[:,1], c=np.arange(pixel_map.shape[0]*pixel_map.shape[1]) ) 
    #plt.show()
    #pdb.set_trace()
    new_pixel_map = np.zeros([idx_new_grid_point_x.shape[0],idx_new_grid_point_x.shape[1],2])
    idx = np.where(new_pixel_map[:,:,0]==0)
    for [i,j] in zip(idx[0],idx[1]):
        new_pixel_map[i,j,:]= pixel_map[idx_new_grid_point_x[i,j]+ratio_reso, idx_new_grid_point_y[i,j]+ratio_reso ,:]

    new_pixel_size = fS2D.pixel_size_from_map_pixel_loaction(new_pixel_map)

    #new_pixel_map, new_pixel_size = fS2D.get_map_size_pixels(np.zeros([new_nx+1,new_ny+1]), M, location_pixel=[idx_new_grid_point_x, idx_new_grid_point_y], extra_layer=0)

    #print ratio_reso, pixel_shift
    #plt.figure(figsize=(14,8))
    #ax = plt.subplot(131)
    #ax.imshow(new_arr.T,origin='lower',interpolation='nearest')
    #ax = plt.subplot(132)
    #ax.imshow(arr_shifted.T,origin='lower',interpolation='nearest')
    #ax = plt.subplot(133)
    #ax.imshow((shrink_sum(arr_shifted*pixel_size_shifted, new_nx+1, new_ny+1) / new_pixel_size).T,origin='lower',interpolation='nearest')
    
    
    #plt.figure()
    
    #mm = new_pixel_map.reshape(new_pixel_map.shape[0]*new_pixel_map.shape[1],2)
    #plt.scatter(mm[:,0],mm[:,1],c='r',s=100)
    #mm = pixel_map.reshape(pixel_map.shape[0]*pixel_map.shape[1],2)
    #plt.scatter(mm[:,0],mm[:,1],c='k',s=5)
    #plt.figure()
    #plt.imshow((shrink_sum(arr_shifted*pixel_size_shifted, new_nx+1, new_ny+1)/ new_pixel_size).T,origin='lower',interpolation='nearest',vmax=.5)
    #plt.figure()
    #plt.imshow(new_pixel_size.T,origin='lower',interpolation='nearest')

    radiance_new_res = (old_div(shrink_sum((arr_shifted-arr_bckgrd)*pixel_size_shifted, new_nx+1, new_ny+1), new_pixel_size)) + arr_bckgrd

    #print (radiance_new_res * new_pixel_size).sum()
    #print (arr_shifted * pixel_size_shifted).sum()
    #plt.show()
    #pdb.set_trace()

    return radiance_new_res, new_pixel_map, new_pixel_size


################################################################# 
def divisors(n):
    divs = [1]
    for i in range(2,int(math.sqrt(n))+1):
        if n%i == 0:
            divs.extend([i,int(n/i)])
    divs.extend([n])
    return np.array(list(sorted(set(divs))))


################################################################# 
def func_star_get_FRP_from_camera_res_shift_selection(arg):
    return get_FRP_from_camera_res_shift_selection(*arg)


################################################################# 
def get_FRP_from_camera_res_shift_selection(psf_sigma, ratio_reso, shift, radiance, radiance_bckgrd, pixel_map_extended, pixel_size_extended, M,\
                                            diag_res_cte_large, cameraInfo_sensitivity):

    #fit_planck_constant = 3.e-9
    #boltzmann_constant = 5.67e-8

    radiance_new_res, new_pixel_map, new_pixel_size  =  downgrade_resolution_4OffNadir(ratio_reso, radiance, 0, M, pixel_map_extended, pixel_size_extended, shift)
    pixel = new_pixel_map.reshape(new_pixel_map.shape[0]*new_pixel_map.shape[1],2)
    #ax = plt.subplot(121)
    #ax.imshow(radiance.T,origin='lower',interpolation='nearest')
    #ax = plt.subplot(122)
    #ax.imshow(radiance_new_res.T,origin='lower',interpolation='nearest')
    #plt.show()
    
    #radiance_new_res = apply_psf_and_clip(psf_sigma,radiance_new_res,radiance_bckgrd)

    #compute frp with no georef
    #frp_modelled_new_res =  (radiance_new_res-radiance_bckgrd) * (new_pixel_size * boltzmann_constant)/fit_planck_constant * 1.e-3 # MW

    #idx = np.where(frp_modelled_new_res<0)
    #if len(idx[0]) > 0:
    #    pdb.set_trace()

    dx_large = diag_res_cte_large.grid_e[1,1]-diag_res_cte_large.grid_e[0,0]
    possible_slice = divisors(diag_res_cte_large.shape[0])
    tmp= possible_slice - new_pixel_size.min()/dx_large
    slice_ = possible_slice[ max([ np.argmax( np.where(tmp<=0, tmp, -999) )  , 0 ]) ]
   
    #if new_pixel_size.max() > 0.5: pdb.set_trace()

    #georef image
    radiance_new_res_geo, lut_grid_pixel = fS2D.georef_radiance(radiance_new_res, new_pixel_map ,diag_res_cte_large[::slice_,::slice_], 0.)
    #compute modelled geo FRP
    #frp_geo_modelled_new_res =  (radiance_new_res_geo-radiance_bckgrd) * (psize * boltzmann_constant)/fit_planck_constant * 1.e-3 # MW 

    return radiance_new_res, new_pixel_size, radiance_new_res_geo
    #return frp_modelled_new_res, frp_geo_modelled_new_res # kW


##########################################
def apply_psf_and_clip(psf_sigma,radiance,radiance_bckgrd):
    
    #print radiance.sum()
    #apply PSF
    radiance_psf = ndimage.filters.gaussian_filter(radiance, psf_sigma, mode='reflect')
    #print radiance_psf.sum()

    #apply simple fire detection algo 
    nx, ny = radiance_psf.shape
    bt = spectralTools.planck_temperature(np.array([3.9]*(nx*ny)),radiance_bckgrd+radiance_psf.flatten()).reshape(nx,ny)
    idx = np.where(bt< 470)
    bt[idx] = 0.
    radiance2 = spectralTools.planck_radiance(np.array([3.9]*(nx*ny)),bt.flatten()).reshape(nx,ny)
    
    #print 1 - radiance2.sum()/radiance.sum()

    return radiance2


##########################################
def get_dart_icam(i_cam, cameraInfo):
    
    dtype_loc =  ['x','y', 'z', 'phi', 'theta','rot_intr','sizeX','sizeY','type','imgHeight','imgWidth','focal','fov','nx','ny',
                  'fishEyeNbrPix','fishEyeZenithMax','fishEyeZenithMin','fishEyeradius','fishEyeTheta',] #'srf','name','dart_icam']

    #select index of cam in same type
    flag_image_type = cameraInfo.type[i_cam] if ('insideScene' not in cameraInfo.type[i_cam]) else 'insideScene'
    #cameraInfo_type = cameraInfo[np.where(cameraInfo.type == flag_image_type)]
    cameraInfo_type = cameraInfo[np.where(( np.core.defchararray.find(cameraInfo.type,flag_image_type)!=-1) & (cameraInfo.dart_icam==-999) )]
    cameraInfo_type = cameraInfo_type.view(np.recarray)
    cameraInfo_type = cameraInfo_type[dtype_loc]
    i_cam_ = i_cam

    if cameraInfo.dart_icam[i_cam_]>=0: i_cam_ = cameraInfo.dart_icam[i_cam_]
    i_cam_type = 1+np.where( cameraInfo_type == cameraInfo[dtype_loc][i_cam_])[0][0] 

    return i_cam_type


###########################################
def get_camera_mode(cameraInfo, i_cam):
    if 'AGEMA' in  cameraInfo.name[i_cam]:
        cameraMode = 'MIR'
    elif 'OPTRIS' in  cameraInfo.name[i_cam]:
        cameraMode = 'LWIR'
    elif cameraInfo.name[i_cam] == 'ortho': 
        cameraMode = None
    elif 'lwir' in  cameraInfo.name[i_cam]:
        cameraMode = 'LWIR'
    elif 'mir' in  cameraInfo.name[i_cam]:
        cameraMode = 'MIR'
    elif 'radiometer' ==  cameraInfo.name[i_cam]:
        print('*****************')
        print('* WARNIG!  ploting radiometer camera name with LWIR spectral range, this was to plot fish-eye for final report MSCA')
        print('****************')
        cameraMode = 'LWIR'
    else:
        pdb.set_trace()
        #cameraMode = 'LWIR'    # if radiometer only plot MIR

    return cameraMode 


##########################################
def loadRadiance(mode, inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo):

    _ , bandspecs = dart_tools.spectral_bands_definition(inputConfig.params_DART['spectralbandConfigName'])
   
    i_cam_type = get_dart_icam(i_cam, cameraInfo)

    flag_image_type = cameraInfo.type[i_cam] if ('insideScene' not in cameraInfo.type[i_cam]) else 'insideScene'
    va = cameraInfo.phi[i_cam] if ('insideScene' not in flag_image_type) else 360-cameraInfo.phi[i_cam]

    if mode == 'MIR':
        idx = np.abs(bandspecs.meanLambda - 3.9).argmin()
        print ('load BAND{:d}'.format(bandspecs.number[idx]))
        radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,     \
                                                       sensor='ITERX',product='Radiance',band='BAND{:d}'.format(bandspecs.number[idx]),\
                                                       i_cam=i_cam_type,                              \
                                                       vz=cameraInfo.theta[i_cam],        \
                                                       va=va,          \
                                                       flag_image_type = cameraInfo.type[i_cam])
    elif mode == 'LWIR':
        lwir_range = [7,18]
        lwir_bands = []
        for iband in range(bandspecs.shape[0]):
            if ((bandspecs.meanLambda[iband]-bandspecs.deltaLambda[iband]/2) >= lwir_range[0])  &  ((bandspecs.meanLambda[iband]+bandspecs.deltaLambda[iband]/2) <= lwir_range[1]):
                flag_lwir_band_present = True
                lwir_bands.append(iband)
       
        lwir_radiance = []
        lwir_mean     = []
        lwir_delta    = []
        for iband in lwir_bands:
            print ('load BAND{:d}'.format(bandspecs.number[iband]))
            lwir_radiance.append( dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,     \
                                                              sensor='ITERX',product='Radiance',band='BAND{:d}'.format(bandspecs.number[iband]),\
                                                              i_cam=i_cam_type,                              \
                                                              vz=cameraInfo.theta[i_cam],        \
                                                              va=va,          \
                                                              flag_image_type = cameraInfo.type[i_cam]) )

            lwir_delta.append( bandspecs.deltaLambda[iband] )
            lwir_mean.append( bandspecs.meanLambda[iband] )

        lwir_radiance = np.array(lwir_radiance)
        lwir_delta    = np.array(lwir_delta)
        lwir_mean    = np.array(lwir_mean)

        #sum with SRF
        wavelength_resolution = 0.01
        wavelength_SRF, SRF = spectralTools.read_srf(cameraInfo.srf[i_cam])

        start_band = wavelength_SRF.min() - 10 * wavelength_resolution
        width_band = wavelength_SRF.max() + 10 * wavelength_resolution - start_band

        #create a wavelength range to interpolate SRS and modtran result
        nbre_bin = int(old_div(width_band,wavelength_resolution))
        lambda_base = np.arange(nbre_bin)*wavelength_resolution + start_band

        #interpolate the SRF
        SRF_base   =  np.interp(lambda_base, wavelength_SRF, SRF, left=0, right=0)

        radiance = np.zeros_like(lwir_radiance[0],dtype=float)
        SRF_int = 0.
        for i_lambda, (lambda_, SRF_) in  enumerate(zip(lambda_base, SRF_base)):
            idx_ = np.where( (lambda_ >= lwir_mean-0.5*lwir_delta) & (lambda_ < lwir_mean+0.5*lwir_delta) )
            if   len(idx_[0]) == 0: continue
            elif len(idx_[0])>1: pdb.set_trace()
            rad_ = lwir_radiance[idx_[0][0],:,:]
            #print( '{:.2f} {:} {:} {:} '.format(lambda_, idx_, SRF_, rad_.max()))
            radiance += SRF_ * rad_ * wavelength_resolution
            SRF_int += SRF_ * wavelength_resolution
        radiance /= SRF_int
    else: 
        print ('mode not defined yet:', mode)
        print ('stop here')
        sys.exit()

    return radiance


##########################################
def loadBT(mode, inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo):

    _ , bandspecs = dart_tools.spectral_bands_definition(inputConfig.params_DART['spectralbandConfigName'])
    i_cam_type = get_dart_icam(i_cam, cameraInfo)
    
    flag_image_type = cameraInfo.type[i_cam] if ('insideScene' not in cameraInfo.type[i_cam]) else 'insideScene'
    va = cameraInfo.phi[i_cam] if ('insideScene' not in flag_image_type) else 360-cameraInfo.phi[i_cam]

    if mode == 'MIR':
        idx = np.abs(bandspecs.meanLambda - 3.9).argmin()
        #print ('load BAND{:d}'.format(bandspecs.number[idx]))
        bt = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,     \
                                                       sensor='ITERX',product='Tapp',band='BAND{:d}'.format(bandspecs.number[idx]),\
                                                       i_cam=i_cam_type,                              \
                                                       vz=cameraInfo.theta[i_cam],        \
                                                       va=va,          \
                                                       flag_image_type = cameraInfo.type[i_cam])

    elif mode == 'LWIR':
        lwir_range = [7,18]
        lwir_bands = []
        for iband in range(bandspecs.shape[0]):
            if ((bandspecs.meanLambda[iband]-bandspecs.deltaLambda[iband]/2) >= lwir_range[0])  &  ((bandspecs.meanLambda[iband]+bandspecs.deltaLambda[iband]/2) <= lwir_range[1]):
                flag_lwir_band_present = True
                lwir_bands.append(iband)
       
        if len(lwir_bands)>1: pdb.set_trace()
        #print ('load BAND{:d}'.format(bandspecs.number[iband]))
        bt =  dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,     \
                                           sensor='ITERX',product='Tapp',band='BAND{:d}'.format(bandspecs.number[iband]),\
                                           i_cam=i_cam_type,                              \
                                           vz=cameraInfo.theta[i_cam],        \
                                           va=va,          \
                                           flag_image_type = cameraInfo.type[i_cam]) 

    else: 
        print ('mode not defined yet:', mode)
        print ('stop here')
        sys.exit()

    return bt



##########################################
def process_dart_output(flag_restart, inputConfig, FireName, flag_model_obs, time_ff, root_postproc, diag_res_cte, z_mesh, image_outDir, ratio_reso_sens, flag_time_bckgrd=-1, flag_plot_bt = False):

    importlib.reload(spectralTools)
    importlib.reload(dart_tools)

    root_dart_simulation = DART_LOCAL+'simulations/'   #inputConfig.params_DART['root_dart_simulation']
    root_dart_tools      = DART_HOME + 'tools/linux/' #inputConfig.params_DART['root_dart_tools']

    filter_transmission = .3
    
    fit_planck_constant = 3.e-9
    boltzmann_constant = 5.67e-8
            
    dx_diag_res = np.round(diag_res_cte.grid_e[1,0]-diag_res_cte.grid_e[0,0],2)
    dy_diag_res = np.round(diag_res_cte.grid_n[0,1]-diag_res_cte.grid_n[0,0],2)
    nx,ny = diag_res_cte.shape

    if inputConfig.params_DART['flag_run_sensitivity']:
        suffix = '_sens'
    else:
        suffix = ''
    DARTimageflag = '{:s}_'.format(inputConfig.params_DART['dart_config_bands']) \
                    if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''

    run_name_original = '{:s}t_{:03d}_{:02d}_s'.format(DARTimageflag,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1]) + suffix
    run_name          = run_name_original.replace('{:s}t_'.format(DARTimageflag),FireName+'_')
    run_name_box      = run_name + '_box'

    path_mir                   = root_postproc+inputConfig.params_2DFS['dir_MIR']
    dir_out_mir_georef_npy     = path_mir + 'Georef3_{:s}/npy/'.format('SH')

    #to access raw images
    if flag_model_obs == 'Obs':
        time_saved    = np.load(dir_out_mir_georef_npy+'../mir_time_info.npy')
        MIRname_saved = np.load(dir_out_mir_georef_npy+'../mir_selection_filename.npy')
        #tmp = np.load(root_postproc+inputConfig.params_2DFS['dir_MIR']+'/filename_time_fromGeorefIrCam.npy')
        #tmp = tmp.view(np.recarray)
        #time_saved = tmp.time
        #MIRname_saved = tmp.name 

    dir_simu     = root_dart_simulation + run_name     + '/'
    dir_simu_box = root_dart_simulation + run_name_box + '/'
    
    dir_out  = root_postproc + 'DART_output/'
    
    #load camera info
    if os.path.isfile(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy'):
        cameraInfo = np.load(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy')
        cameraInfo = cameraInfo.view(np.recarray)
    else:
        cameraInfo = None
    

    if not os.path.isdir(dir_simu):
        print('')
        print('missing DART simulation output directory')
        print(dir_simu)
        print('')
        pdb.set_trace()

    
    ######################
    # LWIR 
    ######################
    if cameraInfo is not None:
        param_set_radiance = []
        param_set_temperature = []
        for camera_ in cameraInfo:
            if camera_['type'] == 'insideSceneOrtho': 
                param_set_radiance.append(None)
                param_set_temperature.append(None)
                continue 
            wavelength_resolution = 0.01
            param_set_radiance.append(    [camera_.srf, wavelength_resolution] )
            param_set_temperature.append( spectralTools.get_tabulated_TT_Rad( camera_.srf, wavelength_resolution) ) 
            # conversion are done with:
            #radiance = spectralTools.conv_temp2Rad( BT,      *param_set_radiance    )
            #BT       = spectralTools.conv_Rad2Temp( radiance, param_set_temperature )
    
        lwir_range = [7,18]
        _, bandspecs = dart_tools.spectral_bands_definition(inputConfig.params_DART['spectralbandConfigName'])
        flag_lwir_band_present = False
        lwir_bands = []
        for iband in range(bandspecs.shape[0]):
            if ((bandspecs.meanLambda[iband]-bandspecs.deltaLambda[iband]/2) >= lwir_range[0])  &  ((bandspecs.meanLambda[iband]+bandspecs.deltaLambda[iband]/2) <= lwir_range[1]):
                flag_lwir_band_present = True
                lwir_bands.append(iband)

        if flag_lwir_band_present:
            if (flag_model_obs == 'Obs') :
                #for comparison with real image
                #--------------------------    
                print ('not ready')
                pdb.set_trace()

            else: 
                #for purelly modelled image
                #--------------------------    
                
                #compute spectral tools for each camera
                #######################################
                #if not(flag_restart): 


                if (inputConfig.params_DART['flag_model_image']) :  # access to pinhole or insideScene
               
                    for i_cam in range(len(cameraInfo)):
                         
                        flag_image_type = cameraInfo.type[i_cam] #'camera'
                        vz = cameraInfo.theta[i_cam]
                        va = cameraInfo.phi[i_cam] if ('insideScene' not in flag_image_type) else 360-cameraInfo.phi[i_cam]
                        
                        cameraMode = get_camera_mode(cameraInfo, i_cam)
                        if cameraMode is None: continue

                        #load radiance
                        radiance = loadRadiance(cameraMode, inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo)
                      
                        print ('{:s} | max radiance = {:.2f}'.format(cameraInfo.name[i_cam], radiance[np.where(np.isnan(radiance)==False)].max() ))
                        #compute bt
                        bt =  spectralTools.conv_Rad2Temp( radiance, param_set_temperature[i_cam] )
                        print ('{:s} | max bt       = {:.2f}'.format(cameraInfo.name[i_cam], bt.max()))
                      
                        #load bt
                        #bt = loadBT('LWIR', inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo)
                        #background radiance from background temperature
                        #radiance_bckgrd = fS2D.planck_radiance(np.array([3.9]),np.array([inputConfig.params_3DFS['T_ambient']+273.14]))[0]
                        
                                
                        #plot bt
                        mpl.rcParams['text.usetex'] = True
                        mpl.rcParams['font.family'] = 'Comic Sans MS'
                        mpl.rcParams['axes.linewidth'] = 1
                        mpl.rcParams['axes.labelsize'] = 14.
                        mpl.rcParams['font.size'] = 14.
                        mpl.rcParams['xtick.labelsize'] = 18.
                        mpl.rcParams['ytick.labelsize'] = 18.
                        mpl.rcParams['figure.subplot.left'] = .05
                        mpl.rcParams['figure.subplot.right'] = .87
                        mpl.rcParams['figure.subplot.top'] = .93
                        mpl.rcParams['figure.subplot.bottom'] = .05
                        mpl.rcParams['figure.subplot.hspace'] = 0.05
                        fig = plt.figure(figsize=(7,9))
                      
                        nx_,ny_ = bt.shape
                        #btmin = 273 
                        #btmax = bt.max()
                        btmin = max([bt[np.where(np.isnan(bt)==False)].min(), 300]) 
                        #btmax = min([ bt[np.where(np.isnan(bt)==False)].max(), 1000 ])
                        btmax = 730 #bt[np.where(np.isnan(bt)==False)].max()

                        ax = plt.subplot(111)
                        divider = make_axes_locatable(ax)
                        cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                        
                        if 'mir' in cameraMode.lower():
                            #cmap = cm.inferno
                            cmap = cm.gnuplot2
                        else :
                            cmap = cm.jet

                        im = ax.imshow(bt,origin='lower',interpolation='nearest',vmin=btmin,vmax=btmax,cmap=cmap)
                        ax.set_axis_off()
                        
                        #colorbar
                        cbar = fig.colorbar(im,orientation='vertical',cax = cbaxes)
                        cbar.set_label('{:s} BT (K)'.format(cameraMode))
                        
                        #add time
                        ax.set_title('t={:5.2f}s - BTmax = {:.2f}K '.format(time_ff,bt.max()))
                      
                        imgFile = image_outDir+'OneImage/camera{:03d}/bt_{:s}_modelled_t_{:03d}_{:02d}_s'.\
                                               format(i_cam,cameraMode.lower(),*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] )
                        print(imgFile)
                        fig.savefig(imgFile)
                        plt.close(fig)
                    
                        #and save npy
                        np.save(image_outDir+'OneImage/camera{:03d}/data_btRad_{:s}_modelled_t_{:03d}_{:02d}_s'.\
                                                  format(i_cam,cameraMode.lower(),*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ),
                               [ bt, radiance ] )



    ######################
    # FRP computation
    ######################
    if not(inputConfig.params_DART['flag_compute_FRP']): 
            print('>>>> NO FRP COMPUTATION <<<<')
            return [], [-999, -999, -999] # sens, oneImage
    
    else:
        if inputConfig.params_DART['flag_run_sensitivity']:
            #
            # for sensitivity analysis
            #
            if not os.path.isdir(dir_simu_box):
                print('')
                print('missing DART simulation with the box')
                print('')
                pdb.set_trace()
            
            SensAna_outDir_imageTest =  image_outDir + 'SensImage_Test/'
            ensure_dir(SensAna_outDir_imageTest)

            SensAna_outDir_data  =  image_outDir + 'SensData/'
            ensure_dir(SensAna_outDir_data)

            #get total radiative flux from box
            FRP_true_all    = dart_tools.compute_true_FRP(inputConfig, FireName, root_postproc, time_ff ) *1.e-3 # MW
            FRP_true_bckgrd = dart_tools.compute_true_FRP(inputConfig, FireName, root_postproc, flag_time_bckgrd      ) *1.e-3 # MW
            FRP_true = FRP_true_all - FRP_true_bckgrd
            #get camera info for each image as defined in the DART simulation
            cameraInfo_sensitivity = fS3D.camera_on_hemisphere(inputConfig,diag_res_cte, z_mesh)
          
            #define large scene to get all reprojected scene when resolution decrease
            nbre_of_repeated_scene = 3
            diag_res_cte_large = np.zeros([diag_res_cte.shape[0]*nbre_of_repeated_scene,diag_res_cte.shape[1]*nbre_of_repeated_scene], dtype = diag_res_cte.dtype)
            diag_res_cte_large = diag_res_cte_large.view(np.recarray)
            new_origin    =   np.array([diag_res_cte.grid_e[0,0]  ,diag_res_cte.grid_n[0,0]  ]) \
                            - np.array([int(.5*(nbre_of_repeated_scene-1)*diag_res_cte.shape[0])*dx_diag_res ,int(.5*(nbre_of_repeated_scene-1)*diag_res_cte.shape[1])*dy_diag_res])
            new_ur_corner =   np.array([diag_res_cte.grid_e[-1,-1],diag_res_cte.grid_n[-1,-1]]) \
                            + np.array([int(.5*(nbre_of_repeated_scene-1)*diag_res_cte.shape[0])*dx_diag_res ,int(.5*(nbre_of_repeated_scene-1)*diag_res_cte.shape[1])*dy_diag_res])

            tmp_x, tmp_y= np.meshgrid(np.arange(new_origin[0],new_ur_corner[0]+dx_diag_res,dx_diag_res),\
                                                                              np.arange(new_origin[1],new_ur_corner[1]+dy_diag_res,dy_diag_res) )
            diag_res_cte_large.grid_e = tmp_x.T
            diag_res_cte_large.grid_n = tmp_y.T

            for field in ['plotMask', 'residenceTime', 'arrivalTime']:   
                ll_corner = np.where(( np.abs(diag_res_cte_large.grid_e - diag_res_cte.grid_e[0,0]) < .5*dx_diag_res ) \
                                    &( np.abs(diag_res_cte_large.grid_n - diag_res_cte.grid_n[0,0]) < .5*dy_diag_res ) )
                ur_corner = np.where(( np.abs(diag_res_cte_large.grid_e - diag_res_cte.grid_e[-1,-1]) < .5*dx_diag_res) \
                                    &( np.abs(diag_res_cte_large.grid_n - diag_res_cte.grid_n[-1,-1]) < .5*dy_diag_res) )
                
                diag_res_cte_large[field][ll_corner[0][0]:ur_corner[0][0]+1,ll_corner[1][0]:ur_corner[1][0]+1] = diag_res_cte[field][:,:]

            if flag_time_bckgrd == -3 : # we are in test mode 
                ratio_reso_sens = [1]
                nbre_reso = 1
            else:
                nbre_reso = len(ratio_reso_sens)
            
            FRP_cam = np.zeros([cameraInfo_sensitivity.shape[0],nbre_reso,2,2]) # camera, resolution, raw or geored, val and std
            #homography_matrix_saved = []
            #radiance_saved = []
            #radiance_geo_saved = []

            #save grid
            if not os.path.isfile(SensAna_outDir_data+'grid'):
                np.save(SensAna_outDir_data+'grid',np.array([diag_res_cte_large,diag_res_cte],dtype=object))

            if flag_time_bckgrd == -3 : # we are in test mode 
                print('')
                print('FRP expected')
                psize = dx_diag_res*dy_diag_res
                FRP_expected = 1.e-6 * boltzmann_constant * (750.**4 ) * len(np.where(diag_res_cte.plotMask==2)[0]) * psize
                print('FRP = {:.3f} MW'.format(FRP_expected))
                print('')
                print('FRP box')
                print('FRP_-2 = {:.3} MW, FRP_-3 = {:.3f} MW'.format(FRP_true_all, FRP_true_bckgrd))
                print('FRP = {:.3} MW | relative error = {:.3f} %'.format(FRP_true, old_div((FRP_true-FRP_expected),FRP_expected) * 100))
       
            print('')
            print('FRP cam')

            # loop over Camera
            ###################
            camCalcu=CameraCalculator()
            ensure_dir(SensAna_outDir_data + '/res{:03d}/'.format(1))
            vmin_bt = None
            for i_cam in range(cameraInfo_sensitivity.shape[0]):
               
                #if i_cam < 46: 
                #    continue
                print('## camera{:03d}'.format(i_cam))
                #flag_image_type = cameraInfo_sensitivity.type[i_cam] 
                #cameraInfo_type = cameraInfo_sensitivity[np.where(cameraInfo_sensitivity.type == flag_image_type)]
                #cameraInfo_type = cameraInfo_type.view(np.recarray)
                #i_cam_type = 1+np.where( cameraInfo_type == cameraInfo_sensitivity[i_cam])[0][0] 
               
                #radiance = radiance.Radiance
               
                '''
                XX
                for now we we use BOA, to be improve later
                radiance2 = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,    \
                                                       sensor='SENSOR',product='Radiance',band='BAND0',\
                                                       i_cam=i_cam,                                   \
                                                       vz=cameraInfo_sensitivity.theta[i_cam],        \
                                                       va=cameraInfo_sensitivity.phi[i_cam])

                ax = plt.subplot(131)
                plt.imshow(radiance.T,origin='lower')
                plt.colorbar()
                ax = plt.subplot(132)
                plt.imshow(radiance2.T,origin='lower')
                plt.colorbar()
                ax = plt.subplot(133)
                plt.imshow(radiance.T-radiance2.T,origin='lower')
                plt.colorbar()
                plt.show()           
                pdb.set_trace()
                '''
                #flag_image_type = cameraInfo_sensitivity.type[i_cam] 
                #cameraInfo_type = cameraInfo_sensitivity[np.where(cameraInfo_sensitivity.type == flag_image_type)]
                #cameraInfo_type = cameraInfo_type.view(np.recarray)
                #i_cam_type = 1+np.where( cameraInfo_type == cameraInfo_sensitivity[i_cam])[0][0] 


                time_info = 't{:03d}_{:02d}'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])
                if not(os.path.isfile(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}.npy'.format(1,i_cam,0,0))): 
                    
                    #load bt and convert to radiance. This could be improvedc in future XX
                    radiance = loadRadiance('MIR', inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo_sensitivity)
                    '''
                    radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,     \
                                               sensor='ITERX',product='Radiance',band='BAND0',\
                                               i_cam=i_cam_type,                              \
                                               vz=cameraInfo_sensitivity.theta[i_cam],        \
                                               va=cameraInfo_sensitivity.phi[i_cam],          \
                                               flag_image_type = flag_image_type)
                    '''
                    #and background radiance from the background simulation 
                    backgrd_radiance = loadRadiance('MIR', inputConfig, root_postproc, FireName, flag_time_bckgrd, i_cam, cameraInfo_sensitivity)
                    '''
                    backgrd_radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,flag_time_bckgrd,    \
                                                           sensor='ITERX',product='Radiance',band='BAND0',\
                                                           i_cam=i_cam_type,                              \
                                                           vz=cameraInfo_sensitivity.theta[i_cam],        \
                                                           va=cameraInfo_sensitivity.phi[i_cam],          \
                                                           flag_image_type = flag_image_type,             )
                    '''
                    if radiance.size != int(cameraInfo_sensitivity.nx[i_cam])*int(cameraInfo_sensitivity.ny[i_cam]) :
                        print ('######## apply crop to DART image ###########')
                        nx_ = int(cameraInfo_sensitivity.nx[i_cam])
                        ny_ = int(cameraInfo_sensitivity.ny[i_cam])
                        radiance            = radiance[:nx_, :ny_]
                        backgrd_radiance            = backgrd_radiance[:nx_, :ny_]

                    if len(np.where( np.isnan(radiance) )[0]) > 0: 
                        print ('######### NaN in radiance are interpolated ################')
                        idx_nan = np.where( np.isnan(radiance) )
                        idx_ok  = np.where( np.logical_not((np.isnan(radiance)) ))
                        radiance[idx_nan] = radiance[idx_ok].mean()
                    
                    if len(np.where( np.isnan(backgrd_radiance) )[0]) > 0: 
                        print ('######### NaN in backgrd_radiance are interpolated ################')
                        idx_nan = np.where( np.isnan(backgrd_radiance) )
                        idx_ok  = np.where( np.logical_not((np.isnan(backgrd_radiance)) ))
                        backgrd_radiance[idx_nan] = backgrd_radiance[idx_ok].mean()
                  

                    # remove the background, here we remove all background, so that radiance is only form fire perturbation
                    # it is a bit different form FRP definition where background is not removed
                    radiance = radiance - backgrd_radiance
                    
                    radiance_raw_nobckgrd = np.copy(radiance)
                    idx = np.where(backgrd_radiance>0)
                    if len(idx[0]) == 0:
                        radiance_bckgrd = 0.
                    else:
                        radiance_bckgrd = backgrd_radiance[idx].mean()
                    
                    #radiance = apply_psf_and_clip(inputConfig.params_sensAna['PSF_sigma'],radiance,radiance_bckgrd)

                    if cameraInfo_sensitivity.type[i_cam] == 'pinhole':
                        #read control point
                        i_cam_type = get_dart_icam(i_cam, cameraInfo_sensitivity) - 1
                        gcp_cam , gcp_world = dart_tools.load_bdf_image_location(inputConfig, run_name, i_cam_type, radiance)
                        for i_pt in range(4):
                            gcp_world[i_pt,:] = gcp_world[i_pt,:] + [diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[0,0],0]
                   
                    elif cameraInfo_sensitivity.type[i_cam] == 'insideScenePinHole':       


                        bbox=camCalcu.getBoundingPolygon(
                            math.radians(cameraInfo_sensitivity.fov[i_cam]),
                            math.radians(cameraInfo_sensitivity.fov[i_cam]),
                            cameraInfo_sensitivity.z[i_cam], 
                            math.radians(0.),
                            math.radians(cameraInfo_sensitivity.theta[i_cam]),
                            math.radians(cameraInfo_sensitivity.phi[i_cam]-180))
                        
                        nx_cam = cameraInfo_sensitivity.sizeX[i_cam]
                        ny_cam = cameraInfo_sensitivity.sizeY[i_cam]

                        gcp_cam = np.array([[nx_cam,ny_cam],[0,ny_cam],[0,0],[nx_cam,0]]) 
                        #gcp_cam = np.array([[nx_cam,0],[nx_cam,ny_cam],[0,ny_cam],[0,0]]) 
                        #gcp_cam = np.array([[0,ny_cam],[0,0],[nx_cam,0],[nx_cam,ny_cam]]) 
                        #gcp_cam = np.array([[nx_cam,ny_cam],[-2,ny_cam],[0,0],[nx_cam,0]]) 
                        gcp_world = []
                        for i, p in enumerate(bbox):
                            gcp_world.append([1*(cameraInfo_sensitivity.x[i_cam]-p.x) + diag_res_cte.grid_e[0,0] ,
                                              1*(cameraInfo_sensitivity.y[i_cam]-p.y) + diag_res_cte.grid_n[0,0],
                                              p.z]) 
                        gcp_world = np.array(gcp_world)
                   
                    #compute homography
                    src_pts = np.dstack((gcp_cam[:,0],gcp_cam[:,1]))
                    src_pts = np.array(src_pts,dtype= np.float32).reshape(-1,1,2)
                    dst_pts = np.dstack((gcp_world[:,0],gcp_world[:,1]))
                    dst_pts = np.array(dst_pts,dtype= np.float32).reshape(-1,1,2)
                    M, mask = cv2.findHomography(src_pts, dst_pts, 0) #cv2.RANSAC,10.0 )
             
                    #get pixel size 
                    pixel_map, pixel_size = fS2D.get_map_size_pixels(radiance,M)
                    
                    psize = dx_diag_res*dy_diag_res
                    
                    #georef image
                    radiance_geo, lut_grid_pixel = fS2D.georef_radiance(radiance, pixel_map, diag_res_cte_large, 0.)
                    
                    #plt.imshow(radiance_geo.T, origin='lower')
                    #plt.show()
                    #pdb.set_trace()
                    
                    #save radiance
                    time_info = 't{:03d}_{:02d}'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])
                    np.save(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}'.format(1,i_cam,0,0),np.array([radiance,backgrd_radiance,radiance_raw_nobckgrd, backgrd_radiance,pixel_size,radiance_geo,psize,M],dtype=object))

                else: 
                    radiance,backgrd_radiance,radiance_raw_nobckgrd,backgrd_radiance,pixel_size,radiance_geo,psize,M = np.load(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}.npy'.format(1,i_cam,0,0),allow_pickle=True)
                    idx = np.where(backgrd_radiance>0)
                    if len(idx[0]) == 0:
                        radiance_bckgrd = 0.
                    else:
                        radiance_bckgrd = backgrd_radiance[idx].mean()
                
                #compute direct FRP
                frp_modelled =  old_div((radiance) * ( pixel_size * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW 

                '''
                plt.switch_backend('Qt5Agg')
                ax = plt.subplot(121)
                ax.imshow(radiance.T, origin='lower')
                ax = plt.subplot(122)
                ax.imshow(radiance_geo.T, origin='lower')
                plt.show()
                pdb.set_trace()
                '''

                #compute modelled FRP
                frp_geo_modelled =  old_div((radiance_geo) * (psize * boltzmann_constant),fit_planck_constant) * 1.e-3 #kMW 
               
                if flag_time_bckgrd == -3 : # we are in test mode 
                    #print('FRP cam nadir', i_cam)
                    print( 'FRP={:.3f} MW  |  relative error = {:.3f} %'.format(frp_modelled.sum() * 1.e-3,  old_div(( frp_modelled.sum()*1.e-3 - FRP_expected),FRP_expected) * 100) )
                    print('')
                    
                    nx_, ny_ = radiance.shape
                    bt_f = spectralTools.planck_temperature(np.array([3.9]*(nx_*ny_)),(radiance +  backgrd_radiance).flatten()).reshape(nx_,ny_)
                    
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
                    mpl.rcParams['figure.subplot.left'] = .05
                    mpl.rcParams['figure.subplot.right'] = .92
                    mpl.rcParams['figure.subplot.top'] = .93
                    mpl.rcParams['figure.subplot.bottom'] = .05
                    mpl.rcParams['figure.subplot.hspace'] = 0.1
                    mpl.rcParams['figure.subplot.wspace'] = 0.18

                    fig = plt.figure(figsize=(14,6))
                    
                    ax = plt.subplot(121)
                    im = ax.imshow(bt_f.T,origin='lower',interpolation='nearest',vmin=0,vmax=900)
                    ax.xaxis.set_ticklabels([])
                    ax.yaxis.set_ticklabels([])
                    if frp_modelled.sum() > 1.e3:
                        ax.set_title('FRP = {:4.1f}MW - error = {:2.1f}\%'.format(frp_modelled.sum() * 1.e-3, old_div(( frp_modelled.sum()*1.e-3 - FRP_expected),FRP_expected) * 100))
                    else:
                        ax.set_title('FRP = {:.2f}W - error = {:2.1f}\%'.format(frp_modelled.sum(), old_div(( frp_modelled.sum()*1.e-3 - FRP_expected),FRP_expected) * 100))

                    divider = make_axes_locatable(ax)
                    cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                    cbar = fig.colorbar(im ,cax = cbaxes)
                    cbar.set_label('Brightness Temperature (K)',labelpad=10)

                    ax = plt.subplot(122)
                    idx=np.where(bt_f>700)
                    vmin = pixel_size[idx].min()
                    vmax = pixel_size[idx].max()
                    if old_div(abs(vmax-vmin),vmin) < .01 :
                        vmax = vmin + 1.
                    im = ax.imshow(np.ma.masked_where(radiance<700,pixel_size).T,origin='lower',interpolation='nearest',vmin=vmin, vmax=vmax )
                    ax.xaxis.set_ticklabels([])
                    ax.yaxis.set_ticklabels([])
                    ax.set_title(r'vz={:3.1f}$^o$ - va={:3.1f}$^o$'.format( cameraInfo_sensitivity.theta[i_cam], cameraInfo_sensitivity.phi[i_cam]) )
                    divider = make_axes_locatable(ax)
                    cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                    cbar = fig.colorbar(im ,cax = cbaxes)
                    cbar.set_label(r'pixel size ($m^2$)', labelpad=10)

                    fig.savefig(SensAna_outDir_imageTest+'test_geoMetry_vz{:02d}_va{:03d}.png'.format(int(cameraInfo_sensitivity.theta[i_cam]), int(cameraInfo_sensitivity.phi[i_cam])) )
                    plt.close(fig)

                #print '' 
                #print 'FRP form bt'
                #bt_f = fS2D.planck_temperature(np.array([3.9]*(nx*ny)),(radiance +  backgrd_radiance).flatten()).reshape(nx,ny)
                #bt_b = fS2D.planck_temperature(np.array([3.9]*(nx*ny)),(            backgrd_radiance).flatten()).reshape(nx,ny)
                #print 1.e-6 * boltzmann_constant * ((bt_f**4) * pixel_size).sum(), \
                #      1.e-6 * boltzmann_constant * ((bt_b**4) * pixel_size).sum()
                #print 1.e-6 * boltzmann_constant * ((bt_f**4 - bt_b**4) * pixel_size).sum()
               
                #ax = plt.subplot(121)
                #ax.imshow(bt_f.T,origin='lower')
                #ax = plt.subplot(122)
                #ax.imshow(bt_b.T,origin='lower')
                #plt.show()


                #need to get fit_planck_constant for DART
                #pdb.set_trace()

                #val
                FRP_cam[i_cam,0,0,0] = frp_modelled .sum() * 1.e-3 # MW
                FRP_cam[i_cam,0,1,0] = frp_geo_modelled .sum() * 1.e-3 # MW
                #std
                FRP_cam[i_cam,0,0,1] = 0 
                FRP_cam[i_cam,0,1,1] = 0 

                
                if flag_plot_bt:
                    nx_,ny_ = radiance_geo.shape
                    temp_ = spectralTools.planck_temperature(np.array([3.9]*(nx_*ny_)),radiance_geo.flatten()).reshape(nx_,ny_)
                    if vmin_bt is None: 
                        vmin_bt = temp_[np.where(temp_>0)].min()
                        vmax_bt = temp_[np.where(temp_>0)].max()
        
                    #and plot georef BT
                    fig = plt.figure()
                    ax = plt.subplot(111)
                    im = ax.imshow(np.ma.masked_where(temp_==0,temp_).T,origin='lower', vmin=vmin_bt, vmax=vmax_bt )
                    divider = make_axes_locatable(ax)
                    cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                    cbar = fig.colorbar(im ,cax = cbaxes)
                    cbar.set_label('Brightness Temperature (K)',labelpad=10)
                    fig.savefig(SensAna_outDir_data+'res{:03d}/bt_'.format(1)+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}.png'.format(1,i_cam,0,0))
                    plt.close(fig)


                #print FRP_cam[0,i_cam,0], FRP_cam[0,i_cam,1]
              
                #degrade resolution for each image and compute frp again
                #--------
                #radiance = radiance_saved[i_cam]
                #M = homography_matrix_saved[i_cam]
            
                for i_ratio, ratio_reso in enumerate(ratio_reso_sens[1:]):
            
                    ensure_dir(SensAna_outDir_data + '/res{:03d}/'.format(ratio_reso))

                    #if ratio_reso < 81:
                    #    continue 
                    #print '   ', ratio_reso
                    pixel_map_extended, pixel_size_extended = fS2D.get_map_size_pixels(np.zeros(radiance.shape) , M , extra_layer=ratio_reso)
                    
                    #get all combinaison of shift of the the new res frame over the raw frame
                    i_shift, j_shift = np.meshgrid(np.arange(old_div(ratio_reso,2)+1),np.arange(old_div(ratio_reso,2)+1))
                    i_shift = i_shift.T
                    j_shift = j_shift.T
                    all_possible_shift = np.dstack((i_shift.flatten(),j_shift.flatten()))[0]
                    #restric shift to some level prescribed in the namelist
                    index_shift = np.arange(len(all_possible_shift))
                    np.random.shuffle(index_shift)
                    all_possible_shift = all_possible_shift[ index_shift[:inputConfig.params_sensAna['limitNbre_shift'] ] ]

                    args = [];  args_all = []
                    for shift in all_possible_shift:
                        args_all.append([inputConfig.params_sensAna['PSF_sigma'], ratio_reso, shift, radiance_raw_nobckgrd, radiance_bckgrd, pixel_map_extended, pixel_size_extended, M, \
                                     diag_res_cte_large, cameraInfo_sensitivity[i_cam]])
                  
                        if not(os.path.isfile(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}.npy'.format(ratio_reso,i_cam,shift[0],shift[1]))):
                            args.append([inputConfig.params_sensAna['PSF_sigma'], ratio_reso, shift, radiance_raw_nobckgrd, radiance_bckgrd, pixel_map_extended, pixel_size_extended, M, \
                                     diag_res_cte_large, cameraInfo_sensitivity[i_cam]])
                   
                    flag_parallel_here = True
                    if flag_parallel_here: 
                        # set up a pool to run the parallel processing
                        cpus = multiprocessing.cpu_count() 
                        pool = multiprocessing.Pool(processes=cpus)

                        # then the map method of pool actually does the parallelisation  
                        results = pool.map(func_star_get_FRP_from_camera_res_shift_selection, args)
                        pool.close()
                        pool.join()

                        for i_res, result in enumerate(results):
                            
                            radiance_new_res     = result[0]
                            new_pixel_size       = result[1]
                            radiance_new_res_geo = result[2]
                            psize = dx_diag_res * dy_diag_res
                            #save radiance
                            time_info = 't{:03d}_{:02d}'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])
                            np.save(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}'.format(ratio_reso,i_cam,args[i_res][2][0],args[i_res][2][1]),\
                                                                                                              np.array([radiance_new_res,new_pixel_size,radiance_new_res_geo,psize],dtype=object))
                    else:
                        for arg in args:
                            result = func_star_get_FRP_from_camera_res_shift_selection(arg)
                
                            radiance_new_res     = result[0]
                            new_pixel_size       = result[1]
                            radiance_new_res_geo = result[2]
                            psize = dx_diag_res * dy_diag_res
                            #save radiance
                            time_info = 't{:03d}_{:02d}'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])
                            np.save(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}'.format(ratio_reso,i_cam,arg[2][0],arg[2][1]),\
                                                                                                              np.array([radiance_new_res,new_pixel_size,radiance_new_res_geo,psize], dtype=object))

                    FRP_cam_shift_raw = []
                    FRP_cam_shift_geo = []
                    for arg in args_all:
                        radiance_new_res, new_pixel_size, radiance_new_res_geo, psize = \
                            np.load(SensAna_outDir_data+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}.npy'.format(ratio_reso,i_cam,arg[2][0],arg[2][1]),allow_pickle=True)

                        frp_modelled_new_res =  old_div((radiance_new_res) * (new_pixel_size * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW
                        frp_geo_modelled_new_res =  old_div((radiance_new_res_geo) * (psize * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW

                        FRP_cam_shift_raw.append(frp_modelled_new_res.sum()*1.e-3)          # MW
                        FRP_cam_shift_geo.append(frp_geo_modelled_new_res.sum()*1.e-3)      # MW
                        
                        if flag_plot_bt:
                            nx_,ny_ = radiance_new_res_geo.shape
                            temp_ = spectralTools.planck_temperature(np.array([3.9]*(nx_*ny_)),radiance_new_res_geo.flatten()).reshape(nx_,ny_)
                            #and plot georef BT
                            fig = plt.figure()
                            ax = plt.subplot(111)
                            im = ax.imshow(np.ma.masked_where(temp_==0,temp_).T,origin='lower', vmin=vmin_bt, vmax=vmax_bt )
                            #im = ax.imshow(fS2D.planck_temperature(np.array([3.9]*(nx_*ny_)),radiance_new_res_geo.flatten()).reshape(nx_,ny_).T,origin='lower', vmin=vmin_bt, vmax=vmax_bt)
                            divider = make_axes_locatable(ax)
                            cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                            cbar = fig.colorbar(im ,cax = cbaxes)
                            cbar.set_label('Brightness Temperature (K)',labelpad=10)
                            fig.savefig(SensAna_outDir_data+'/res{:03d}/bt_'.format(ratio_reso)+time_info+'_res{:03d}_icam{:03d}_shiftx{:03d}y{:03d}.png'.\
                                                                                  format(ratio_reso,i_cam,arg[2][0],arg[2][1]))
                            plt.close(fig)
                    

                    FRP_cam_shift_raw = np.array(FRP_cam_shift_raw)
                    FRP_cam_shift_geo = np.array(FRP_cam_shift_geo)

                    #val
                    FRP_cam[i_cam,i_ratio+1,0,0] = FRP_cam_shift_raw.mean()
                    FRP_cam[i_cam,i_ratio+1,1,0] = FRP_cam_shift_geo.mean()
                    #std
                    FRP_cam[i_cam,i_ratio+1,0,1] = FRP_cam_shift_raw.std()
                    FRP_cam[i_cam,i_ratio+1,1,1] = FRP_cam_shift_geo.std()

                    print('icam={:02d} res ratio={:03d} FRP_raw={:.4f} FRP_raw_res={:.4f} -- FRP_geo={:.4f} FRP_geo_res={:.4f}  (MW)'.format(i_cam, ratio_reso, FRP_cam[i_cam,0,0,0],  FRP_cam[i_cam,i_ratio+1,0,0], FRP_cam[i_cam,0,1,0],  FRP_cam[i_cam,i_ratio+1,1,0]))
                    
                    #if np.isnan(FRP_cam[i_cam,0,0,0]) : pdb.set_trace()

                    #if (FRP_cam[i_cam,i_ratio+1,0,0]-FRP_cam[i_cam,0,0,0])/FRP_cam[i_cam,0,0,0] > .05:  #  
                    #    plt.plot(FRP_cam_shift_raw)
                    #    plt.axhline(y=FRP_cam[i_cam,0,0,0])
                    #    plt.show()
                    #    pdb.set_trace()
                    # this would be check with a map of FRP_mir/FRP_mir_nadir

                    #ax = plt.subplot(121)
                    #ax.imshow(frp_geo_modelled_new_res.T,origin='lower',interpolation='nearest')
                    #ax = plt.subplot(122)
                    #ax.imshow(frp_geo_modelled.T,origin='lower',interpolation='nearest')
                    #plt.show()

                    #ax = plt.subplot(131)
                    #ax.imshow(np.ma.masked_where(radiance<0, radiance).T,origin='lower',interpolation='nearest')
                    #ax = plt.subplot(132)
                    #ax.imshow(np.ma.masked_where(radiance_new_res<0,radiance_new_res).T,origin='lower',interpolation='nearest')
                    #ax = plt.subplot(133)
                    #ax.imshow(radiance_new_res_geo.T,origin='lower',interpolation='nearest')
                    #plt.show()
                    

                    #print radiance.sum()
                    #print radiance_geo_saved[i_cam].sum()
                    #print radiance_new_res.sum() * ratio_reso**2
                    #print radiance_new_res_geo.sum()
                    #print ''
                    #pdb.set_trace()

            return [FRP_true,FRP_cam], []  # sens, oneImage


        else: 
            #
            #compute and plot frp for single image
            #  
            if (flag_model_obs == 'Obs') :
                #only one camera setup in the run_name simulation
                i_cam = 0
                
                flag_image_type = cameraInfo.type[i_cam]
                vz = cameraInfo.theta[i_cam]
                va = cameraInfo.phi[i_cam]
                cameraInfo_type = cameraInfo[np.where(cameraInfo.type == flag_image_type)]
                cameraInfo_type = cameraInfo_type.view(np.recarray)
                i_cam_type = 1+np.where( cameraInfo_type == cameraInfo)[0][0] 

                #load radiance
                radiance = loadRadiance('MIR', inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo)
                
                #radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,\
                #                                       sensor='ITERX',product='Radiance',band='BAND0',\
                #                                       i_cam=i_cam_type,                           \
                #                                       vz=vz,  \
                #                                       va=va,    \
                #                                       flag_image_type = flag_image_type)
                #radiance = radiance.Radiance
                idx = np.where(radiance>0)
                radiance_bckgrd = np.median(radiance[idx])
                idx = np.where(radiance<radiance_bckgrd)
                radiance[idx] = radiance_bckgrd

                #read control point
                gcp_cam , gcp_world = dart_tools.load_bdf_image_location(inputConfig, run_name, i_cam, radiance)
                for i_pt in range(4):
                    gcp_world[i_pt,:] = gcp_world[i_pt,:] + [diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[0,0],0]
                
                #compute homography matrix
                src_pts = np.dstack((gcp_cam[:,0],gcp_cam[:,1]))
                src_pts = np.array(src_pts,dtype= np.float32).reshape(-1,1,2)
                dst_pts = np.dstack((gcp_world[:,0],gcp_world[:,1]))
                dst_pts = np.array(dst_pts,dtype= np.float32).reshape(-1,1,2)
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)

                #get pixel size and compute direct FRP
                pixel_map, pixel_size = fS2D.get_map_size_pixels(radiance,M)
                frp_modelled =  old_div((radiance-radiance_bckgrd) * ( pixel_size * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW 
                
                #georef image and compute modelled FRP
                radiance_geo, lut_grid_pixel = fS2D.georef_radiance(radiance,pixel_map,diag_res_cte,radiance_bckgrd)
                psize = dx_diag_res*dy_diag_res
                frp_geo_modelled =  old_div((radiance_geo-radiance_bckgrd) * (psize * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW 
                
                #compute modelled filtered FRP
                radiance_f = apply_filter_clip_2_model_radiance(inputConfig, time_ff, time_saved, MIRname_saved, root_postproc, radiance)
                radiance_f_geo, lut_grid_pixel = fS2D.georef_radiance(radiance_f,pixel_map,diag_res_cte,radiance_bckgrd)
                frp_modelled_f =     old_div((radiance_f    - radiance_f.min() )         * (pixel_size * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW
                frp_geo_modelled_f = old_div((radiance_f_geo- radiance_f_geo.min()) * (psize      * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW

                #sum up frp over the whole image
                frp_modelled_tot     = frp_modelled.sum() * 1.e-3 # MW
                frp_modelled_f_tot = frp_modelled_f.sum() * 1.e-3 # MW
                frp_geo_modelled_tot = frp_geo_modelled .sum() * 1.e-3 # MW
                frp_geo_modelled_f_tot = frp_geo_modelled_f .sum() * 1.e-3 # MW

                #load georef observed FRP as same resolution
                idx_MirFrame = np.abs(time_saved- time_ff).argmin()
                #MIRname_nbre  = int(MIRname_saved[idx_MirFrame][3:])
                #geo_file_ = MIRname_saved[idx_MirFrame]
                #time_out, frp_geo_obs, temp_geo_obs, frp_raw_obs, temp_raw_obs  = np.load(geo_file_, allow_pickle=True, encoding='latin1')
                
                frp_ts   = np.load(root_postproc+inputConfig.params_2DFS['dir_FRP']+inputConfig.params_2DFS['fire_name']+'_frp_timeSeries.npy');   frp_ts=frp_ts.view(np.recarray)
                frp2d_ts = np.load(root_postproc+inputConfig.params_2DFS['dir_FRP']+inputConfig.params_2DFS['fire_name']+'_frp2d_timeSeries.npy'); frp2d_ts=frp2d_ts.view(np.recarray)
                
                frp_obs_tot = frp_ts.value[np.abs(frp_ts.time-time_ff).argmin()]
                frp_geo_obs = frp2d_ts.value[:,:,np.abs(frp_ts.time-time_ff).argmin()]

                frp_obs_sameReso = toolsORC.downgrade_resolution_4nadir(frp_geo_obs, diag_res_cte.shape, flag_interpolation='sum')
               
                frp_modelled = np.ma.masked_where(np.isnan(frp_modelled),frp_modelled)

                #plot georef frp
                mpl.rcParams['text.usetex'] = True
                mpl.rcParams['font.family'] = 'Comic Sans MS'
                mpl.rcParams['axes.linewidth'] = 1
                mpl.rcParams['axes.labelsize'] = 14.
                mpl.rcParams['font.size'] = 14.
                mpl.rcParams['xtick.labelsize'] = 18.
                mpl.rcParams['ytick.labelsize'] = 18.
                mpl.rcParams['figure.subplot.left'] = .1
                mpl.rcParams['figure.subplot.right'] = .9
                mpl.rcParams['figure.subplot.top'] = .95
                mpl.rcParams['figure.subplot.bottom'] = .1
                mpl.rcParams['figure.subplot.hspace'] = 0.05
                #mpl.rcParams['figure.subplot.wspace'] = 0.05

                fig = plt.figure(figsize=(12,6))
                frpmin = min([frp_modelled.min(), frp_obs_sameReso.min()])
                frpmax = 60 #.6*max([frp_modelled.max(), frp_obs_sameReso.max()])
               
                iimin,iimax = np.where(diag_res_cte.plotMask==2)[0].min(), np.where(diag_res_cte.plotMask==2)[0].max()
                jjmin,jjmax = np.where(diag_res_cte.plotMask==2)[1].min(), np.where(diag_res_cte.plotMask==2)[1].max()

                #modelled frp
                ax = plt.subplot(121)
                ax.imshow(frp_geo_modelled[iimin:iimax,jjmin:jjmax].T,origin='lower',interpolation='nearest',vmin=frpmin,vmax=frpmax)
                ax.set_title('modelled FRP')
                ax.set_axis_off()
                
                #obs frp
                ax = plt.subplot(122)
                im = ax.imshow(frp_obs_sameReso[iimin:iimax,jjmin:jjmax].T,origin='lower',interpolation='nearest', vmin=frpmin, vmax=frpmax)
                ax.set_title('observed FRP same resolution')
                ax.set_axis_off()

                #colorbar
                cbaxes = fig.add_axes([0.25, 0.07, 0.5, 0.03])
                cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
                cbar.set_label('FRP (kW)', labelpad=-30, x=1.1)
                
                #add time
                fig.text(0.1,0.07,'t={:5.2f} s'.format(time_ff))
               
                fig.savefig(image_outDir+'OneImage/frp_modelled_observed_t_{:03d}_{:02d}_s'.\
                                          format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ))
                plt.close(fig)

            else: 
                #for purelly modelled image
                ###########################

                if (inputConfig.params_DART['flag_model_image']) :  # access to pinhole
                
                    for i_cam in range(len(cameraInfo)):
                        
                        print('## camera{:03d}'.format(i_cam))
                         
                        '''
                        flag_image_type = cameraInfo.type[i_cam] #'camera'
                        vz = cameraInfo.theta[i_cam]
                        va = cameraInfo.phi[i_cam] if ('insideScene' not in flag_image_type) else 360-cameraInfo.phi[i_cam]
                        
                        flag_image_type = cameraInfo.type[i_cam] 
                        cameraInfo_type = cameraInfo[np.where(cameraInfo.type == flag_image_type)]
                        cameraInfo_type = cameraInfo_type.view(np.recarray)
                        i_cam_type = 1+np.where( cameraInfo_type == cameraInfo[i_cam])[0][0] 
                        '''
                        
                        if 'LWIR' in get_camera_mode(cameraInfo, i_cam): continue
                       
                        print('plot BT')
                        #plot bt
                        #########

                        #load bt
                        #i_cam_ = get_dart_icam(i_cam, cameraInfo) - 1
                        bt = loadBT('MIR', inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo)
                        
                        #plot bt
                        mpl.rcParams['text.usetex'] = True
                        mpl.rcParams['font.family'] = 'Comic Sans MS'
                        mpl.rcParams['axes.linewidth'] = 1
                        mpl.rcParams['axes.labelsize'] = 14.
                        mpl.rcParams['font.size'] = 14.
                        mpl.rcParams['xtick.labelsize'] = 18.
                        mpl.rcParams['ytick.labelsize'] = 18.
                        mpl.rcParams['figure.subplot.left'] = .05
                        mpl.rcParams['figure.subplot.right'] = .9
                        mpl.rcParams['figure.subplot.top'] = .93
                        mpl.rcParams['figure.subplot.bottom'] = .1
                        mpl.rcParams['figure.subplot.hspace'] = 0.05
                        #mpl.rcParams['figure.subplot.wspace'] = 0.05

                        fig = plt.figure(figsize=(9,6))
                      
                        nx_,ny_ = bt.shape
                        btmin = 300. 
                        btmax = 1300. #bt[np.where(np.isnan(bt)==False)].max()

                        #modelled bt
                        ax = plt.subplot(111)
                        divider = make_axes_locatable(ax)
                        cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
                        im = ax.imshow(bt.T,origin='lower',interpolation='nearest',vmin=btmin,vmax=btmax,cmap=cm.gnuplot2)
                        ax.set_axis_off()
                        ax.set_aspect('equal')

                        #colorbar
                        cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
                        cbar.set_label('MIR BT (K)')
                        
                        #add time
                        ax.set_title('t={:5.2f} s'.format(time_ff))
                        
                        fig.savefig(image_outDir+'OneImage/camera{:03d}/btDART_mir_modelled_t_{:03d}_{:02d}_s'.\
                                                  format(i_cam,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ))
                        plt.close(fig)
                    
                        #and save npy
                        np.save(image_outDir+'OneImage/camera{:03d}/data_btDART_mir_modelled_t_{:03d}_{:02d}_s'.\
                                                  format(i_cam,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ),
                                bt)



                        if 'pinhole' not in cameraInfo.type[i_cam] : continue

                        #load radiance
                        radiance = loadRadiance('MIR', inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo)
                        
                        #background radiance from background temperature
                        #idx = np.where(radiance>0)                 #OLD method
                        #radiance_bckgrd = np.median(radiance[idx])
                        radiance_bckgrd = spectralTools.planck_radiance(np.array([3.9]),np.array([inputConfig.params_3DFS['T_ambient']+273.14]))[0]
                        
                        #compute bt
                        nx_,ny_ = radiance.shape
                        try:
                            bt = spectralTools.planck_temperature(np.array([3.9]*(nx_*ny_)),radiance.flatten()).reshape(nx_,ny_)
                        except: 
                            pdb.set_trace()
                        #to avoid negative radiance.
                        radiance[np.where(np.isnan(radiance))] = radiance_bckgrd
                        idx = np.where(radiance<=radiance_bckgrd)
                        radiance[idx] = radiance_bckgrd
                        print('Compute FRP:')
                        print('  {:.2f} % of the image get a clip on radiance to avoid <0 FRP'.format( 100*len(idx[0])/radiance.size )          )
                       
                        idx_ = np.where((bt>0)&(bt<=inputConfig.params_3DFS['T_ambient']+273.14))
                        if len(idx_[0])>0: 
                            print('  background temperature is {:.2f} K'.format(inputConfig.params_3DFS['T_ambient']+273.14)                  ) 
                            print('  clipped temperature is {:.2f} K +/- sigma={:.2f}'.format(bt[idx_].mean(), bt[idx_].std())) 
                        else: 
                            print ('all pixel with bt > background, rad_background = ', radiance_bckgrd)
                        

                            
                        #plot Ortho rectified image

                        #read control point
                        try:
                            i_cam_type = get_dart_icam(i_cam, cameraInfo) - 1
                            gcp_cam , gcp_world = dart_tools.load_bdf_image_location(inputConfig, run_name, i_cam_type, radiance)
                        except: 
                            pdb.set_trace()
                        for i_pt in range(4):
                            gcp_world[i_pt,:] = gcp_world[i_pt,:] + [diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[0,0],0]

                        #compute homography matrix
                        src_pts = np.dstack((gcp_cam[:,0],gcp_cam[:,1]))
                        src_pts = np.array(src_pts,dtype= np.float32).reshape(-1,1,2)
                        dst_pts = np.dstack((gcp_world[:,0],gcp_world[:,1]))
                        dst_pts = np.array(dst_pts,dtype= np.float32).reshape(-1,1,2)
                        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)

                        try:
                            #get pixel size and compute direct FRP
                            pixel_map, pixel_size = fS2D.get_map_size_pixels(radiance,M)
                            frp_modelled =  old_div((radiance-radiance_bckgrd) * ( pixel_size * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW 
                            #georef image and compute modelled FRP
                            radiance_geo, lut_grid_pixel = fS2D.georef_radiance(radiance,pixel_map,diag_res_cte,radiance_bckgrd)
                            psize = dx_diag_res*dy_diag_res
                            frp_geo_modelled =  old_div((radiance_geo-radiance_bckgrd) * (psize * boltzmann_constant),fit_planck_constant)*1.e-3  # kW 
                           
                            #sum up frp over the whole image
                            frp_modelled_tot     = frp_modelled.sum() * 1.e-3 # MW
                            frp_geo_modelled_tot = frp_geo_modelled .sum() * 1.e-3 # MW
                            
                            frp_modelled_f_tot = -999; frp_obs_tot = -999
                       
                            print ('FRP = {:.4f} MW'.format(frp_modelled_tot)) 
                            #plot georef bt
                            mpl.rcParams['text.usetex'] = True
                            mpl.rcParams['font.family'] = 'Comic Sans MS'
                            mpl.rcParams['axes.linewidth'] = 1
                            mpl.rcParams['axes.labelsize'] = 14.
                            mpl.rcParams['font.size'] = 14.
                            mpl.rcParams['xtick.labelsize'] = 18.
                            mpl.rcParams['ytick.labelsize'] = 18.
                            mpl.rcParams['figure.subplot.left'] = .1
                            mpl.rcParams['figure.subplot.right'] = .9
                            mpl.rcParams['figure.subplot.top'] = .95
                            mpl.rcParams['figure.subplot.bottom'] = .1
                            mpl.rcParams['figure.subplot.hspace'] = 0.05
                            #mpl.rcParams['figure.subplot.wspace'] = 0.05

                            fig = plt.figure(figsize=(9,6))
                          
                            nx_,ny_ = radiance_geo.shape
                            bt_modelled = spectralTools.planck_temperature(np.array([3.9]*(nx_*ny_)),radiance_geo.flatten()).reshape(nx_,ny_)
                            btmin = bt_modelled[np.where(np.isnan(bt_modelled)==False)].min() 
                            #btmax = max(400.,bt_modelled.max())
                            btmax = min([ bt_modelled[np.where(np.isnan(bt_modelled)==False)].max(), 1000 ])

                            #modelled frp
                            ax = plt.subplot(111)
                            im = ax.imshow(bt_modelled.T,origin='lower',interpolation='nearest',vmin=btmin,vmax=btmax,cmap=cm.gnuplot2)
                            ax.set_axis_off()
                            
                            #colorbar
                            cbaxes = fig.add_axes([.85, 0.15, 0.03, 0.7])
                            cbar = fig.colorbar(im,orientation='vertical',cax = cbaxes)
                            cbar.set_label('MIR BT (K)')
                            
                            #add time
                            fig.text(0.82,0.9,'t={:5.2f} s'.format(time_ff))
                           
                            fig.savefig(image_outDir+'OneImage/camera{:03d}/bt_mir_ortho_t_{:03d}_{:02d}_s'.\
                                                      format(i_cam,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ))
                            plt.close(fig)
                        
                            #and save npy
                            np.save(image_outDir+'OneImage/camera{:03d}/data_bt_mir_ortho_t_{:03d}_{:02d}_s'.\
                                                      format(i_cam,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ),
                                    bt_modelled)

                        except: 
                            print('#####################')
                            print('WAITING FOR PROJECTION TO BE CORRECTED')
                            print('#####################')
                            pdb.set_trace()

                       


                else: # use orthonormal image

                    cameraInfo = np.array([(-999,-999,-999)],dtype=np.dtype([('phi',float),('theta',float),('type','<20U')]))
                    cameraInfo = cameraInfo.view(np.recarray)
                    i_cam = 0
                    cameraInfo.type[i_cam]  = 'direction'
                    cameraInfo.theta[i_cam] = 0        
                    cameraInfo.phi[i_cam]   = 0

                    #flag_image_type = 'direction'
                    #vz = 0.
                    #va = 0.
                    #only one camera setup in the run_name simulation

                    #load radiance
                    radiance = loadRadiance('MIR', inputConfig, root_postproc, FireName, time_ff, i_cam, cameraInfo)
                    
                    idx = np.where(radiance>0)
                    radiance_bckgrd = np.median(radiance[idx])
                    idx = np.where(radiance<radiance_bckgrd)
                    radiance[idx] = radiance_bckgrd

                    #get pixel size and compute direct FRP
                    dx_ =  dart_out.x[1,0]-dart_out.x[0,0]; dy_ =  dart_out.y[0,1]-dart_out.y[0,0]
                    frp_modelled =  old_div((radiance-radiance_bckgrd) * ( (dx_* dy_) * boltzmann_constant),fit_planck_constant) * 1.e-3 # kW 

                    #load fire scene 2d
                    time_out, fireScene2D = np.load( root_postproc + inputConfig.params_2DFS['dir_MIR'] + '/' + 'fireScene_'  + \
                                                     inputConfig.params_2DFS['cameraName'] + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ) ) 
                    if time_ff != time_out:
                        pdb.set_trace()

                    #plot georef frp
                    mpl.rcParams['text.usetex'] = True
                    mpl.rcParams['font.family'] = 'Comic Sans MS'
                    mpl.rcParams['axes.linewidth'] = 1
                    mpl.rcParams['axes.labelsize'] = 14.
                    mpl.rcParams['font.size'] = 14.
                    mpl.rcParams['xtick.labelsize'] = 18.
                    mpl.rcParams['ytick.labelsize'] = 18.
                    mpl.rcParams['figure.subplot.left'] = .1
                    mpl.rcParams['figure.subplot.right'] = .9
                    mpl.rcParams['figure.subplot.top'] = .95
                    mpl.rcParams['figure.subplot.bottom'] = .1
                    mpl.rcParams['figure.subplot.hspace'] = 0.05
                    #mpl.rcParams['figure.subplot.wspace'] = 0.05

                    fig = plt.figure(figsize=(10,5))
                    frpmin = frp_modelled.min()
                    frpmax = frp_modelled.max()
                    
                    #modelled frp
                    ax = plt.subplot(111)
                    im = ax.imshow(np.ma.masked_where((frp_modelled==0) | (diag_res_cte.plotMask!=2) ,frp_modelled),interpolation='nearest',vmin=frpmin,vmax=frpmax)
                    
                    #plot fire front
                    #ax.imshow(np.ma.masked_where(fireScene2D['front'] == fireScene2D['front'].min(),fireScene2D['front']),interpolation='nearest', cmap=cm.Greys)
                    
                    ax.set_title('modelled FRP')
                    ax.set_axis_off()
                    
                    #colorbar
                    cbaxes = fig.add_axes([0.25, 0.07, 0.5, 0.03])
                    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
                    cbar.set_label('FRP (kW)', labelpad=-30, x=1.15)
                    
                    #add time
                    fig.text(0.05,0.07,'t={:5.2f} s'.format(time_ff))
                  
                    fig.savefig(image_outDir+'OneImage/frp_modelled_t_{:03d}_{:02d}_s'.\
                                              format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ))
                    plt.close(fig)
           
                    frp_modelled_tot   = frp_modelled .sum() * 1.e-3 # MW
                    frp_modelled_f_tot = -999.
                    frp_obs_tot        = -999.


            return [], [frp_modelled_tot, frp_modelled_f_tot, frp_obs_tot] # sens, oneImage


###########################################
def compute_radiometerFlux(inputConfig, root_postproc, FireName, time_requested):
    
    DARTimageflag = '{:s}_'.format(inputConfig.params_DART['dart_config_bands']) \
                    if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''

    run_name_original = '{:s}t_{:03d}_{:02d}_s'.format(DARTimageflag, *np.array(math.modf(round(time_requested,2))*np.array([100,1]),dtype=np.int)[::-1])
    run_name = run_name_original.replace('{:s}t_'.format(DARTimageflag),FireName+'_')
    
    #load bands
    with open(DART_LOCAL+'simulations/'+run_name+'/'+'output/simulation.properties.txt','r') as f:
        simuprops = f.readlines()
    bandnum = []
    bandmin = []
    bandmax = []
    for line in simuprops:
        if 'lambdaMin' in line:
            bandnum.append(int(line.split('.')[1].replace('band','')))
            bandmin.append(float(line.split(':')[1]))
        if len(bandnum)>0:
            if 'dart.band{:d}.lambdaMax'.format(bandnum[-1]) in line:
                bandmax.append(float(line.split(':')[1]))
    bandnum = np.array(bandnum)
    bandmin = np.array(bandmin)
    bandmax = np.array(bandmax)
    nbreBand = len(bandnum)
    
    #load camera info
    if os.path.isfile(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy'):
        cameraInfo = np.load(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy')
        cameraInfo = cameraInfo.view(np.recarray)
    else:
        cameraInfo = None
    
    vz_arr = cameraInfo.theta
    va_arr = 360-cameraInfo.phi
    camtype = cameraInfo.type
    flag_fisheye = []
    for camtype_ in camtype:
        if 'insideSceneFishEye' in camtype_:
            flag_fisheye.append(True)
        else:
            flag_fisheye.append(False)

    output = []
    i_cam_fish = 0
    for i_cam, [vz_,va_,flag_] in enumerate(zip(vz_arr,va_arr,flag_fisheye)):
        if not(flag_): continue
        #i_cam_type = 2
        flag_image_type = cameraInfo.type[i_cam]
        
        qr_lambda = []
        lambda_arr = []
        dlambda_arr= []
        for iband in range(nbreBand):
            '''
            radiance_bckgd = dart_tools.load_DART_output(inputConfig,root_postproc,FireName+'_bckgd',time_ff,\
                               sensor='ITERX',product='Radiance',band='BAND{:d}'.format(iband),\
                               i_cam=i_cam_type,                                               \
                               vz=vz,                                                          \
                               va=va,                                                          \
                               flag_image_type = flag_image_type                               )
            '''
            radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_requested,\
                               sensor='ITERX',product='Radiance',band='BAND{:d}'.format(iband),\
                               i_cam=i_cam,                                               \
                               vz=vz_,                                                          \
                               va=va_,                                                          \
                               flag_image_type = flag_image_type                               )

            pixelmask = np.zeros(radiance.shape)
            dx = 1./radiance.shape[0]
            nx = radiance.shape[0] # image is a square
            imgPxCoord = np.dstack(np.meshgrid(np.arange(dx/2,nx),np.arange(dx/2,nx)))
            imgCtCoord = [imgPxCoord[int(nx/2),int(nx/2),0], imgPxCoord[int(nx/2),int(nx/2),1]]
            pixelmask = np.where( np.linalg.norm(imgPxCoord-imgCtCoord, axis=2)>int(nx/2), 0, 1)

            if iband==0: 
                mask = np.where( (radiance)!=0,1,0)
                #mask_bckgd = np.where( (radiance_bckgd)!=0,1,0)
                costheta = lambertianEqual.pixelViewAngleFromFisheye(nx)
            dlambda_arr.append((bandmax[iband]-bandmin[iband]))
            lambda_arr.append(bandmin[iband]+dlambda_arr[-1]/2)
           
            #if iband==7:
            #    #plt.imshow( np.ma.masked_where(pixelmask==1,radiance).T, origin='lower'); plt.show()
            #    ax=plt.subplot(1,3,int(i_cam_type))
            #    divider = make_axes_locatable(ax)
            #    cbaxes = divider.append_axes("right", size="5%", pad=0.05)
            #    im = ax.imshow(radiance.T, origin='lower')
            #    cbar = fig.colorbar(im ,cax = cbaxes)
            #    if i_cam_type == 3: cbar.set_label('Brightness Temperature (K)',labelpad=10)


            qr_lambda.append( 1.e-3*(( (radiance[np.where(pixelmask==1)]*costheta[np.where(pixelmask==1)]).sum()) * 2*math.pi/(len(np.where(pixelmask==1)[0])) )) 
        
            #plt.imshow(np.ma.masked_where(pixelmask==0, radiance).T, origin='lower')#,vmax=0.01)
            #plt.show()
            #sys.exit()
        qr = (np.array(dlambda_arr)*np.array(qr_lambda)).sum()

        output.append([i_cam,i_cam_fish, qr, lambda_arr, qr_lambda])
        i_cam_fish += 1

    return output


###########################################
def saveAndPlot_radiometerFlux(inputConfig, root_postproc, FireName, radiometerFlux, radiometerFlux_arr):
    
    radiometer_outDir = root_postproc + 'DART_radiometer/'

    for res in radiometerFlux_arr:
        itime,icam,icamfish,time,qr,lambda_,qr_lambda = res

        mpl.rcdefaults()
        mpl.rcParams['text.usetex'] = True
        mpl.rcParams['font.family'] = 'Comic Sans MS'
        mpl.rcParams['axes.linewidth'] = 1
        mpl.rcParams['axes.labelsize'] = 14.
        mpl.rcParams['legend.fontsize'] = 'small'
        mpl.rcParams['legend.fancybox'] = True
        mpl.rcParams['font.size'] = 16.
        mpl.rcParams['xtick.labelsize'] = 16.
        mpl.rcParams['ytick.labelsize'] = 16.
        mpl.rcParams['figure.subplot.left'] = .1
        mpl.rcParams['figure.subplot.right'] = .95
        mpl.rcParams['figure.subplot.top'] = .95
        mpl.rcParams['figure.subplot.bottom'] = .15
        mpl.rcParams['figure.subplot.hspace'] = 0.33
        mpl.rcParams['figure.subplot.wspace'] = 0.2
        fig = plt.figure(figsize=(10,5))
        
        ax = plt.subplot(211)
        ax.plot(radiometerFlux.time,radiometerFlux.value,c='k')
        ax.axvline(x=time,c='k',linestyle=':')
        ax.set_ylabel(r'$q_r$ [kW/m2]')
        ax.set_xlabel(r'time [s]')

        ax = plt.subplot(212)
        ax.plot(lambda_, qr_lambda, c='k')
        ax.set_ylabel(r'$q_r$($\lambda$)  [kW/m2/$\mu m$]')
        ax.set_xlabel(r'$\lambda$ [$\mu m$]')
        ax.set_ylim(*inputConfig.params_DART['radiometer_plot_SpectralqrRange'])

        fig.savefig('{:s}/{:s}_radiometerFlux_camera{:03d}_t{:d}.png'.format(radiometer_outDir,FireName,icam,int(np.round(time,0))))
        plt.close(fig)

    return 0


###########################################
def plot_raw_BT_images_comparison(inputConfig, root_postproc, FireName, time_ff, cameraInfo, time_saved, MIRname_saved, image_outDir,diag_res_cte,frp_pp):
    
    #load visible frame info
    path_vis = root_postproc + inputConfig.params_2DFS['dir_vis']
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(path_vis + 'time_filename.txt')
    image_name      = np.array(data['col1'])
    time_image_name = np.array(data['col2'])

    nbre_frame = len(image_name)
    item = ('mm',0.)
    frame_vis = np.array([item]*nbre_frame,dtype=([('filename','S100'),('time_ignition',float)]))
    frame_vis = frame_vis.view(np.recarray)
    for i in range(nbre_frame):
        frame_vis.time_ignition[i] = float(time_image_name[i])
    frame_vis.filename =  image_name

    #create outdir directory
    ensure_dir(image_outDir)
    
    #load DART result 
    i_cam = 0
    radiance =  dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,\
                                                   sensor='ITERX',product='Radiance',band='BAND0',\
                                                   #sensor='SENSOR',product='Tapp',band='BAND0',\
                                                   i_cam=i_cam+1,                           \
                                                   vz=cameraInfo.theta[i_cam],  \
                                                   va=cameraInfo.phi[i_cam] , 
                                                   flag_image_type=cameraInfo.type[i_cam])
    #apply clip and filter
    idx = np.where(radiance>0)
    radiance_bckgrd = np.median(radiance[idx])
    idx = np.where(radiance<radiance_bckgrd)
    radiance[idx] = radiance_bckgrd

    nx, ny = radiance.shape
    #radiance = fS2D.planck_radiance(np.array([3.9]*(nx*ny)),dart_image.flatten()).reshape(nx,ny)
    radiance_f = apply_filter_clip_2_model_radiance(inputConfig, time_ff, time_saved, MIRname_saved, root_postproc, radiance) 
    dart_image_fc = spectralTools.planck_temperature(np.array([3.9]*(nx*ny)),radiance_f.flatten()).reshape(nx,ny)
    
    #load MIR image
    idx_MirFrame = np.abs(time_saved- time_ff).argmin()
    MIRname_nbre  = int(MIRname_saved[idx_MirFrame].split('.npy')[0].split('_')[-2])
    
    frameMir = camera_mir.load_existing_file(dir_out_mir_georef_frame + 'frameMIR{:06d}.nc'.format(MIRname_nbre))
    MIRname_id = int(os.path.basename(frameMir.mir_filename).split('.')[0].split('_')[1]) 
    mat_file_ = frameMir.mir_filename.replace('/space/paugam/data/2014_SouthAfrica/',inputConfig.params_2DFS['root'])
   
    #MIRname_nbre  = int(MIRname_saved[idx_MirFrame][3:])
    #mat_file_ = root_postproc + inputConfig.params_2DFS['dir_MIR']+'/MAT/SEQ{:06d}.MAT'.format(MIRname_nbre)
    
    rad_raw, temp_raw = fS2D.load_raw_rad_bt(None,mat_file_,MIRname_saved[idx_MirFrame],inputConfig.params_2DFS['filter_on'],inputConfig.params_2DFS['filter_first_last_frame'])
   
    #load visible
    idx_vis = np.abs( time_ff - frame_vis.time_ignition).argmin()
    delta_t_vis = time_ff - frame_vis.time_ignition[idx_vis]
    img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis].decode())
    img_vis = img_vis[:,:,::-1] # inverse colorband
    # and inverse y axis
    for i in range(img_vis.shape[2]):
        img_vis[:,:,i] = img_vis[:,:,i][::-1]


    field = 'temp'
    idx_dart = np.where(dart_image_fc>0)
    Tmin = min([dart_image_fc[idx_dart].min(), temp_raw.min()])
    Tmax = max([dart_image_fc[idx_dart].max(), temp_raw.max()])

    #plot
    mpl.rcdefaults()
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 16.
    mpl.rcParams['legend.fontsize'] = 'small'
    mpl.rcParams['legend.fancybox'] = True
    mpl.rcParams['font.size'] = 16.
    mpl.rcParams['xtick.labelsize'] = 16.
    mpl.rcParams['ytick.labelsize'] = 16.
    mpl.rcParams['figure.subplot.left'] = .05
    mpl.rcParams['figure.subplot.right'] = .95
    mpl.rcParams['figure.subplot.top'] = .95
    mpl.rcParams['figure.subplot.bottom'] = .1
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05
    
    fig = plt.figure(figsize=(17.7,8))
    gs = gridspec.GridSpec(6, 14)

    #dart T
    ax1 = plt.subplot(gs[:3, 4:8])
    ax1.imshow(np.ma.masked_where(dart_image_fc <= dart_image_fc.min(),dart_image_fc).T, origin='lower',interpolation='nearest',vmin=Tmin,vmax=Tmax)
    ax1.set_xticklabels([])
    ax1.set_yticklabels([])
    txt = fig.text(.32,.545,'modelled image',size=18,color='k')
   
    #Obs T
    ax2 = plt.subplot(gs[3:, 4:8])
    im = ax2.imshow(np.ma.masked_where(temp_raw == temp_raw.min(), temp_raw).T, origin='lower',interpolation='nearest',vmin=Tmin,vmax=Tmax)
    ax2.set_xticklabels([])
    ax2.set_yticklabels([])
    txt = fig.text(.32,.12,'observed image',size=18)

    #frp time series
    ax2 = plt.subplot(gs[3:, :4])
    ax2.plot(frp_pp.time,frp_pp.modelled,'k--',label='model')
    ax2.plot(frp_pp.time,frp_pp.modelled_f,'k',label='model + filter')
    ax2.plot(frp_pp.time,frp_pp.obs,'r',label='obs')
    ax2.set_xlabel('time (s)')
    ax2.set_ylabel('FRP (MW)')
    ax2.axvline(x=time_ff,linestyle=':',color='k')
    handles, labels = ax2.get_legend_handles_labels()
    leg = ax2.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False)

    #colorbar
    cbaxes = fig.add_axes([.05, 0.58, 0.2, 0.02])
    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
    cbar.set_label(r'T (K)', labelpad=-30, x=1.15)
    #cbar = fig.colorbar(im,ticks=inputConfig.params_2DFS['levels_Temp'],cax = cbaxes)
    #cbar.ax.set_xticklabels([str(tick) for tick in inputConfig.params_2DFS['levels_Temp']],color='w')

    #visible
    ax3 = plt.subplot(gs[:, 8:])
    ax3.imshow(img_vis,interpolation='nearest',origin='lower')
    ax3.set_xticklabels([])
    ax3.set_yticklabels([])
    #ax3.set_title(r'time_ff - time_vis = {:4.3f} s'.format(delta_t_vis))

    #display info
    dx_model = diag_res_cte.grid_e[1,0]-diag_res_cte.grid_e[0,0]
    dx_obs   = old_div(cameraInfo.sizeX[i_cam],320)
    txt = fig.text(.05,.9, "time = {:3.1f} s".format(time_ff), horizontalalignment = 'left', verticalalignment   = 'top')
    txt = fig.text(.05,.85,"resolution (m)"                      , horizontalalignment = 'left', verticalalignment   = 'top')
    txt = fig.text(.09,.82 ,"modelled   {:4.2f}\n observed   {:4.2f}".format(dx_model,dx_obs),
                                                                horizontalalignment = 'left',
                                                                verticalalignment   = 'top',
                                                                multialignment      = 'left')
    txt = fig.text(.05,.74,"min-max T (K)"                      , horizontalalignment = 'left', verticalalignment   = 'top')
    txt = fig.text(.09,.71 ,"modelled   {:4.1f} - {:4.1f}\n observed   {:4.1f} - {:4.1f}".format(dart_image_fc[idx_dart].min(),dart_image_fc[idx_dart].max(),
                                                                                                 temp_raw.min(), temp_raw.max()                       ),
                                                                horizontalalignment = 'left',
                                                                verticalalignment   = 'top',
                                                                multialignment      = 'left')

    fig.savefig(image_outDir + 'OneImage/bt_mir_modelled_observed_raw_t_{:04d}_{:02d}'.format( *np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] ) )
    plt.close(fig)
   


########################################################
def plot_sensitivity_result_frp_timeSerie_viewAngle(inputConfig,root_postproc,FireName,cameraInfo_sensitivity,frp_pp,frp_pp_cam,dxy_diag_res,\
                                      mode_selection=None, reso_selection=None, i_cam_selection=None, image_title=None):
    
    #plot time series of frp from the different camera and different resolution 
    nbre_reso = len(reso_selection)

    time_line = frp_pp.time

    viewAngle=cameraInfo_sensitivity.theta[i_cam_selection[0]]
    
    if ((mode_selection != 'Raw') & (mode_selection != 'Geo')) | (image_title is None):
        print('bad frp derivation mode seletion, or image title missing')
        pdb.set_trace()
    mpl.rcdefaults()
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 16.
    mpl.rcParams['legend.fontsize'] = 'small'
    mpl.rcParams['legend.fancybox'] = True
    mpl.rcParams['font.size'] = 16.
    mpl.rcParams['xtick.labelsize'] = 16.
    mpl.rcParams['ytick.labelsize'] = 16.
    mpl.rcParams['figure.subplot.left'] = .15
    mpl.rcParams['figure.subplot.right'] = .95
    mpl.rcParams['figure.subplot.top'] = .9
    mpl.rcParams['figure.subplot.bottom'] = .1
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05
    fig = plt.figure()
    ax = plt.subplot(111)
    ax.set_title(r'$\theta={:2.0f}$'.format(viewAngle))
    ax.set_xlabel('time (s)')
    ax.set_ylabel(r'FRP$^{\theta=}$'+r'$^{'+'{:2.0f}'.format(cameraInfo_sensitivity.theta[i_cam_selection[0]]) + '}$' + '/ FRP$_{true}$ (-)' )

    nbre_plot = len(reso_selection)
    colors = cm.rainbow(np.linspace(0, 1, nbre_plot))
    i_plot = 0

    for reso in reso_selection: # select for resolution

        frp_theta=[]; frp_theta_std=[]
        for i_cam in i_cam_selection: # select for view angle

            fields_cam_ = 'cam{:04d}_resolution{:03d}_mode{:s}'.format(i_cam,reso,mode_selection) 

            frp_theta.append(frp_pp_cam[fields_cam_][:,0])
            frp_theta_std.append(frp_pp_cam[fields_cam_][:,1])
        frp_theta     = np.array(frp_theta)
        frp_theta_var = np.array(frp_theta_std)**2
        
        frp = old_div(frp_theta.mean(axis=0), frp_pp.true)
        frp_std = old_div(np.sqrt(frp_theta_var.mean(axis=0)), frp_pp.true)

        if dxy_diag_res < 1.:
            label_ = 'reso$={:4.2f}$ m'.format(reso*dxy_diag_res)            
        else:
            label_ = 'reso$={:3.1f}$ m'.format(reso*dxy_diag_res)            

        #else:
        #    label_ = r'reso$={:3.0f}$ m $\theta={:2.0f}$'.format(reso*dxy_diag_res,cameraInfo_sensitivity.theta[i_cam])+'$^{o}$'
        

        ax.plot(time_line, frp, label = label_, c=colors[i_plot])
        ax.fill_between(time_line, frp+frp_std, frp-frp_std, facecolor=colors[i_plot], alpha=0.5)
        i_plot += 1

    
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles[::-1], labels[::-1],loc="lower left", shadow=False)
    
    fig.savefig(image_title,dpi=200)
    plt.close(fig)

    return 1


########################################################
def appendSpherical_np(xyz):
    ptsnew = np.hstack((xyz, np.zeros(xyz.shape)))
    xy = xyz[:,0]**2 + xyz[:,1]**2
    ptsnew[:,3] = np.sqrt(xy + xyz[:,2]**2)
    #ptsnew[:,4] = np.arctan2(np.sqrt(xy), xyz[:,2]) # for elevation angle defined from Z-axis down
    ptsnew[:,4] = np.arctan2(xyz[:,2], np.sqrt(xy)) # for elevation angle defined from XY-plane up
    ptsnew[:,5] = np.arctan2(xyz[:,1], xyz[:,0])
    return ptsnew[:,3:]


########################################################
def create_grid_polar(cameraInfo_sensitivity, ):
    
    azimuths=[]; zeniths=[]
    for i_cam in range(len(cameraInfo_sensitivity)):
        if cameraInfo_sensitivity.type[i_cam] == 'insideScenePinHole':
            rhothetaphi = appendSpherical_np(np.array([cameraInfo_sensitivity.x[i_cam]-cameraInfo_sensitivity.x[0],cameraInfo_sensitivity.y[i_cam]-cameraInfo_sensitivity.y[0],cameraInfo_sensitivity.z[i_cam]]).reshape(-1,3))[0]
           
            #azimuths_ = cameraInfo_sensitivity.phi[i_cam] - 180 if(cameraInfo_sensitivity.phi[i_cam]>=180) else cameraInfo_sensitivity.phi[i_cam] + 180
            azimuths_ = rhothetaphi[2]*180./math.pi 
            if azimuths_ < 0: azimuths_ += 360
            azimuths.append( azimuths_ )
            
            #zeniths_ = 180 - (cameraInfo_sensitivity.theta[i_cam]+cameraInfo_sensitivity.fov[i_cam]/3) if(cameraInfo_sensitivity.theta[i_cam] != 180) \
            #                                                                                           else 180 - cameraInfo_sensitivity.theta[i_cam]
            zeniths_ = rhothetaphi[1]*180./math.pi
            zeniths.append(  90 - zeniths_  )

        elif cameraInfo_sensitivity.type[i_cam] == 'pinhole':
            azimuths.append(cameraInfo_sensitivity.phi[i_cam])
            zeniths.append(cameraInfo_sensitivity.theta[i_cam])
        
        else: 
            pdb.set_trace()
    
    azimuths_ = sorted(list(set(np.round(azimuths,4)))) 
    zeniths_  = sorted(list(set(np.round(zeniths,0))))
    if (0 in azimuths_) & (360 not in azimuths_): azimuths_ = azimuths_ + [360]
    if (0 not in azimuths_) & (360 in azimuths_): azimuths_ = [0] + azimuths_ 

    zenith_grid, azimuth_grid = np.meshgrid(zeniths_, azimuths_)
    d_zenith  = zenith_grid[0,1]- zenith_grid[0,0]
    d_azimuth = azimuth_grid[1,0]- azimuth_grid[0,0]

    return azimuth_grid, d_azimuth, azimuths, zenith_grid, d_zenith, zeniths


########################################################
def plot_sensitivity_result_frp_frpNadir_angular_distribution(inputConfig,root_postproc,FireName,time_ff,cameraInfo_sensitivity,\
                                                     fireScene2D,firescene3d,diag_res_cte,frp_pp,frp_pp_cam,                              \
                                                     mode_selection=None, reso_selection=None,                                \
                                                     image_title=None                                                         ):

    #plot FRP distribution for each time frame at each available resolution 
    if ((mode_selection != 'Raw') & (mode_selection != 'Geo')) | (image_title is None):
        print('bad frp derivation mode seletion, or image title missing')
        pdb.set_trace()

    idx_time = np.where(frp_pp.time == time_ff)[0]
    if len(idx_time) != 1:
        pdb.set_trace()
 
    dx_diag_res,dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]
    dxy_diag_res = 0.5*(dx_diag_res+dy_diag_res)

    #create grid
    azimuth_grid, d_azimuth, azimuths, zenith_grid, d_zenith, zeniths = create_grid_polar(cameraInfo_sensitivity)
    
    frp_grid_per_reso     = []
    frp_grid_std_per_reso = []
    #grid ratio frp and std
    for i_reso, reso in enumerate(reso_selection):
        frp=[]; frp_std=[]
        for i_cam in range(len(cameraInfo_sensitivity)):
            
            fields_cam_      = 'cam{:04d}_resolution{:03d}_mode{:s}'.format(i_cam,reso,mode_selection) 
            fields_cam_nadir = 'cam{:04d}_resolution{:03d}_mode{:s}'.format(0,    reso,mode_selection) 


            frp.append(    old_div(frp_pp_cam[fields_cam_][idx_time,0],frp_pp_cam[fields_cam_nadir][idx_time,0]))
            if (frp_pp_cam[fields_cam_][idx_time,1]==0) & (frp_pp_cam[fields_cam_nadir][idx_time,1]==0): 
                frp_std.append(0)
            else: 
                frp_std.append(old_div(frp_pp_cam[fields_cam_][idx_time,1],frp_pp_cam[fields_cam_nadir][idx_time,1]))

        frp_grid     = np.zeros(zenith_grid.shape)
        frp_grid_std = np.zeros(zenith_grid.shape)
        
        for i_cam in range(len(cameraInfo_sensitivity)):
            idx = np.where( (np.abs(zenith_grid-np.round(zeniths[i_cam],0)) < old_div(d_zenith,2)) & (np.abs(azimuth_grid-azimuths[i_cam]) < old_div(d_azimuth,2)) )
            if len(idx[0]) != 1 :
                pdb.set_trace()
            frp_grid[idx]     = frp[i_cam]
            frp_grid_std[idx] = frp_std[i_cam]

            if zenith_grid[idx] == 0:
                frp_grid[:,0]     = frp_grid[idx] 
                frp_grid_std[:,0] = frp_grid_std[idx] 

            if idx[0][0] == frp_grid.shape[0]-2: #cyle on azimuth
                frp_grid[-1,idx[1][0]] = frp_grid[idx]
                frp_grid_std[-1,idx[1][0]] = frp_grid_std[idx]

        frp_grid_per_reso.append(frp_grid)
        frp_grid_std_per_reso.append(frp_grid_std)
 
    min_frp_grid     =  1.e6
    max_frp_grid     = -1.e6
    min_frp_grid_std =  1.e6
    max_frp_grid_std = -1.e6
    for frp_grid, frp_grid_std in zip(frp_grid_per_reso,frp_grid_std_per_reso):
        min_frp_grid = min([min_frp_grid,frp_grid.min()])
        max_frp_grid = max([max_frp_grid,frp_grid.max()])
        min_frp_grid_std = min([min_frp_grid_std,frp_grid_std.min()])
        max_frp_grid_std = max([max_frp_grid_std,frp_grid_std.max()])

    azimuth_grid = np.radians(azimuth_grid)


    #plot angular distribution for each selected resolution
    #######################################################
    mpl.rcdefaults()
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 16.
    mpl.rcParams['legend.fontsize'] = 'small'
    mpl.rcParams['legend.fancybox'] = True
    mpl.rcParams['font.size'] = 16.
    mpl.rcParams['xtick.labelsize'] = 16.
    mpl.rcParams['ytick.labelsize'] = 16.
    mpl.rcParams['figure.subplot.left'] = .02
    mpl.rcParams['figure.subplot.right'] = .97
    mpl.rcParams['figure.subplot.top'] = .95
    mpl.rcParams['figure.subplot.bottom'] = .05
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.2
    fig = plt.figure(figsize=(3*(2+len(reso_selection)),9))

    if False: 
        #plot Top veg temperature distribution
        ax = fig.add_subplot(2,2+len(reso_selection),1)
        temp_top_veg_ = np.zeros(fireScene2D.shape)
        for k in range(firescene3d.shape[2]):
            tmp_ = firescene3d.Temp_veg[:,:,k]
            idx = np.where(tmp_!=0)
            temp_top_veg_[idx] = tmp_[idx]
        im=ax.imshow(np.ma.masked_where(temp_top_veg_<=inputConfig.params_3DFS['T_ambient']+273.15,temp_top_veg_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu_r)
        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')
        idx=np.where(temp_top_veg_>inputConfig.params_3DFS['T_ambient']+273.15)
        cbaxes = fig.add_axes([.02, 0.6, 1./((2+len(reso_selection)))-.01, 0.03])
        cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal',ticks=np.linspace(temp_top_veg_[idx].min(),temp_top_veg_[idx].max(),3))
        cbar.set_label(r'$T_{veg}^{top} (K)$',labelpad=20)
        ax.set_title('Vegetation \nTemperature',horizontalalignment='center', verticalalignment='bottom',y=0.8)

    if False: 
        #plot fire front location 
        ax = fig.add_subplot(2,2+len(reso_selection),2)
        ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,diag_res_cte.plotMask).T,origin='lower',interpolation='nearest')
        ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',interpolation='nearest',cmap=cm.Greys)
        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')
        ax.set_title('t = {:3.1f} s \n fire front location'.format(time_ff),y=0.8,horizontalalignment='center', verticalalignment='bottom')

    if firescene3d.Temp_grd[:,:,0].max() > inputConfig.params_3DFS['T_ambient']+273.15: 
        #plot grd temperature distribution
        ax = fig.add_subplot(2,2+len(reso_selection),3+len(reso_selection))
        temp_grd_ = np.zeros(fireScene2D.shape)
        tmp_ = firescene3d.Temp_grd[:,:,0]
        idx = np.where(tmp_!=0)
        temp_grd_[idx] = tmp_[idx]
        im=ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,temp_grd_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu_r)
        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.set_title('Ground Temperature',y=0.8)
        ax.axes.set_aspect('equal')
        idx=np.where(temp_grd_>inputConfig.params_3DFS['T_ambient']+273.15)
        cbaxes = fig.add_axes([.02, 0.1, 1./((2+len(reso_selection)))-.01, 0.03])
        cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal',ticks=np.linspace(temp_grd_[idx].min(),temp_grd_[idx].max(),3))
        cbar.set_label(r'$T_{grd} (K)$',labelpad=20)

    if False:
        #plot presence of flame 
        ax = fig.add_subplot(2,2+len(reso_selection),4+len(reso_selection))
        ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,diag_res_cte.plotMask).T,origin='lower',interpolation='nearest',cmap=cm.BuGn_r)
        idx = np.where((fireScene2D.front==1) & (firescene3d.flag[:,:,0]==1) )
        flame_ = np.zeros(fireScene2D.shape)
        flame_[idx] = 1
        ax.imshow(np.ma.masked_where(flame_==0,flame_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu)
        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')
        ax.set_title('flame location',y=0.8)

    #plot polar distribution for frp
    for i_reso, reso in enumerate(reso_selection):
        ax = fig.add_subplot(2,2+len(reso_selection),i_reso+3, projection='polar')
        
        po = ax.contourf(azimuth_grid, zenith_grid, frp_grid_per_reso[i_reso],vmin=min_frp_grid,vmax=max_frp_grid)
        ax.set_title(r'reso $={:.2f}$ m'.format(reso*dxy_diag_res),y=1.1)
        
    #--colorbar location
    cbaxes = fig.add_axes([.42, 0.51, 0.31, 0.03])
    #-- Defining a normalised scale
    cNorm = mpl.colors.Normalize(vmin=min_frp_grid, vmax=max_frp_grid)
    #-- Plotting the colormap in the created axes
    cbar = mpl.colorbar.ColorbarBase(cbaxes, norm=cNorm, orientation='horizontal')
    cbar.set_label(r'FRP/FRP$_{nadir}$ (-)', labelpad=-25, x=1.4)

    #plot polar distribution for frp_std
    for i_reso, reso in enumerate(reso_selection):
        ax = fig.add_subplot(2,2+len(reso_selection),5+len(reso_selection)+i_reso, projection='polar')
        #print(min_frp_grid_std, max_frp_grid_std)
        try:
            po = ax.contourf(azimuth_grid, zenith_grid, frp_grid_std_per_reso[i_reso],vmin=min_frp_grid_std,vmax=max_frp_grid_std)
        except: 
            pdb.set_trace()
    #--colorbar location
    cbaxes = fig.add_axes([.42, 0.05, 0.31, 0.03])
    #-- Defining a normalised scale
    cNorm = mpl.colors.Normalize(vmin=min_frp_grid_std, vmax=max_frp_grid_std)
    #-- Plotting the colormap in the created axes
    cbar = mpl.colorbar.ColorbarBase(cbaxes, norm=cNorm, orientation='horizontal')
    cbar.set_label(r'$\sigma($FRP/FRP$_{nadir})$ (-)', labelpad=-25, x=1.4)
   
    #save fig
    fig.savefig(image_title[0],dpi=200)
    plt.close(fig)

    return 1

########################################################
def plot_sensitivity_result_frp_frpBox_angular_distribution(inputConfig,root_postproc,FireName,time_ff,cameraInfo_sensitivity,\
                                                     fireScene2D,firescene3d,diag_res_cte,frp_pp,frp_pp_cam,                       \
                                                     mode_selection=None, reso_selection=None,                         \
                                                     image_title=None                                                  ):

    #plot FRP distribution for each time frame at each available resolution 
    if ((mode_selection != 'Raw') & (mode_selection != 'Geo')) | (image_title is None):
        print('bad frp derivation mode seletion, or image title missing')
        pdb.set_trace()

    idx_time = np.where(frp_pp.time == time_ff)[0]
    if len(idx_time) != 1:
        pdb.set_trace()
    
    dx_diag_res,dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]
    dxy_diag_res = 0.5*(dx_diag_res+dy_diag_res)

    #create grid
    azimuth_grid, d_azimuth, azimuths, zenith_grid, d_zenith, zeniths = create_grid_polar(cameraInfo_sensitivity)
    '''
    azimuths=[]; zeniths=[]
    for i_cam in range(len(cameraInfo_sensitivity)):
        azimuths.append(cameraInfo_sensitivity.phi[i_cam])
        zeniths.append(cameraInfo_sensitivity.theta[i_cam])
    azimuths_ = sorted(list(set(azimuths))) #+ [360]
    zeniths_  = sorted(list(set(zeniths)))
    zenith_grid, azimuth_grid = np.meshgrid(zeniths_, azimuths_)
    d_zenith  = zenith_grid[0,1]- zenith_grid[0,0]
    d_azimuth = azimuth_grid[1,0]- azimuth_grid[0,0]
    '''
    frp_grid_per_reso     = []
    frp_grid_std_per_reso = []
    #grid ratio frp and std
    for i_reso, reso in enumerate(reso_selection):
        frp=[]; frp_std=[]
        for i_cam in range(len(cameraInfo_sensitivity)):
            
            fields_cam_ = 'cam{:04d}_resolution{:03d}_mode{:s}'.format(i_cam,reso,mode_selection) 

            frp.append(old_div(frp_pp_cam[fields_cam_][idx_time,0],frp_pp.true[idx_time]))
            if (frp_pp_cam[fields_cam_][idx_time,1]==0) & (frp_pp.true[idx_time]==0): 
                frp_std.append(0)
            else: 
                frp_std.append(old_div(frp_pp_cam[fields_cam_][idx_time,1],frp_pp.true[idx_time]))

        frp_grid     = np.zeros(zenith_grid.shape)
        frp_grid_std = np.zeros(zenith_grid.shape)
        
        for i_cam in range(len(cameraInfo_sensitivity)):
            idx = np.where( (np.abs(zenith_grid-zeniths[i_cam]) < old_div(d_zenith,2)) & (np.abs(azimuth_grid-azimuths[i_cam]) < old_div(d_azimuth,2)) )
            if len(idx[0]) != 1:
                pdb.set_trace()
            frp_grid[idx]     = frp[i_cam]
            frp_grid_std[idx] = frp_std[i_cam]

            if zenith_grid[idx] == 0:
                frp_grid[:,0]     = frp_grid[idx] 
                frp_grid_std[:,0] = frp_grid_std[idx] 

            if idx[0][0] == frp_grid.shape[0]-2: #cyle on azimuth
                frp_grid[-1,idx[1][0]] = frp_grid[idx]
                frp_grid_std[-1,idx[1][0]] = frp_grid_std[idx]

        frp_grid_per_reso.append(frp_grid)
        frp_grid_std_per_reso.append(frp_grid_std)
 
    min_frp_grid     =  1.e6
    max_frp_grid     = -1.e6
    min_frp_grid_std =  1.e6
    max_frp_grid_std = -1.e6
    for frp_grid, frp_grid_std in zip(frp_grid_per_reso,frp_grid_std_per_reso):
        min_frp_grid = min([min_frp_grid,frp_grid.min()])
        max_frp_grid = max([max_frp_grid,frp_grid.max()])
        min_frp_grid_std = min([min_frp_grid_std,frp_grid_std.min()])
        max_frp_grid_std = max([max_frp_grid_std,frp_grid_std.max()])

    azimuth_grid = np.radians(azimuth_grid)


    #plot angular distribution for each selected resolution
    #######################################################
    mpl.rcdefaults()
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 16.
    mpl.rcParams['legend.fontsize'] = 'small'
    mpl.rcParams['legend.fancybox'] = True
    mpl.rcParams['font.size'] = 16.
    mpl.rcParams['xtick.labelsize'] = 16.
    mpl.rcParams['ytick.labelsize'] = 16.
    mpl.rcParams['figure.subplot.left'] = .02
    mpl.rcParams['figure.subplot.right'] = .97
    mpl.rcParams['figure.subplot.top'] = .95
    mpl.rcParams['figure.subplot.bottom'] = .05
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.2
    fig = plt.figure(figsize=(3*(2+len(reso_selection)),5))

    if fireScene2D.front.max() > 0: 
        #plot fire front location 
        ax = fig.add_subplot(1,2+len(reso_selection),2)
        ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,diag_res_cte.plotMask).T,origin='lower',interpolation='nearest')
        ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',interpolation='nearest',cmap=cm.Greys)
        idx = np.where((fireScene2D.front==1) & (firescene3d.flag[:,:,0]==1) )
        flame_ = np.zeros(fireScene2D.shape)
        flame_[idx] = 1
        ax.imshow(np.ma.masked_where(flame_==0,flame_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu)

        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')
        ax.set_title('t = {:3.1f} s \n flame location'.format(time_ff),y=0.8,horizontalalignment='center', verticalalignment='bottom')


    if firescene3d.Temp_veg.max() > 0: 
        #plot Top veg temperature distribution
        ax = fig.add_subplot(1,2+len(reso_selection),1)
        temp_top_veg_ = np.zeros(fireScene2D.shape)
        for k in range(firescene3d.shape[2]):
            tmp_ = firescene3d.Temp_veg[:,:,k]
            idx = np.where(tmp_!=0)
            temp_top_veg_[idx] = tmp_[idx]
        im=ax.imshow(np.ma.masked_where(temp_top_veg_<=inputConfig.params_3DFS['T_ambient']+273.15,temp_top_veg_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu_r)
        cbaxes = fig.add_axes([.02, 0.2, 1./((2+len(reso_selection)))-.01, 0.03])
        idx=np.where(temp_top_veg_>inputConfig.params_3DFS['T_ambient']+273.15)
        if len(idx[0])>0: 
            cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal',ticks=np.linspace(temp_top_veg_[idx].min(),temp_top_veg_[idx].max(),3))
        else: 
            cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal')
        cbar.set_label(r'$T_{veg}^{top} (K)$',labelpad=20)

        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')

    for i_reso, reso in enumerate(reso_selection):
        ax = fig.add_subplot(1,2+len(reso_selection),i_reso+3, projection='polar')
        
        po = ax.contourf(azimuth_grid, zenith_grid, frp_grid_per_reso[i_reso],vmin=min_frp_grid,vmax=max_frp_grid)
        ax.set_title(r'reso $={:.2f}$ m'.format(reso*dxy_diag_res),y=1.1)

    #--colorbar location
    cbaxes = fig.add_axes([.42, 0.08, 0.31, 0.03])
    #-- Defining a normalised scale
    cNorm = mpl.colors.Normalize(vmin=min_frp_grid, vmax=max_frp_grid)
    #-- Plotting the colormap in the created axes
    cbar = mpl.colorbar.ColorbarBase(cbaxes, norm=cNorm, orientation='horizontal')
    cbar.set_label(r'FRP/FRP$_{true}$ (-)', labelpad=-25, x=1.4)

    fig.savefig(image_title[0],dpi=200)
    plt.close(fig)


    #plot std angular distribution for each selected resolution
    #######################################################
    mpl.rcdefaults()
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 16.
    mpl.rcParams['legend.fontsize'] = 'small'
    mpl.rcParams['legend.fancybox'] = True
    mpl.rcParams['font.size'] = 16.
    mpl.rcParams['xtick.labelsize'] = 16.
    mpl.rcParams['ytick.labelsize'] = 16.
    mpl.rcParams['figure.subplot.left'] = .02
    mpl.rcParams['figure.subplot.right'] = .97
    mpl.rcParams['figure.subplot.top'] = .95
    mpl.rcParams['figure.subplot.bottom'] = .05
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.2
    fig = plt.figure(figsize=(3*(2+len(reso_selection)),5))

    if fireScene2D.front.max() > 0: 
        #plot fire front location 
        ax = fig.add_subplot(1,2+len(reso_selection),2)
        ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,diag_res_cte.plotMask).T,origin='lower',interpolation='nearest')
        ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',interpolation='nearest',cmap=cm.Greys)
        idx = np.where((fireScene2D.front==1) & (firescene3d.flag[:,:,0]==1) )
        flame_ = np.zeros(fireScene2D.shape)
        flame_[idx] = 1
        ax.imshow(np.ma.masked_where(flame_==0,flame_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu)

        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')
        ax.set_title('t = {:3.1f} s \n flame location'.format(time_ff),y=0.8,horizontalalignment='center', verticalalignment='bottom')
   
    if firescene3d.Temp_veg.max() > 0: 
        #plot Top veg temperature distribution
        ax = fig.add_subplot(1,2+len(reso_selection),1)
        temp_top_veg_ = np.zeros(fireScene2D.shape)
        for k in range(firescene3d.shape[2]):
            tmp_ = firescene3d.Temp_veg[:,:,k]
            idx = np.where(tmp_!=0)
            temp_top_veg_[idx] = tmp_[idx]
        im=ax.imshow(np.ma.masked_where(temp_top_veg_<=inputConfig.params_3DFS['T_ambient']+273.15,temp_top_veg_).T,origin='lower',interpolation='nearest',cmap=cm.RdBu_r)
        cbaxes = fig.add_axes([.02, 0.2, 1./((2+len(reso_selection)))-.01, 0.03])
        idx=np.where(temp_top_veg_>inputConfig.params_3DFS['T_ambient']+273.15)
        if len(idx[0])>0: 
            cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal',ticks=np.linspace(temp_top_veg_[idx].min(),temp_top_veg_[idx].max(),3))
        else:
            cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal')

        cbar.set_label(r'$T_{veg}^{top} (K)$',labelpad=20)

        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')

    for i_reso, reso in enumerate(reso_selection):
        ax = fig.add_subplot(1,2+len(reso_selection),i_reso+3, projection='polar')
        
        #convert to radians
        if i_reso == 0:
            try:
                po = ax.contourf(azimuth_grid, zenith_grid, np.ma.masked_where(frp_grid_std_per_reso[i_reso]<=0, frp_grid_std_per_reso[i_reso]),vmin=min_frp_grid_std,vmax=max_frp_grid_std)
            except: 
                pdb.set_trace()
        else:
            po = ax.contourf(azimuth_grid, zenith_grid, frp_grid_std_per_reso[i_reso],vmin=min_frp_grid_std,vmax=max_frp_grid_std)
        ax.set_title(r'reso $={:.2f}$ m'.format(reso*dxy_diag_res),y=1.1)

    #--colorbar location
    cbaxes = fig.add_axes([.42, 0.08, 0.31, 0.03])
    #-- Defining a normalised scale
    cNorm = mpl.colors.Normalize(vmin=min_frp_grid, vmax=max_frp_grid)
    #-- Plotting the colormap in the created axes
    cbar = mpl.colorbar.ColorbarBase(cbaxes, norm=cNorm, orientation='horizontal')
    cbar.set_label(r'$\sigma($FRP/FRP$_{true})$ (-)', labelpad=-25, x=1.4)

    fig.savefig(image_title[1],dpi=200)
    plt.close(fig)

    return 1


#############################################################
def plot_SimuImage(in_dir,out_dir,time_ff,i_cam,reso_selection):

    time_info = 't{:03d}_{:02d}'.format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])
             
    #collect all possible obersvation of the fire
    possible_obs = []
    nbre_obs_per_res = np.zeros(len(reso_selection),dtype=np.int)
    idx_tray_per_res = []
    for i_reso, reso in enumerate(reso_selection):
        file_found = glob.glob(in_dir+'radiance_'+time_info+'_res{:03d}_icam{:03d}_shiftx*.npy'.format(reso,i_cam))
        nbre_obs_per_res[i_reso] = len(file_found)
        idx_tray_per_res.append(list(range(len(possible_obs),int(len(possible_obs)+nbre_obs_per_res[i_reso]))))    
        [possible_obs.append(file_found_) for file_found_ in file_found ]

    possible_obs_asso_shift = []    
    for file_ in possible_obs:
        tmp = os.path.basename(file_).split('.')[0].split('_')[5]
        possible_obs_asso_shift.append(tuple( [int(tmp[6:9]),int(tmp[10:]) ] ))

    #load grid 
    diag_res_cte_large,diag_res_cte = np.load(in_dir+'grid.npy', allow_pickle=True)
    diag_res_cte_large=diag_res_cte_large.view(np.recarray); diag_res_cte=diag_res_cte.view(np.recarray)
    dx_diag_res,dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]

    #load all radiance
    bt_geo_tray = []
    bt_geo_max = 0
    bt_geo_min = 999.
    for obs in possible_obs:
        tmp_ = np.load(obs, allow_pickle=True)
        if len(tmp_) == 4: 
            radiance,pixel_size,radiance_geo,psize = tmp_ 
        else:
            radiance,_,_,_,pixel_size,radiance_geo,psize,_ = tmp_
        nx_,ny_ = radiance_geo.shape
        bt_geo_tray.append(spectralTools.planck_temperature(np.array([3.9]*(nx_*ny_)),radiance_geo.flatten()).reshape(nx_,ny_))
        idx = np.where(bt_geo_tray[-1]!=0)
        if len(idx[0]) != 0:
            bt_geo_max = max([bt_geo_max, bt_geo_tray[-1][idx].max()]) 
            bt_geo_min = min([bt_geo_min, bt_geo_tray[-1][idx].min()]) 

    #overwrite min max to keep it constant over time  
    bt_geo_max = 1000
    bt_geo_min = 300

    #plot
    nx_image, ny_image = diag_res_cte.shape
    nbre_image = nbre_obs_per_res.max()
    for i_image in range(nbre_image):
        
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
        fig = plt.figure(figsize=(14,5))

        for i_reso, reso in enumerate(reso_selection):
            ax = fig.add_subplot(1,len(reso_selection),i_reso+1)
            try:
                idx_tray = idx_tray_per_res[i_reso][  min( [nbre_obs_per_res[i_reso]-1, old_div(i_image,(old_div(nbre_image,nbre_obs_per_res[i_reso])))])  ]
            except IndexError:
                pdb.set_trace()

            bt_geo = bt_geo_tray[idx_tray]
            
            if reso != 1:
                ll_corner = np.where(( np.abs(diag_res_cte_large.grid_e - diag_res_cte.grid_e[0,0]) < .5*dx_diag_res ) \
                                    &( np.abs(diag_res_cte_large.grid_n - diag_res_cte.grid_n[0,0]) < .5*dy_diag_res ) )
                ur_corner = np.where(( np.abs(diag_res_cte_large.grid_e - diag_res_cte.grid_e[-1,-1]) < .5*dx_diag_res) \
                                    &( np.abs(diag_res_cte_large.grid_n - diag_res_cte.grid_n[-1,-1]) < .5*dy_diag_res) )

                im = ax.imshow(np.ma.masked_where(bt_geo<=0,bt_geo)[ll_corner[0][0]:ur_corner[0][0]+1,ll_corner[1][0]:ur_corner[1][0]+1].T,origin='lower',vmin=bt_geo_min,vmax=bt_geo_max, cmap=cm.inferno)
                #ax.text(.1*nx_image,.9*ny_image,'shiftx: {:03d} shifty: {:03d}'.format(possible_obs_asso_shift[idx_tray][0],possible_obs_asso_shift[idx_tray][1]))
            else: 
                im = ax.imshow(np.ma.masked_where(bt_geo<=0,bt_geo).T,origin='lower',vmin=bt_geo_min,vmax=bt_geo_max, cmap=cm.inferno)

            print('MMM', bt_geo_min, bt_geo_max)
            ax.xaxis.set_ticklabels([])
            ax.yaxis.set_ticklabels([])
            ax.set_title('reso = {:.2f}'.format(reso*.5*(dx_diag_res+dy_diag_res)))

        #colorbar
        cbaxes = fig.add_axes([0.3, 0.07, 0.4, 0.03])
        cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
        cbar.set_label(r'$T_{pixel} (K)$', labelpad=-30, x=1.15)
            
        fig.savefig(out_dir+'bt_'+time_info+'_icam{:03d}_shift{:03d}.png'.format(i_cam,i_image))
        plt.close(fig)

    return 1


######################################################
def create_animation(out_dir,suffix,video_name,extension='.png'):
    #create wk dir
    wk_dir = '/tmp/' + out_dir.split('/')[-2] + '/'
    #remove existing dir if already in the tmp
    if os.path.isdir(wk_dir):
        shutil.rmtree(wk_dir)
    ensure_dir(wk_dir)

    #copy image 
    images = sorted(glob.glob(out_dir+'/'+suffix+'*'+extension))
    for image in images:
        shutil.copy2(image,wk_dir)

    #rename
    images = sorted(glob.glob(wk_dir+'/'+suffix+'*'+extension))
    for i,image in enumerate(images): 
        
        new_name = wk_dir+'/foo_{:06d}'.format(i)+extension
        os.rename(image,new_name)
        
    wd = os.getcwd()
    os.chdir(wk_dir)
    outVideo = out_dir + video_name +'.avi'
    if os.path.isfile(outVideo):
        os.remove(outVideo)
    process = subprocess.Popen(['ffmpeg', '-r','2', '-f', 'image2', 
                     '-i','foo_%06d'+extension,'-r','25','-b','65307k', outVideo],stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output, error = process.communicate()
    
    if not os.path.isfile(outVideo):
        print(output)
        print(error)
        pdb.set_trace()

    os.chdir(wd)
    shutil.rmtree(wk_dir)
   
    return 1
