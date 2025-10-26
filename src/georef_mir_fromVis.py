from __future__ import print_function
from __future__ import division
from builtins import range
from past.utils import old_div
import numpy as np
import cv2
import matplotlib as mpl
#mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.path import Path as mpPath
import glob
import os
import multiprocessing
import pdb
import sys
from PIL import Image, ImageDraw
from PIL.ExifTags import TAGS
import datetime
import subprocess
import shutil
from scipy import io,ndimage,stats,signal,spatial,interpolate,optimize
import shapefile
from osgeo import gdal,osr,ogr
from matplotlib import cm
from matplotlib import colors
from matplotlib.offsetbox import TextArea, DrawingArea, OffsetImage, AnnotationBbox
from matplotlib.widgets import Button
import socket
import math 
import warnings
warnings.filterwarnings('ignore', '.*Polyfit may be poorly conditioned.*',)
import asciitable
import pandas
from mpl_toolkits.axes_grid1 import make_axes_locatable
import argparse
import imp 
import img_scale
import transformation
import itertools 

#homebrewed
import fireScene2D as fS2D
sys.path.append('../../geoRefIRcamFAAM/src/')
#import georef_from_pose
import simanneallib as simann

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  


#############################################
def warp_from_location_and_angle(x,y,z,vA,aA,tA,img_mir,high_res_cte,camera_calibration,flag_interp='warpPerspective',flag_extra_output=False):

    cameraMatrix, distCoeffs = camera_calibration   
    dx,dy = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]
    extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy) 

    alpha, beta, gamma = [ (tA+90)*3.14/180., (vA-180)*3.14/180., -1.*aA*3.14/180]
    rotM_cam = transformation.euler_matrix(alpha, beta, gamma,'rzyz')

    world_ref = np.array([high_res_cte.grid_e[0,0],high_res_cte.grid_n[0,0],0]) # here world_ref alt is set to 0 to match 
    loc = np.matrix([x,y,z]) - world_ref                                        # tvec in fS2D.extract_camera_pause
    rvec = cv2.Rodrigues(rotM_cam[:3,:3])[0]
    tvec = np.array(-(np.matrix(rotM_cam[:3,:3]) * np.matrix(loc).T))

    idx_plot = np.where(high_res_cte.plotMask ==2)
    objectPoints = np.dstack((high_res_cte.grid_e[idx_plot].flatten()-world_ref[0], \
                              high_res_cte.grid_n[idx_plot].flatten()-world_ref[1], \
                              np.zeros(len(idx_plot[0])) ))

    hull = spatial.ConvexHull(objectPoints[:,:,:2].reshape(-1,2))
    objectPoints = objectPoints[:,hull.vertices,:]

    objectPoints = np.array(objectPoints,dtype=np.float32)
    imagePoints,_ = cv2.projectPoints(objectPoints, rvec, tvec, cameraMatrix, distCoeffs)
    nx,ny = img_mir.shape

    if flag_interp == 'warpPerspective':
        imagePoints[:,0,1] = (ny-1) - imagePoints[:,0,1]
        tmp = objectPoints[0,:,:]
        objectPoints_warp = np.divide(tmp, np.array([dx,dy,1]))
    elif flag_interp == 'fS2D.warp_ir':
        imagePoints[:,0,1] = (ny-1) - imagePoints[:,0,1]
        tmp = objectPoints[0,:,:]
        objectPoints_warp = np.add(tmp, np.array([world_ref[0],world_ref[1],0]))

    src_pts_in = np.array(imagePoints[:,0,:].T,dtype=np.float32)
    dst_pts_in = np.array(objectPoints_warp.T,dtype=np.float32)

    if flag_interp == 'warpPerspective':
        src_pts = np.dstack((src_pts_in[0,:],src_pts_in[1,:]))
        src_pts = np.array(src_pts,dtype= np.float32).reshape(-1,1,2)
        src_pts[:,:,1] = (img_mir.shape[1]-1) - src_pts[:,:,1]
        dst_pts = np.dstack((dst_pts_in[0,:],dst_pts_in[1,:]))
        dst_pts = np.array(dst_pts,dtype= np.float32).reshape(-1,1,2)
        M, mask = cv2.findHomography(src_pts,dst_pts, cv2.RANSAC,5.0)
        img_geo = cv2.warpPerspective(img_mir.T[::-1], M, (high_res_cte.shape[1],high_res_cte.shape[0]),\
                                  borderValue=img_mir.min(),flags=cv2.INTER_NEAREST).T
    
    elif flag_interp == 'fS2D.warp_ir':
        img_geo, _, _, _, _ = fS2D.warp_ir(src_pts_in,dst_pts_in,img_mir,img_mir.min(),high_res_cte,MIR_name=None,out_dir=None)

    if flag_extra_output:
        if flag_interp == 'warpPerspective':
            dst_pts_in = np.add(dst_pts_in.T, np.array([world_ref[0],world_ref[1],0])).T
        return img_geo, src_pts_in, dst_pts_in

    return img_geo


#############################################    
def residual_find_best_loc_angle(coeffs_in,    idx_coeff_var,                                \
                                 coeffs_param, idx_coeff_param,                              \
                                 time, rad_mir, high_res_cte, diag_res_cte, arrivalTime_vis, \
                                 mask_vis,      size_mask_vis     ,                          \
                                 perimeter_vis, size_perimeter_vis,                          \
                                 mask_plot,size_plot,                                        \
                                 T_arrivalTime, camera_calibration,                          \
                                 coeff_m, coeff_p, flag_img_out=False                        ):

    #set coeffs
    coeffs = np.zeros(6)
    if (idx_coeff_var is None) & (coeffs_param is None) & (idx_coeff_param is None): 
        coeffs                  =  coeffs_in
    else:
        coeffs[idx_coeff_var]   =  coeffs_in
        coeffs[idx_coeff_param] =  coeffs_param
   
    x,y,z,vA,aA,tA = coeffs*coeff_m + coeff_p

    nx_diag, ny_diag = diag_res_cte.shape
    nx_high, ny_high = high_res_cte.shape

    
    #flame mask from the visible. point on the perimeter of the arrival time mask where it is important to place the mir camera fire pixel 

    rad_geo_guess_high = warp_from_location_and_angle(x,y,z,vA,aA,tA, rad_mir,high_res_cte,camera_calibration, flag_interp='warpPerspective')
    rad_geo_guess_diag = fS2D.downgrade_resolution_4nadir(rad_geo_guess_high, diag_res_cte , flag_interpolation='conservative' )
    temp_geo_guess_diag = fS2D.planck_temperature(np.array([3.9]*(nx_diag*ny_diag)),rad_geo_guess_diag.flatten()).reshape(nx_diag,ny_diag)
    mask_mir = np.where(temp_geo_guess_diag>T_arrivalTime,np.ones(diag_res_cte.shape), np.zeros(diag_res_cte.shape))
    
    if mask_mir.max()<1:
        energy = 1.e16
        #print flag_img_out, '{:10.2f} {:10.2f} {:5.1f}  {:5.1f} {:5.1f} {:5.1f}   {:5.1f}'.format(x,y,z,vA,aA,tA, energy)
        return energy # no fire detected in the frame
    
    perimeter_mir, _= fS2D.get_perimeter(mask_mir,diag_res_cte.plotMask,flag_only_oneZeros=True) 
    perimeter_mir = 2*perimeter_mir

    if perimeter_mir.max()<1:
        energy = 1.e16
        #print flag_img_out, '{:10.2f} {:10.2f} {:5.1f}  {:5.1f} {:5.1f} {:5.1f}   {:5.1f}'.format(x,y,z,vA,aA,tA, energy)
        return energy # no fire detected in the frame

    idx = np.where(mask_mir ==1 )
    residual_mask = np.zeros_like(mask_mir)
    residual_mask[idx] = abs(mask_vis[idx]-mask_mir[idx]) #**2 / (mask_vis.max()-1)**2

    idx = np.where( (residual_mask>0) & (residual_mask< (mask_vis.max()-1)) )
    if len(idx[0]) > 0:
        max_residual = residual_mask[idx].max()
        nbre_pixel_mask = len(np.where(residual_mask>0)[0])
        residual_mask = old_div(np.where(residual_mask==(mask_vis.max()-1), 1, old_div(residual_mask,(max_residual+1))), nbre_pixel_mask)

        residual_perimeter = np.where( (perimeter_vis>0) & (perimeter_mir==2), 1, np.zeros_like(perimeter_mir))
        length_perimeter_vis = len(np.where(perimeter_vis>0)[0])
        residual_perimeter_sum = old_div((.5*length_perimeter_vis - residual_perimeter.sum()), (.5*length_perimeter_vis))

    else:
        residual_mask = np.where(residual_mask==(mask_vis.max()-1), 1.e6, 0)
        residual_perimeter_sum = 0
        
        
    energy_mask      = residual_mask.sum()
    energy_perimeter = residual_perimeter_sum

    '''
    gain_term = residual_mask.max()
    residual_perimeter = np.where( (perimeter_vis==1) & (perimeter_mir==1), -2 *gain_term*np.ones(perimeter_mir.shape), np.zeros(perimeter_mir.shape))
    residual_perimeter = np.where( (perimeter_vis==2) & (perimeter_mir==1), -10 *gain_term*np.ones(perimeter_mir.shape), np.zeros(perimeter_mir.shape))

    residual_plot = 2*gain_term* np.where( mask_mir==1, (mask_plot-mask_mir)**2, np.zeros_like(mask_mir) )
    '''

    #residual_perimeter = np.where( (perimeter_mir==2) & (mask_vis< mask_vis.max()),  (np.where(perimeter_vis==0,0.5,perimeter_vis)-perimeter_mir)**2 , np.zeros_like(perimeter_mir))
    #residual_perimeter = np.where( (perimeter_mir==2) & (mask_vis>=mask_vis.max()),  (                              perimeter_vis -perimeter_mir)**2 , np.zeros_like(perimeter_mir))

    #perimeter_mir_time = time * perimeter_mir
    #mask_mir_time      = time * mask_mir
    
    #idx_inplot= np.where((mask_mir>0) & (arrivalTime_vis>0))
    #idx_ouplot= np.where((mask_mir>0) & (arrivalTime_vis<0))
    #residual_mask = np.zeros_like(mask_mir)
    #residual_mask[idx_inplot] = ((mask_mir_time[idx_inplot]-arrivalTime_vis[idx_inplot])/time)**2
    #residual_mask[idx_ouplot] = 10

    #residual_plot =  (mask_mir-mask_plot)**2
    #residual_perimeter = np.where( (perimeter_vis==2) & (perimeter_mir==1) , np.zeros_like(perimeter_mir), (perimeter_mir-perimeter_vis)**2 ) 
    
    #energy = residual_mask.sum()/size_mask_vis + residual_perimeter.sum()/size_perimeter_vis
    
    #energy = residual_mask.sum() + residual_perimeter.sum() + residual_plot.sum()
    

    energy = energy_perimeter + energy_mask
    
    '''
    plt.gcf().clear()
    idx = np.where(residual_mask>0)
    plt.title('{:5.3f} {:6.5f} {:5.4f}'.format(energy,residual_mask[idx].min(),residual_mask[idx].max()))
    ax = plt.subplot(111)
    ax.imshow(np.ma.masked_where(perimeter_vis==0,perimeter_vis).T,origin='lower',vmin=1,vmax=2,interpolation='nearest',extent=extent_d)
    ax.imshow(np.ma.masked_where(mask_mir==0,residual_mask).T,origin='lower',interpolation='nearest',alpha=1,extent=extent_d)
    plt.draw()
    plt.pause(1.)
    '''

    print(flag_img_out, '{:10.3f} {:10.3f} {:10.3f}  {:10.3f} {:10.3f} {:10.3f}   {:5.3f} {:5.3f} | {:5.3f}'.format(coeffs[0],coeffs[1],coeffs[2],coeffs[3],coeffs[4],coeffs[5], energy_perimeter , energy_mask, energy))
    
    #if (energy < 0) :
    #
    #    plt.imshow(mask_vis.T,origin='lower',interpolation='nearest')
    #    plt.imshow(np.ma.masked_where(diag_res_cte.plotMask!=0,diag_res_cte.plotMask).T,origin='lower',interpolation='nearest')
    #    plt.imshow(np.ma.masked_where(mask_mir==0,np.sqrt(residual_mask)).T,origin='lower',cmap=cm.Greys_r,interpolation='nearest',alpha=.5)
        
    #    plt.show()
    #    pdb.set_trace()

    '''
    residual =  np.where( perimeter_mir > 0, ((arrivalTime_vis - perimeter_mir_time)**2), np.zeros_like(arrivalTime_vis))
    penalty_term = arrivalTime_vis.max()

    #if point out side of the plot we add the penalty term times the length of the vis contour to each point
    idx_out = np.where( (arrivalTime_vis<0) & (perimeter_mir>0) )
    residual[idx_out] = penalty_term * len(np.where(perimeter_vis!=0)[0])
    
    #if point form the perimeter_vis are within 5s of the arrival time map we lower energy
    idx_closeTime = np.where( (perimeter_mir>0) & (np.abs(arrivalTime_vis-perimeter_mir_time)<5) )
    residual[idx_closeTime] = residual[idx_closeTime]/5.
    
    #if point from the perimeter_mir are in the mask_vis we lower the energy
    idx_inMask = np.where( (mask_vis==1) & (perimeter_mir>0) )
    residual[idx_inMask] = residual[idx_inMask]/2.

    energy = residual.sum()
    print flag_img_out, '{:10.2f} {:10.2f} {:5.1f}  {:5.1f} {:5.1f} {:5.1f}   {:5.1f}'.format(x,y,z,vA,aA,tA, energy)


    '''

    if flag_img_out == False:
        return energy
    else:
        return energy, mask_mir, perimeter_vis, residual_mask




    #count nbre of pt of the perimeter of temp_geo_guess_mask in the flaming perimeter from the visible, ie perimeter_vis==2
    idx_perimeter       = np.where((perimeter_geo_guess==1) & (perimeter_vis==1))
    nbre_perimeter      = len(idx_perimeter[0])
    idx_perimeter_flame  = np.where((perimeter_geo_guess==1) & (perimeter_vis==2))
    nbre_perimeter_flame = len(idx_perimeter_flame[0])

    #count nbre of pt outside the arrival time perimeter extracted from the vis, mask_vis==1
    nbre_pt_outside_mask = len(np.where( (temp_geo_guess_mask==1) & (mask_vis==0) )[0])

    #count nbre of pt outside the plot
    nbre_pt_outside_plot = len(np.where( (temp_geo_guess_mask==1) & (diag_res_cte.plotMask==0) )[0])

    #compute residual
    nbre_pt_total = len(np.where(temp_geo_guess_mask==1)[0])
    
    penalty_term = min([ nbre_pt_total+nbre_perimeter + 10*nbre_perimeter_flame , nbre_pt_outside_mask+nbre_pt_outside_plot ])
    #penalty_term = 0 
    residual_inv = nbre_pt_total - penalty_term + nbre_perimeter + 10*nbre_perimeter_flame
   
    if residual_inv ==0: 
        residual =  1.e6
    else:
        residual = 1./residual_inv
        print(nbre_pt_total, nbre_pt_outside_plot, nbre_perimeter, 10*nbre_perimeter_flame)
   
    if False: #residual < 1.e6:
        fig = plt.figure(figsize=(16,16))
        plt.title('{:}'.format(residual))
        ax = plt.subplot(111)
        ax.imshow(np.ma.masked_where(temp_geo_guess_mask==0,temp_geo_guess_mask).T,origin='lower',cmap=cm.Greys_r,interpolation='nearest')
        ax.imshow(np.ma.masked_where(perimeter_vis==0,perimeter_vis).T,origin='lower',vmin=1,vmax=2,interpolation='nearest')
        plt.show()

    if flag_img_out:
        return residual, temp_geo_guess_mask, perimeter_vis

    return residual


#############################################################################
def wrapResiduals(coeffs, args, dummy):
    """
      
       error = wrapResuduals(p0, mod_input,   ydata )
                               


    annealing algorithm takes error func of type 
         func(param,mod_input,meas_data), 
     so we need to wrap 'residuals' in this way 

    """
    
    return residual_find_best_loc_angle(coeffs, *args)


#############################################################################
def runAnneal(wrapResiduals, opt_args, p0,
              high_lim,low_lim,p_sig,verbose):
   
    # cool -> 0.8 - 0.99   
    anneal_options = {'Tinit':10,
                      'minT':.5,
                      'minF':-100,
                      'cool': lambda T: 0.95 * T,
                      'max_consec_rejections': 1000,
                      'max_try':10000,
                      'max_success':200,
                      'lower':low_lim,
                      'upper':high_lim,
                      'thetasig':p_sig,
                      'verbose':verbose}
    '''
    this worked
    anneal_options = {'Tinit':100,
                      'minT':.5,
                      'minF':-100,
                      'cool': lambda T: 0.95 * T,
                      'max_consec_rejections': 5000,
                      'max_try':100000,
                      'max_success':500,
                      'lower':low_lim,
                      'upper':high_lim,
                      'thetasig':p_sig,
                      'verbose':verbose}
    '''
    p_anneal, anneal_error, anneal_param = simann.simAnnealAdapt(wrapResiduals, p0,\
                                              opt_args,None,         \
                                              anneal_options,
                                              plot=quick_plot)
    return p_anneal, anneal_error, anneal_param


#####################################################
def quick_plot(res,args):
    energy_old, mask_mir, perimeter_vis, residual_mask = residual_find_best_loc_angle(res,*args,flag_img_out=True)
    
    plt.gcf().clear()
    plt.pause(0.0001)
    plt.title('{:}'.format(energy_old))
    ax = plt.subplot(111)
    ax.imshow(np.transpose(img_vis,[1,0,2]),origin='lower',interpolation='nearest',extent=extent_h)
    ax.imshow(np.ma.masked_where(perimeter_vis==0,perimeter_vis).T,origin='lower',vmin=1,vmax=2,interpolation='nearest',extent=extent_d)
    ax.imshow(np.ma.masked_where(mask_mir==0,residual_mask).T,origin='lower',cmap=cm.OrRd_r,interpolation='nearest',alpha=1,extent=extent_d)
    plt.draw()
    plt.pause(0.0001)
    return 0 

#####################################################
if __name__ == '__main__':
#####################################################

    reload(fS2D)
    #reload(georef_from_pose)

    flag_load_location_from_pause = False
    flag_do_arrivalTimevis        = False

    #set env
    ###################################
    parser = argparse.ArgumentParser(description='this is the driver of the FireScene generator algo.')
    parser.add_argument('-i','--input', help='Input simulation name',required=True)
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


    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('')
    print('run georeferencing from Visible ')
    print('         for ', FireName)
    print('         flag_parallel:', flag_parallel)
    print('')
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    inputConfig = imp.load_source('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py')

    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'): 
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']
    
    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] 
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 


    #load maps
    ###################################
    high_res_cte = np.load(root_postproc+inputConfig.params_2DFS['dir_MIR']+'/'+inputConfig.params_2DFS['cameraName']+'_workArray_high_res_cte.npy')
    high_res_cte = high_res_cte.view(np.recarray)
    dx_high_res, dy_high_res = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]
    
    diag_res_cte = np.load(root_postproc+inputConfig.params_2DFS['dir_MIR']+'/'+inputConfig.params_2DFS['cameraName']+'_workArray_diag_res_cte.npy')
    diag_res_cte = diag_res_cte.view(np.recarray)
    dx_diag_res, dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]

    
    #load ignition time
    ###################
    file_ignition_time = root_data + 'ignition_time.dat'
    f = open(file_ignition_time,'r')
    lines = f.readlines()
    ignitionTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
    endTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")
    fire_durationTime = (endTime-ignitionTime).total_seconds()


    #tools for conversion to UTM
    ############################
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    flag_Coord_Format  = inputConfig.params_2DFS['flag_cf_format'].split('_')[1]    
    if flag_Coord_Format == 'latlong':
        utm.SetUTM(fS2D.UTMZone( *fS2D.get_center_Coord_ll(inputConfig.params_2DFS['flag_cf_format'], \
                   root_postproc + inputConfig.params_2DFS['dir_gps'] + inputConfig.params_2DFS['contour_file']) ))
        conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
        conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)

   
    #load the location of the corner fire
    #####################################
    #get first the name of the cf. it must match the order of the cf in the cornerFireLocator
    cf_gps_ll = np.zeros([3,4])
    cf_gps_utm = np.zeros([3,4])
    if inputConfig.params_2DFS['flag_cf_format'].split('_')[0] == 'shapeFile' : 
        f = open(root_postproc+ inputConfig.params_2DFS['dir_gps'] + 'cornerFire_Name.txt','r')
        cf_name = np.array([line.rstrip() for line in f.readlines()])
        f.close()

        ctr = shapefile.Reader(root_postproc+inputConfig.params_2DFS['dir_gps']+inputConfig.params_2DFS['cf_file'])
        fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
        idx_name   = np.where(fields_name == 'Comment')[0]    - 1  # remove the tuple at the start
        idx_height = np.where(fields_name == 'GNSS_Heigh')[0] - 1
        
        if len(idx_name)>1:
            print('issue reading ', root_postproc+ inputConfig.params_2DFS['dir_gps'] + 'cornerFire_Name.txt')
            pdb.set_trace()
        else:
            idx_name = idx_name[0]
        if len(idx_height)>1:
            print('issue reading ', root_postproc+ inputConfig.params_2DFS['dir_gps'] + 'cornerFire_Name.txt')
            pdb.set_trace()
        else:
            idx_height = idx_height[0]

        records = ctr.shapeRecords() #will store the geometry separately
        found_cf_name = 0
        for record in records:
            pts        = record.shape.points #will show you the points of the polygon
            attributes = record.record       #will show you the attributes
         
            idx = np.where( cf_name == attributes[idx_name])
            if len(idx[0]) == 1:
                cf_gps_ll[:2,idx[0][0]] =  pts[0]
                cf_gps_ll[2,idx[0][0]]  = attributes[idx_height]
                found_cf_name += 1
        if found_cf_name < 4:
            print('shape file for cf location is not well set up.')
            pdb.set_trace()
        #conversion to utm
        for i in range(cf_gps_ll.shape[1]):
            cf_gps_utm[:,i] = conv_ll2utm.TransformPoint(*cf_gps_ll[:,i])
    
    elif inputConfig.params_2DFS['flag_cf_format'].split('_')[0] == 'textFile':
        f = open(root_postproc+ inputConfig.params_2DFS['dir_gps'] + inputConfig.params_2DFS['cf_file'])
        lines = f.readlines()
        f.close()
        for i_line, line in enumerate(lines[1:]):
            cf_gps_utm[:,i_line] = line.rstrip().split(' ')[0:3] 
            if flag_Coord_Format == 'latlong':
                cf_gps_utm[:,i_line] = ( conv_ll2utm.TransformPoint(*cf_gps_utm[:,i_line]) )
    
    else: 
        pdb.set_trace()

    
    #load camera location from gps
    ############################
    cameraLocation_file = root_postproc + inputConfig.params_2DFS['dir_gps'] + inputConfig.params_2DFS['cameraLocation_file']
    f = open(cameraLocation_file, 'r')
    lines = f.readlines()
    f.close()
    lines = lines[1:] #remove header
    
    if len(lines) > 1:  # file is coming from helicopterGPS/mergeGpsKestrel.py
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.start_line = 1
        reader.data.splitter.process_line = None
        data = reader.read(cameraLocation_file)
        
        helico_lon   = data['col3']
        helico_lat   = data['col4']
        helico_alt   = data['col7']
        helico_time_ = data['col1']

        helico_time = []
        for time in helico_time_:
            helico_time.append( (datetime.datetime.strptime(time, "%Y-%m-%d-%H:%M:%S") - ignitionTime).total_seconds() )
        
        item = (0.,0.,0.,0.,0.,0.,0.)
        camera_gps = np.array([item]*len(helico_lon),dtype=np.dtype([('time',float),('lon',float),('lat',float),('alt',float),('x',float),('y',float),('z',float)]))
        camera_gps = camera_gps.view(np.recarray)
        camera_gps.time = helico_time
        camera_gps.lon = helico_lon
        camera_gps.lat = helico_lat
        camera_gps.alt = helico_alt

        #conversion to utm
        for i in range(len(helico_lon)):
            camera_gps.x[i], camera_gps.y[i], camera_gps.z[i] = conv_ll2utm.TransformPoint(camera_gps.lon[i],camera_gps.lat[i],camera_gps.alt[i]) 


    #load georef visible image filename
    ###################################
    dir_vis_georef = root_postproc + inputConfig.params_2DFS['dir_vis']
    dir_vis_raw = root_postproc + inputConfig.params_2DFS['dir_vis'][:-1]+'_raw/'
 
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(dir_vis_georef + 'time_filename.txt')
    image_name      = np.array(data['col1'])
    time_image_name = np.array(data['col2'])
    
    file_name_tmp = os.path.basename(image_name[0])
    for i_cc, cc in enumerate(file_name_tmp):
        if cc.isdigit():
            break
    suffix_image_name_vis = file_name_tmp[:i_cc]
    
    nbre_frame = len(image_name)
    item = ('mm',0.,0)
    frame_vis = np.array([item]*nbre_frame,dtype=([('filename','S100'),('time_ignition',float),('id',int)]))
    frame_vis = frame_vis.view(np.recarray)
    for i in range(nbre_frame):
        frame_vis.time_ignition[i] = float(time_image_name[i])
        frame_vis.filename[i]      = image_name[i]
        frame_vis.id[i]            = int(os.path.basename(image_name[i]).split(suffix_image_name_vis)[-1].split('.')[0])


    #load camera location from the pose of the vis images
    ##################################
    if flag_load_location_from_pause : 
        
        #MIR
        dir_homography     = root_postproc+inputConfig.params_2DFS['dir_MIR']+'/geoRef_'+inputConfig.params_2DFS['cameraName']+'/'
        time_MIRframe_w_cf = np.load(dir_homography+'georef_time_frame_saved_array.npz')['arr_0']
        name_MIRframe_w_cf = np.load(dir_homography+'georef_name_frame_saved_array.npz')['arr_0']
        idx = np.where(time_MIRframe_w_cf>=0)
        time_MIRframe_w_cf = time_MIRframe_w_cf[idx]
        name_MIRframe_w_cf = name_MIRframe_w_cf[idx]
        camera_obs_info_mir, _ = fS2D.extract_camera_pause(inputConfig.params_2DFS['camera_model'],  \
                                                   inputConfig.params_2DFS['cameraLocation'],\
                                                   time_MIRframe_w_cf, time_MIRframe_w_cf, name_MIRframe_w_cf, \
                                                   cf_gps_utm, camera_gps, dir_homography, dir_homography,\
                                                   (320,240), high_res_cte, cameraLens=inputConfig.params_2DFS['lens'],\
                                                   flag_print=True)
        
        #visible    
        img_vis_raw_tmp = cv2.imread(glob.glob(dir_vis_raw+'*.JPG')[0])
        cameraDimension = img_vis_raw_tmp.shape[:2]
        camera_obs_info_vis, _ = fS2D.extract_camera_pause('gopro4', 'helico', frame_vis.time_ignition, \
                                                    frame_vis.time_ignition, frame_vis.id, \
                                                    cf_gps_utm, camera_gps, dir_vis_georef[:-1]+'_homo/', dir_vis_georef, \
                                                    cameraDimension, high_res_cte,\
                                                    flag_print=True)
        

    else:
        camera_obs_info_vis = np.load(dir_vis_georef+'camera_obs_info.npy')
        camera_obs_info_vis = camera_obs_info_vis.view(np.recarray)
       
        dir_homography = root_postproc+inputConfig.params_2DFS['dir_MIR']+'/geoRef_'+inputConfig.params_2DFS['cameraName']+'/'
        camera_obs_info_mir = np.load(dir_homography+'camera_obs_info.npy')
        camera_obs_info_mir = camera_obs_info_mir.view(np.recarray)


    # pause stats
    # TO DO
    #pdb.set_trace()


    if flag_load_location_from_pause : 
        mpl.rcdefaults()
        plt.figure()
        plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.y_image,c='b'); plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.y_gps,c='k')
        plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.y_image,c='r'); plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.y_gps,c='k')
        plt.title('y')
        plt.figure()
        plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.x_image,c='b'); plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.x_gps,c='k')
        plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.x_image,c='r'); plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.x_gps,c='k')
        plt.title('x')
        plt.figure()
        plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.z_image,c='b'); plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.z_gps,c='k')
        plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.z_image,c='r'); plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.z_gps,c='k')
        plt.title('z')
        plt.figure()
        ax = plt.subplot(311)
        ax.plot(camera_obs_info_vis.time,camera_obs_info_vis.viewAngle_image,c='b'); plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.viewAngle_gps,c='k')
        ax.plot(camera_obs_info_mir.time,camera_obs_info_mir.viewAngle_image,c='r'); plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.viewAngle_gps,c='k')
        #ax.title('viewAngle')
        ax = plt.subplot(312)
        ax.plot(camera_obs_info_vis.time,camera_obs_info_vis.azimuthAngle_image,c='b'); plt.plot(camera_obs_info_vis.time,camera_obs_info_vis.azimuthAngle_gps,c='k')
        ax.plot(camera_obs_info_mir.time,camera_obs_info_mir.azimuthAngle_image,c='r'); plt.plot(camera_obs_info_mir.time,camera_obs_info_mir.azimuthAngle_gps,c='k')
        #ax.title('azimuthAngle')
        ax = plt.subplot(313)
        ax.plot(camera_obs_info_vis.time,camera_obs_info_vis.tilt_image,c='b')
        ax.plot(camera_obs_info_mir.time,camera_obs_info_mir.tilt_image,c='r')
        #ax.title('azimuthAngle')
        plt.show()


    #fill up arrival time
    ###################################
    if flag_do_arrivalTimevis : 
        res_cte = diag_res_cte
        arrivalTime = np.zeros(res_cte.shape) -999
        if True:
            for i_time, time in enumerate(frame_vis.time_ignition):
            
                #get file name and open file
                idx_vis = np.abs(time - frame_vis.time_ignition).argmin()
                img_vis = cv2.imread(dir_vis_georef + frame_vis.filename[idx_vis])#[:,:,0] [::-1].T
                img_vis_diag = np.zeros([res_cte.shape[0],res_cte.shape[1],3])
                for k in range(img_vis.shape[2]):
                    img_vis[:,:,k] = img_vis[:,:,k][::-1].T
                    img_vis_diag[:,:,k] = fS2D.downgrade_resolution_4nadir(img_vis[:,:,k], diag_res_cte, flag_interpolation='conservative')
               
                # convert to gray scale
                gray = cv2.cvtColor(img_vis,cv2.COLOR_BGR2GRAY)
                gray = fS2D.downgrade_resolution_4nadir(gray, diag_res_cte, flag_interpolation='conservative')

                #extract perimeter of each cluster
                flame_mask = np.zeros(res_cte.shape)
                idx = np.where( (gray > 165) & (res_cte.plotMask==2) )
                if len(idx[0]) != 0:
                    flame_mask[idx] = 1.
                    
                    # check that flame are big enough to start using them
                    s = [[0,1,0], \
                         [1,1,1], \
                         [0,1,0]] # for diagonal
                    labeled_flame, num_cluster = ndimage.label(flame_mask, structure=s )
                    max_cluster_pixel_nbre = 10
                    for i_cluster in range(num_cluster):
                        idx = np.where(labeled_flame==i_cluster+1)
                        #max_cluster_pixel_nbre = max([max_cluster_pixel_nbre,len(idx[0])])
                        if len(idx[0]) <= 3:
                            flame_mask[idx] = 0

                idx = np.where( (flame_mask == 1) & (res_cte.plotMask == 2) & (arrivalTime == -999))
                arrivalTime[idx] = time
                np.save('merde',arrivalTime)

            #interpolation
            idx = np.where(arrivalTime>=0)
            x = res_cte.grid_e[idx]
            y = res_cte.grid_n[idx]
            z = arrivalTime[idx]
            xi = res_cte.grid_e
            yi = res_cte.grid_n
            print('rbf')
            interp = interpolate.Rbf(x, y, z, function='linear')
            arrivalTime = np.array([interp(xi.flatten()[i], yi.flatten()[i]) for i in range(xi.flatten().shape[0])]).reshape(xi.shape)
            idx = np.where(res_cte.plotMask!=2)
            arrivalTime[idx] = -999

        else: 
            arrivalTime = np.load('merde.npy')

        np.save(dir_vis_georef+'arrivalTimevis',arrivalTime)
        plt.imshow(np.ma.masked_where(arrivalTime<0,arrivalTime).T,origin='lower')
        plt.show()
  
    else: 
        arrivalTime = np.load(dir_vis_georef+'arrivalTimevis.npy')
   

    #switch to arrivalTime from mir if present.
    T_arrivalTime_low = 560
    T_arrivalTime     = 600
        

    #loop over MIR frame and find best pose to match arrival time from vis
    #######################################################################
    dir_mir_raw = root_postproc + inputConfig.params_2DFS['dir_MIR'] +'/MAT/'
    
    mat_files = sorted(glob.glob(dir_mir_raw+'*.MAT'))
    
     #load with MIRname lut
    f = open(os.path.dirname(mat_files[0])+'/name_checked.txt','r')
    firstLine = f.readline()
    f.close()
    if 'done!' in firstLine: 
        MIRname_filename_lut = None
    else:
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.splitter.process_line = None
        data = reader.read(os.path.dirname(mat_files[0])+'/name_checked.txt')
        MIRname_filename_lut = np.array([('XX','XX')]*len(data),dtype=np.dtype([('old','S20'),('new','S20')]))
        MIRname_filename_lut = MIRname_filename_lut.view(np.recarray)
        MIRname_filename_lut.old = data['col1']
        MIRname_filename_lut.new = data['col2']

    
   
    path_cf  = root_postproc + inputConfig.params_2DFS['dir_MIR'] +'/cfPixel_'+inputConfig.params_2DFS['cameraName']+'/'
    camera_calibration = fS2D.get_camera_intrinsec_distortion_matrix(inputConfig.params_2DFS['camera_model'], \
                                                                     cameraDimension = (320,240),             \
                                                                     cameraLens      = inputConfig.params_2DFS['lens'] )
   
    #start loop
    idx = np.where(arrivalTime>0)
    arrivalTime_time_range = (arrivalTime[idx].min(), arrivalTime[idx].max())
    for mat_file in mat_files:

        #open mat file
        res = io.loadmat(mat_file)
  
        #MIR name
        MIR_name = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]
        for i_cc, cc in enumerate(MIR_name):
            if not cc.isalpha():
                break
        MIR_number = int(MIR_name[i_cc:])
        MIR_suffix = MIR_name[:i_cc]

        if MIR_number < 32085:
            continue

        print(os.path.basename(mat_file))

        #time
        in_ = np.array(res[MIR_name+'_DateTime'][0],dtype=np.int) 
        in_[-1] = 1.e3 * in_[-1]
        img_time = (datetime.datetime(*in_)-ignitionTime).total_seconds()
        img_mir = res[MIR_name][::-1].T
        nx,ny = img_mir.shape[:2]
        rad_mir = fS2D.planck_radiance(np.array([3.9]*(nx*ny)),img_mir.flatten()).reshape(nx,ny) # convert to radiance
        if inputConfig.params_2DFS['filter_on']:
            filter_transmission = .3
            if inputConfig.params_2DFS['filter_first_last_frame'][0] == 'all': # for all frame
                rad_mir = old_div(rad_mir, filter_transmission)
            else: 
                if (MIR_number >= inputConfig.params_2DFS['filter_first_last_frame'][0]) & (MIR_number <= inputConfig.params_2DFS['filter_first_last_frame'][1]):
                    rad_mir = old_div(rad_mir, filter_transmission)


        if img_time < frame_vis.time_ignition.min(): 
            print('')
            continue

        if (img_time < arrivalTime_time_range[0]) | (img_time > arrivalTime_time_range[1]):
            print('')
            continue

        idx = np.where((arrivalTime>0)&(arrivalTime<=img_time))
        if len(idx[0]) < 10:
            print('')
            continue
       
        

        #check if corner fire info are present
        ########################### 
        if MIRname_filename_lut is not None:
            MIR_name_old = MIR_name
            MIR_name     = MIRname_filename_lut.new[np.where(MIRname_filename_lut.old == MIR_name)][0] 
        else: 
            MIR_name_old = MIR_name
        fileCfPicxel1 = path_cf + 'cfPixel_'+inputConfig.params_2DFS['cameraName']+'_'+MIR_name+'.npy'
        fileCfPicxel2 = path_cf + 'cfPixel_'+inputConfig.params_2DFS['cameraName']+'_'+MIR_name_old +'.npy'
        src_pts = None
        if os.path.isfile(fileCfPicxel1):
            src_pts = np.load(fileCfPicxel1)
        if os.path.isfile(fileCfPicxel2):
            src_pts = np.load(fileCfPicxel2)
        rad_mir_saved = np.copy(rad_mir)
        if src_pts is not None:
      
            dir_homography = root_postproc+inputConfig.params_2DFS['dir_MIR']+'/geoRef_'+inputConfig.params_2DFS['cameraName']+'/'
            H, gcps_cam, gcps_world = np.load(dir_homography+'homography_gcps_'+MIR_name.split('.')[0]+'.npy')
            print('from cf')
            print(H)

            # remove cornerfire for skukuza6
            def label_cluster(rad_mir,rad_threshold=10):
                s = [[1,1,1], \
                     [1,1,1], \
                     [1,1,1]] 
                rad_mir_mask = np.where(rad_mir>rad_threshold, np.ones(rad_mir.shape),np.zeros(rad_mir.shape))
                labeled, num_cluster = ndimage.label(rad_mir_mask, structure=s )
                return  labeled

            labeled = label_cluster(rad_mir)
            mask_cf= np.zeros_like(rad_mir)
            for i_cf, pt in enumerate(np.dstack(src_pts)[0]):
                i,j = np.array(np.round(pt[:2],0),dtype=np.int)
                if labeled[i,j] != 0:
                    idx = np.where(labeled == labeled[i,j])

                if len(idx[0]) > 20:
                    rad_threshold = 10
                    nbre_pixel_in_cluster = len(idx[0])
                    while nbre_pixel_in_cluster > 20:
                        labeled_ = label_cluster(rad_mir,rad_threshold)
                        rad_threshold += .1
                        nbre_pixel_in_cluster = len(np.where(labeled_ == labeled_[i,j])[0])
                    idx =  np.where(labeled_ == labeled_[i,j])
                
                print('remove {:} pts in i_cf = {:}'.format(len(idx[0]),i_cf))
                
                mask_cf[idx] = 1
                rad_mir[idx]=rad_mir.min()

            #plt.imshow(rad_mir_saved.T,origin='lower',vmin=rad_mir.min(),vmax=rad_mir.min()+10,interpolation='nearest')
            #plt.imshow(np.ma.masked_where(mask_cf==0,mask_cf).T,origin='lower',cmap=cm.Greys,alpha=1,interpolation='nearest')
            #plt.show()
            #pdb.set_trace()

        #remove small cluster that might be difficult to locate properly on the vis arrival time map
        rad_threshold = fS2D.planck_radiance(np.array([3.9]),np.array([T_arrivalTime_low]))
        rad_mir_mask = np.where(rad_mir>rad_threshold, np.ones(rad_mir.shape),np.zeros(rad_mir.shape))
        s = [[1,1,1], \
             [1,1,1], \
             [1,1,1]] 
        labeled, num_cluster = ndimage.label(rad_mir_mask, structure=s )
        for i_label in range(num_cluster):
            idx = np.where(labeled == i_label+1)
            if len(idx[0])<50:
                rad_mir[idx] = rad_mir.min()
       
        idx_camera_obs = np.abs(camera_obs_info_vis.time - img_time).argmin()
        x_ref = camera_obs_info_vis.x_image[idx_camera_obs]
        y_ref = camera_obs_info_vis.y_image[idx_camera_obs]
        z_ref = camera_obs_info_vis.z_image[idx_camera_obs]
        vA_ref = camera_obs_info_vis.viewAngle_image[idx_camera_obs]
        aA_ref = camera_obs_info_vis.azimuthAngle_image[idx_camera_obs]
        tA_ref = camera_obs_info_vis.tilt_image[idx_camera_obs]
        
        
        idx_camera_obs = np.abs(camera_obs_info_mir.time - img_time).argmin()
        x_mir = camera_obs_info_mir.x_image[idx_camera_obs]
        y_mir = camera_obs_info_mir.y_image[idx_camera_obs]
        z_mir = camera_obs_info_mir.z_image[idx_camera_obs]
        vA_mir = camera_obs_info_mir.viewAngle_image[idx_camera_obs]
        aA_mir = camera_obs_info_mir.azimuthAngle_image[idx_camera_obs]
        tA_mir = camera_obs_info_mir.tilt_image[idx_camera_obs]

        #load vis frame.
        idx_vis_frame = abs(frame_vis.time_ignition-img_time).argmin()
        img_vis = cv2.imread(dir_vis_georef+frame_vis.filename[idx_vis_frame])#[:,:,0] [::-1].T
        for k in range(img_vis.shape[2]):
            img_vis[:,:,k] = img_vis[:,:,k][::-1].T
        gray = cv2.cvtColor(img_vis,cv2.COLOR_BGR2GRAY)
        
        #extract flame mask
        idx = np.where( (gray > 165) & (high_res_cte.plotMask==2) )
        if len(idx[0]) > 0:
            flame_mask = np.zeros(high_res_cte.shape)
            flame_mask[idx] = 1.
            flame_mask_diag = fS2D.downgrade_resolution_4nadir(flame_mask, diag_res_cte, flag_interpolation='max')

        #extract arrival time perimeter =2 value on flame, =1 elsewere
        arrivalTime_vis_mask = np.where((arrivalTime>0)   &(arrivalTime<=img_time)   ,   np.ones(arrivalTime.shape), np.zeros(arrivalTime.shape))
        if arrivalTime_vis_mask.max()<1:
            print('should not be here')
            pdb.set_trace()
        perimeter_vis,_= fS2D.get_perimeter(arrivalTime_vis_mask,diag_res_cte.plotMask,flag_only_oneZeros=True) 
        idx = np.where((perimeter_vis==1)&(flame_mask_diag==1))
        perimeter_vis[idx] = 2

        idx_burn      = np.where(arrivalTime_vis_mask==1)
        #idx_justAhead = np.where((arrivalTime_vis_mask==0) & (arrivalTime< img_time+30) & (arrivalTime>0) ) 
        idx_unburn    = np.where((arrivalTime_vis_mask==0) )#& (arrivalTime>=img_time+30) & (arrivalTime>0) )
        idx_out       = np.where(diag_res_cte.plotMask!=2)

        arrivalTime_vis_mask[idx_burn]      = (img_time - arrivalTime[idx_burn]) + 1
        #arrivalTime_vis_mask[idx_justAhead] = (arrivalTime[idx_justAhead]-img_time)+1
        arrivalTime_vis_mask[idx_unburn]    = arrivalTime_vis_mask.max()+1
        arrivalTime_vis_mask[idx_out]       = arrivalTime_vis_mask.max()

        #plt.imshow(arrivalTime_vis_mask.T,origin='lower',interpolation='nearest')
        #plt.imshow(np.ma.masked_where(perimeter_vis==0,perimeter_vis).T,origin='lower',interpolation='nearest',cmap=cm.Greys_r)
        #plt.show()
        #pdb.set_trace()

        if perimeter_vis.max() < 1:
            print('')
            continue
        
        coeff_init = np.array([x_ref, y_ref, z_ref, vA_ref, aA_ref, tA_ref])
        coeff_cf  =  np.array([x_mir, y_mir, z_mir, vA_mir, aA_mir, tA_mir])
       
        x_ref, y_ref, z_ref, vA_ref, aA_ref, tA_ref = x_mir, y_mir, z_mir, vA_mir, aA_mir, tA_mir

        x_range = [x_ref-10  ,x_ref+10 ]
        y_range = [y_ref-10  ,y_ref+10 ]
        z_range = [z_ref-10  ,z_ref+10 ]
        vA_range = [vA_ref-5,vA_ref+5]
        aA_range = [aA_ref-5,aA_ref+5]
        tA_range = [tA_ref-5,tA_ref+5]
        coeff_m = np.array([x_range[1]-x_range[0],\
                            y_range[1]-y_range[0],\
                            z_range[1]-z_range[0],\
                            vA_range[1]-vA_range[0],\
                            aA_range[1]-aA_range[0],\
                            tA_range[1]-tA_range[0]])
        coeff_p = np.array([x_range[0],y_range[0],z_range[0],vA_range[0],aA_range[0],tA_range[0]])
  
        args=(img_time, rad_mir, high_res_cte, diag_res_cte, arrivalTime, \
              arrivalTime_vis_mask, len(np.where(arrivalTime_vis_mask!=0)[0]),\
              perimeter_vis,        len(np.where(perimeter_vis!=0)[0]),       \
              np.where(diag_res_cte.plotMask==2,1+np.zeros_like(arrivalTime),np.zeros_like(arrivalTime)),len(np.where(diag_res_cte.plotMask==2)[0]),\
              T_arrivalTime_low,camera_calibration,coeff_m,coeff_p)
        
        if True: # this is to plot georef rad from mir cf pause info on visible
            
            # georef raw mir from MIR pause
            rad_geo = warp_from_location_and_angle(x_mir, y_mir, z_mir, vA_mir, aA_mir, tA_mir, rad_mir, high_res_cte,camera_calibration, flag_interp='fS2D.warp_ir')
            
            
            #load georef MIR from cf
            dir_mir_geo = root_postproc+inputConfig.params_2DFS['dir_MIR']+'/geoRef_'+inputConfig.params_2DFS['cameraName']+'/'
            temp_geo_cf = np.load(dir_mir_geo+'mir_frp_temp_geo_'+MIR_name+'.npy')[2]
            nx,ny = temp_geo_cf.shape
            rad_geo_cf  = fS2D.planck_radiance(np.array([3.9]*(nx*ny)),temp_geo_cf.flatten()).reshape(nx,ny)

            fig = plt.figure(figsize=(16,10))
            dx_h, dy_h = high_res_cte.grid_e[1,0] - high_res_cte.grid_e[0,0], high_res_cte.grid_e[0,1] - high_res_cte.grid_e[0,0]
            dx_d, dy_d = diag_res_cte.grid_e[1,0] - diag_res_cte.grid_e[0,0], diag_res_cte.grid_e[0,1] - diag_res_cte.grid_e[0,0]
            extent_h = (high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_h,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_h)
            extent_d = (diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx_d,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy_d)

            ax = plt.subplot(111)
            ax.imshow(np.transpose(img_vis,[1,0,2]),origin='lower',extent=extent_h)
            ax.imshow(np.ma.masked_where(perimeter_vis==0,perimeter_vis).T,origin='lower',vmin=1,vmax=2,interpolation='nearest',extent=extent_d)
            
            mask_geo = np.where(rad_geo>200, np.ones(rad_geo.shape),np.zeros(rad_geo.shape))
            ax.imshow(np.ma.masked_where(mask_geo!=1,mask_geo).T,origin='lower',cmap=cm.OrRd_r,interpolation='nearest',extent=extent_d,alpha=.5)

            mask_geo_cf = np.where(rad_geo_cf>200, np.ones(rad_geo_cf.shape),np.zeros(rad_geo_cf.shape))
            ax.imshow(np.ma.masked_where(mask_geo_cf!=1,mask_geo_cf).T,origin='lower',cmap=cm.Greys_r,interpolation='nearest',extent=extent_d,alpha=.5)
          
            print('cf/a')
            print(old_div(rad_geo_cf.sum(),rad_geo.sum()))

            #coeff = np.array([0.5,0.5,0.5,0.5,0.5,0.5])
            #args_in = (None,None,None,)+tuple(args)
            #quick_plot(coeff,args_in)
            
            plt.show()
            sys.exit()
        
        dx_h, dy_h = high_res_cte.grid_e[1,0] - high_res_cte.grid_e[0,0], high_res_cte.grid_e[0,1] - high_res_cte.grid_e[0,0]
        dx_d, dy_d = diag_res_cte.grid_e[1,0] - diag_res_cte.grid_e[0,0], diag_res_cte.grid_e[0,1] - diag_res_cte.grid_e[0,0]
        extent_h = (high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_h,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_h)
        extent_d = (diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx_d,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy_d)

        time_now = datetime.datetime.now()
        opt_method = 'brute'
        if opt_method == 'BFG':
            #call BFG
            x0 = np.array([.5,.5,.5,.5,.5,.5])
            args_in = (None,None,None,)+tuple(args)
            res = optimize.minimize(residual_find_best_loc_angle, x0, args=args_in, method='L-BFGS-B',bounds=((0,1),(0,1),(0,1),(0,1),(0,1),(0,1)),options={'eps':.01,'disp':1})
            print(res)
            res = res['x']

        elif opt_method == 'brute':
            #call brute force
            '''
            step_loc   = 1./4
            step_angle = 1./4 
            ranges_param = (slice(0, 1, step_loc),\
                            slice(0, 1, step_loc),\
                            slice(0, 1, step_loc),\
                            slice(0, 1, step_angle),\
                            slice(0, 1, step_angle),\
                            slice(0, 1, step_angle),)
            res = optimize.brute( residual_find_best_loc_angle, ranges_param ,args=args)#, finish=None)   
            '''
           
            res = np.array([.5,.5,.5,.5,.5,.5])
            args_in = (None,None,None,)+tuple(args)
            energy_old, mask_mir, perimeter_vis, residual = residual_find_best_loc_angle(res,*args_in,flag_img_out=True)
            param_range_window = np.array([50,50,50,20,20,20])
            
            args_in = (None,None,None,)+tuple(args)
            quick_plot(res,args_in)
            
            print(res, energy_old)

            #deal with loc
              
            while True:

                #set param range
                x_range  = [x_ref  - param_range_window[0]  ,x_ref + param_range_window[0] ]
                y_range  = [y_ref  - param_range_window[1]  ,y_ref + param_range_window[1] ]
                z_range  = [z_ref  - param_range_window[2]  ,z_ref + param_range_window[2] ]
                vA_range = [vA_ref - param_range_window[3], vA_ref + param_range_window[3] ]
                aA_range = [aA_ref - param_range_window[4], aA_ref + param_range_window[4] ]
                tA_range = [tA_ref - param_range_window[5], tA_ref + param_range_window[5] ]
                coeff_m = np.array([x_range[1]-x_range[0],\
                                    y_range[1]-y_range[0],\
                                    z_range[1]-z_range[0],\
                                    vA_range[1]-vA_range[0],\
                                    aA_range[1]-aA_range[0],\
                                    tA_range[1]-tA_range[0]])
                coeff_p = np.array([x_range[0],y_range[0],z_range[0],vA_range[0],aA_range[0],tA_range[0]])
                
                args=(img_time, rad_mir, high_res_cte, diag_res_cte, arrivalTime, \
                      arrivalTime_vis_mask, len(np.where(arrivalTime_vis_mask!=0)[0]),\
                      perimeter_vis,        len(np.where(perimeter_vis!=0)[0]),       \
                      np.where(diag_res_cte.plotMask==2,1+np.zeros_like(arrivalTime),np.zeros_like(arrivalTime)),len(np.where(diag_res_cte.plotMask==2)[0]),\
                      T_arrivalTime_low,camera_calibration,coeff_m,coeff_p)
                
                #set input for the brute force algo
                step_loc   = 1./50
                param_range = (slice(0, 1, step_loc),slice(0, 1, step_loc),slice(0, 1, step_loc),)

                args_in = ([np.array([0,1,2],)]                   ,\
                           np.delete(res,[0,1,2])                   ,\
                           [np.delete(np.arange(6),[0,1,2]),] ,) + tuple(args)
                full_out = optimize.brute( residual_find_best_loc_angle, param_range ,args=args_in, finish=None, full_output=True)   
               
                #idx = np.where( (full_out[-1] < energy_old) )# & (full_out[-1]> .8*energy_old) )
                #idx_min = full_out[-1][idx].argmin()
                #idx_min = np.unravel_index(idx_min,full_out[-1].shape)

                res[0] = full_out[0][0]
                res[1] = full_out[0][1]
                res[2] = full_out[0][2]
                print(res)
            
                args_in = (None,None,None,)+tuple(args)
                quick_plot(res,args_in)

                pdb.set_trace()

                param_range_window = .8*param_range_window
                x_ref, y_ref, z_ref, vA_ref, aA_ref, tA_ref = res * coeff_m + coeff_p
                res = np.array([.5,.5,.5,.5,.5,.5])

    
        elif opt_method == 'Anneal':
            verbose=True
            plt.ion()
            fig = plt.figure(figsize=(16,10))
            p0 = np.array([.5,.5,.5,.5,.5,.5])
            low_lim  = np.array([0.,0.,0.,0.,0.,0.])
            high_lim = np.array([1.,1.,1.,1.,1.,1.])
            p_sig    = np.array([0.01,0.01,0.01,0.01,0.01,0.01])
            #args_in = ([np.arange(3),],np.array([.5,.5,.5]),[np.arange(3,6),],)+tuple(args)
            args_in = (None,None,None,)+tuple(args)
            res, err, params = runAnneal(wrapResiduals, args_in, p0,
                                         high_lim,low_lim,p_sig,verbose)
        
            
        print(res*coeff_m+coeff_p)
        print('elapse time (min) for {:}: {:}'.format(opt_method,old_div((datetime.datetime.now()-time_now).total_seconds(), 60)))
        
        #fig.savefig(MIR_name+'vis_mir_match.png')
        
        sys.exit()

        print('')
