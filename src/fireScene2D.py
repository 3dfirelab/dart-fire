from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import str
from builtins import range
from builtins import object
from past.utils import old_div
import numpy as np
import cv2
import matplotlib as mpl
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
from scipy import io,ndimage,stats,signal 
import shapefile
from osgeo import gdal,osr,ogr
from scipy import interpolate
from matplotlib import cm
from matplotlib import colors
from matplotlib.offsetbox import TextArea, DrawingArea, OffsetImage, AnnotationBbox
from matplotlib.widgets import Button
import socket
import scipy 
import math 
import asciitable
import pandas
from mpl_toolkits.axes_grid1 import make_axes_locatable
from netCDF4 import Dataset
import importlib 

import warnings
#warnings.filterwarnings('ignore', '.*Polyfit may be poorly conditioned.*','*umber of iterations maxit (set t*',)


#brewed by others
#import transformations as  transformation
import transformation  as  transformation2
#homebrewed
#sys.path.append('./Optris_tools/')
#import read_optris
import eulerangle
sys.path.append('./tools/')
import georefircam_tools as tools
import tools_orthoIrCam as toolsORC
import spectralTools
import interpSplineBT
sys.path.append('../../Factor_number/')


#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  

#######################################################################
def UTMZone(lon, lat):
    return int(old_div((lon + 180), 6)) + 1 


#######################################################
def load_raw_rad_bt(MIRname_filename_lut,mat_file_,MIRname_,filter_on,filter_first_last_frame,flag=None):
    #plot raw image
    ################
    
    res = io.loadmat(mat_file_)
    if MIRname_filename_lut is None:
        keys = res.keys()
        lenkeys = np.array([len(xx) for xx in keys])
        img = res[list(keys)[lenkeys.argmin()]]
    else:
        img = res[MIRname_filename_lut.old[np.where(MIRname_filename_lut.new == MIRname_)][0]][::-1].T
    #transform img in radiance
    nx,ny = img.shape[:2]
    rad_raw = spectralTools.planck_radiance(np.array([3.9]*(nx*ny)),img.flatten()).reshape(nx,ny)
    rad_min_detected = rad_raw.min()
    filter_here_on = False
    #apply filter if on:
    if filter_on:
        filter_transmission = .3
        if filter_first_last_frame[0] == 'all': # for all frame
            rad_raw = rad_raw / filter_transmission
            filter_here_on = True
        else: 
            if (MIR_number >= filter_first_last_frame[0]) & (MIR_number <= filter_first_last_frame[1]):
                rad_raw = rad_raw / filter_transmission
                filter_here_on = True
    
    temp_raw = spectralTools.planck_temperature(np.array([3.9]*(nx*ny)),rad_raw.flatten()).reshape(nx,ny)

    if flag is None:
        return rad_raw, temp_raw
    elif flag == 'return_min_radiance_filter_status':
        return rad_raw, temp_raw, rad_min_detected, filter_here_on


################################################################################
def georef_radiance(radiance, map_pixel, diag_res_cte, radiance_bckgrd,  incr=1., pixel_gridPt_lookUpTable=None):

    dx_diag_res = diag_res_cte.grid_e[1,0]-diag_res_cte.grid_e[0,0]
    dy_diag_res = diag_res_cte.grid_n[0,1]-diag_res_cte.grid_n[0,0]

    #incr =1.
    high_res_cte = np.zeros([int(diag_res_cte.shape[0]*incr),int(diag_res_cte.shape[1]*incr)],dtype=np.dtype([('grid_e',float),('grid_n',float)]))
    high_res_cte = high_res_cte.view(np.recarray)
    dx_high_res = 1./incr * dx_diag_res
    dy_high_res = 1./incr * dy_diag_res
    temp_x, temp_y = np.meshgrid(np.linspace(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx_diag_res, high_res_cte.shape[0]), \
                                                           np.linspace(diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy_diag_res, high_res_cte.shape[1])  )
    high_res_cte.grid_e = temp_x.T
    high_res_cte.grid_n = temp_y.T
    #update new reso
    dx_high_res = high_res_cte.grid_e[1,0]-high_res_cte.grid_e[0,0]
    dy_high_res = high_res_cte.grid_n[0,1]-high_res_cte.grid_n[0,0]

    #map pixel location in the high resolution grid
    
    #idx_map_here = np.zeros([radiance.shape[0]+1,radiance.shape[1]+1,2])
    #idx = np.where(idx_map_here[:,:,0] > -999)
    #index_pt = zip(idx[0],idx[1])
    
    radiance_geo = np.zeros(high_res_cte.shape) + radiance_bckgrd
    world_pixel = map_pixel.reshape(map_pixel.shape[0]*map_pixel.shape[1],2)
    grid_pt       = list(zip(high_res_cte.grid_e.flatten()+.5*dx_high_res,high_res_cte.grid_n.flatten()+.5*dy_high_res))
    grid_pt_idx   = np.arange(high_res_cte.shape[0]*high_res_cte.shape[1])
    
    if pixel_gridPt_lookUpTable is None: 
        
        mPath_camera_polygon = mpPath( [map_pixel[0,0,:],map_pixel[-1,0,:],map_pixel[-1,-1,:],map_pixel[0,-1,:] ])

        nbre_zone = 16
        zone_limit_i = np.array(np.arange(nbre_zone+1,dtype=np.int)*radiance.shape[0]/nbre_zone, dtype=int)
        zone_limit_j = np.array(np.arange(nbre_zone+1,dtype=np.int)*radiance.shape[1]/nbre_zone, dtype=int)
        zone_map = np.zeros(radiance.shape)
        mPath_zone_polygon = [] 
        zone_polygon = [] 
        ii_zone = 0
        for j_zone in range(zone_limit_j.shape[0]-1):
            for i_zone in range(zone_limit_i.shape[0]-1):
                zone_map[zone_limit_i[i_zone]:zone_limit_i[i_zone+1]+1,zone_limit_j[j_zone]:zone_limit_j[j_zone+1]+1] = ii_zone
                
                zone_polygon.append([         map_pixel[zone_limit_i[i_zone]    ,zone_limit_j[j_zone]    ],  \
                                              map_pixel[zone_limit_i[i_zone+1]  ,zone_limit_j[j_zone]    ],  \
                                              map_pixel[zone_limit_i[i_zone+1]  ,zone_limit_j[j_zone+1]  ],  \
                                              map_pixel[zone_limit_i[i_zone]    ,zone_limit_j[j_zone+1]] ] )

                mPath_zone_polygon.append( mpPath(zone_polygon[-1]) )

                ii_zone += 1

        nbre_zone = ii_zone
        polygon = [[] for i_zone in range(nbre_zone)]
        mPath_polygon = [[] for i_zone in range(nbre_zone)]
        mPath_polygon_index_lookUpTable = [[] for i_zone in range(nbre_zone)]
        for i_zone in range(nbre_zone):
        
            idx = np.where(zone_map == i_zone)
            for i_pt, [i,j] in enumerate(zip(idx[0],idx[1])):
                mPath_polygon[i_zone].append( mpPath( [map_pixel[i,j,:],map_pixel[i+1,j,:],map_pixel[i+1,j+1,:],map_pixel[i,j+1,:] ]) )
                mPath_polygon_index_lookUpTable[i_zone].append([i,j])
                polygon[i_zone].append([map_pixel[i,j,:],map_pixel[i+1,j,:],map_pixel[i+1,j+1,:],map_pixel[i,j+1,:] ])

        radius = .5*max([dx_diag_res, dy_diag_res]) 
        idx = np.where(radiance_geo>-999)
        pixel_gridPt_lookUpTable = np.zeros(radiance_geo.shape) - 999
        pixel_index_table = np.arange(radiance.shape[0]*radiance.shape[1]).reshape(radiance.shape)
        last_zone=0; last_polygone = 0
        for i_pt_grid in range(radiance_geo.flatten().shape[0]):
            index_grid, index_cam, last_zone, last_polygone =\
                         regrid_irregular_grid(                              \
                                      i_pt_grid, grid_pt, grid_pt_idx,                \
                                      mPath_camera_polygon,                           \
                                      mPath_zone_polygon,nbre_zone,                   \
                                      mPath_polygon, mPath_polygon_index_lookUpTable, \
                                      #radius, high_res_cte.shape, 0,0 )
                                      radius, high_res_cte.shape, last_zone, last_polygone )
            
            if index_grid is not None:
                if radiance_geo[index_grid] != radiance_bckgrd:
                    radiance_geo[index_grid] = 0.5* ( radiance[index_cam ] + radiance_geo[index_grid] )
                else:
                    radiance_geo[index_grid] = radiance[index_cam ]
                
                pixel_gridPt_lookUpTable[index_grid] = pixel_index_table[tuple(index_cam)]
                
        #plt.scatter(world_pixel[:,0],world_pixel[:,1],c='r')
        #plt.imshow(radiance_geo.T,origin='lower',interpolation='nearest', extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,\
        #                                                                          high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))
        #plt.figure()
        #plt.imshow(pixel_gridPt_lookUpTable.T,origin='lower',interpolation='nearest', extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,\
        #                                                                          high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))
        #plt.show()
        #pdb.set_trace()
  
    else:
        for i_pt_grid in range(radiance_geo.flatten().shape[0]):
            index_cam = pixel_gridPt_lookUpTable.flatten()[i_pt_grid]
            if index_cam != -999:
                index_grid = np.unravel_index(grid_pt_idx[i_pt_grid],radiance_geo.shape)
                radiance_geo[index_grid] = radiance[np.unravel_index(int(index_cam),radiance.shape)]

    
    return toolsORC.downgrade_resolution_4nadir(radiance_geo, diag_res_cte.shape, flag_interpolation='conservative'), pixel_gridPt_lookUpTable


##########################################
def PolygonArea(vertices):
    x, y = np.dstack(vertices)[0] 
    return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))



##########################################
def get_map_size_pixels(img, M, location_pixel=None,extra_layer=0): 
    
    map_pixel_location = map_world_pixel_location(img, M, location_pixel=location_pixel,extra_layer=extra_layer)
    
    pixel_size = pixel_size_from_map_pixel_loaction(map_pixel_location)

    return map_pixel_location, pixel_size


##########################################
def pixel_size_from_map_pixel_loaction(map_pixel_location):
    pixel_size = np.zeros([map_pixel_location.shape[0]-1,map_pixel_location.shape[1]-1])
    idx = np.where(pixel_size ==0)
    
    for [i,j] in zip(idx[0],idx[1]):
            
        corner_ll = map_pixel_location[i  , j ,:]
        corner_lr = map_pixel_location[i+1,j  ,:]
        corner_ur = map_pixel_location[i+1,j+1,:]
        corner_ul = map_pixel_location[i  ,j+1,:]
    
        coord_pts = np.array([corner_ll,corner_lr,corner_ur,corner_ul])
        corner_world = [tuple(pt-coord_pts[0,:]) for pt in coord_pts]

        pixel_size[i,j] = PolygonArea(corner_world)
        
        #if (extra_layer !=0) & (pixel_size[i,j]> 64):
        #    [plt.scatter(corner_world_[0],corner_world_[1]) for corner_world_ in corner_world]
        #    pdb.set_trace()
    

    return pixel_size


##########################################
def map_world_pixel_location(radiance, M, location_pixel=None,extra_layer=0): 
   
    #dx = data_res_cte.grid_e[1,0] - data_res_cte.grid_e[0,0]
    #dy = data_res_cte.grid_n[0,1] - data_res_cte.grid_n[0,0]
    
    lim_w = .01

    i_s = 0                      - extra_layer
    i_e = radiance.shape[0] + 1  + extra_layer
    i_idx = np.arange(i_s, i_e, 1)
    j_s = 0                      - extra_layer
    j_e = radiance.shape[1] + 1  + extra_layer
    j_idx = np.arange(j_s, j_e, 1)
    ii, jj = np.meshgrid(i_idx,j_idx)
    ii = ii.T
    jj = jj.T

    pt_cam = np.dstack((ii.flatten(),jj.flatten()))[0]
    out = np.zeros([ii.shape[0],ii.shape[1],2])

    #if extra_layer!=0:
    #    pdb.set_trace()
    #tmp = np.zeros([radiance.shape[0]+1,radiance.shape[1]+1])
    #idx2 = np.where(tmp ==0) #all point
    #out = np.zeros([tmp.shape[0],tmp.shape[1],2])
    #tmp = None
    
    #if extra_layer!=0:
    #    pdb.set_trace()

    #cam_pixel = []
    world_pixel = np.zeros([pt_cam.shape[0],2]) - 999
    flag_ipt_ok = np.zeros(pt_cam.shape[0])
    for i_pt, pt in enumerate(pt_cam):
        
        if location_pixel is None:
            cam_pixel = pt
        else:
            cam_pixel = [ location_pixel[0][tuple(pt)] , location_pixel[1][tuple(pt)] ]
        
        tmp = np.matrix.dot(M,[cam_pixel[0],cam_pixel[1],1])
        if tmp[2]> lim_w :
            world_pixel[i_pt,:] = [old_div(tmp[0],tmp[2]), old_div(tmp[1],tmp[2])]
            flag_ipt_ok[i_pt] = tmp[2]

   # if extra_layer!=0:
   #     world_pixel2 = np.zeros([pt_cam.shape[0],2])
   #     for i_pt, pt in enumerate(pt_cam):
   #         
   #         if location_pixel is None:
   #             cam_pixel = pt
   #         else:
   #             cam_pixel = [ location_pixel[0][tuple(pt)] , location_pixel[1][tuple(pt)] ]
   #         
   #          tmp = np.matrix.dot(M,[cam_pixel[0],cam_pixel[1],1])
   #          if tmp[2]>0:
   #              world_pixel2[i_pt,:] = [tmp[0]/tmp[2], tmp[1]/tmp[2]]
   #

    #coord_pts_in = np.dstack((cam_pixel[:,0],cam_pixel[:,1]))[0]
    #coord_pts_in = np.array(coord_pts_in,dtype= np.float32).reshape(-1,1,2)
    #world_pixel = cv2.perspectiveTransform(coord_pts_in,M).reshape(coord_pts_in.shape[0],2)

    #tree_neighbour = scipy.spatial.cKDTree(zip(data_res_cte.grid_e.flatten(),data_res_cte.grid_n.flatten()))
    #distances, indicies = tree_neighbour.query(world_pixel, k = 1)
    #index_lookupTable = np.arange(data_res_cte.shape[0]*data_res_cte.shape[1]).reshape(data_res_cte.shape)
    #index_pt = zip(idx[0],idx[1])
    
    #if extra_layer!=0:
    #    plt.scatter(world_pixel[:,0,], world_pixel[:,1])
    #    #plt.scatter(world_pixel2[:,0,], world_pixel2[:,1],c='r',s=100)
    #    plt.show()
    #    pdb.set_trace()
    
    idx = np.where(out[:,:,0] > -999)
    out_flag = np.zeros([out.shape[0],out.shape[1]])
    for i_pt, [i,j] in enumerate(zip(idx[0],idx[1])):
        if  flag_ipt_ok[i_pt] > lim_w:
            out[i,j,:] = world_pixel[i_pt,:2]
            out_flag[i,j] = 1
        else:
            out_flag[i,j] = 0
    
    #if extra_layer!=0:
    #    plt.imshow(out[:,:,0].T,origin='lower',interpolation='nearest')
    #    plt.figure()
    #    plt.imshow(out[:,:,1].T,origin='lower',interpolation='nearest')
    #    plt.show()
    #    pdb.set_trace()

    #plt.imshow(out_flag.T,origin='lower')
    #plt.figure()
    #plt.imshow(np.ma.masked_where(out_flag==0, out[:,:,0]).T,origin='lower',interpolation='nearest')
    #plt.show()
    #pdb.set_trace()

    idx_missing_val = np.where(out_flag == 0)
    if len(idx_missing_val[0]) > 0: # extrapolate value
        
        idx_known_pt = np.where(out_flag == 1)
        #ii =[]; jj =[]
        x=[]; y=[]
        for [i,j] in zip(idx_known_pt[0],idx_known_pt[1]):
            #ii.append(i)
            #jj.append(j)
            x.append(out[i,j,0])
            y.append(out[i,j,1])
       
        ii = sorted(set(idx_known_pt[0]))
        jj = sorted(set(idx_known_pt[1]))


        #pdb.set_trace()
        '''
        tck_x = scipy.interpolate.bisplrep(ii, jj, x, w=None, xb=0, xe=out.shape[0], yb=0, ye=out.shape[1], kx=1, ky=1, \
                                         task=0, s=None, eps=1e-16, tx=None, ty=None, full_output=0, nxest=None, nyest=None, quiet=1)
        tck_y = scipy.interpolate.bisplrep(ii, jj, y, w=None, xb=0, xe=out.shape[0], yb=0, ye=out.shape[1], kx=1, ky=1, \
                                         task=0, s=None, eps=1e-16, tx=None, ty=None, full_output=0, nxest=None, nyest=None, quiet=1)

        for [i,j] in zip(idx_missing_val[0],idx_missing_val[1]):
            out[i,j,0] = interpolate.bisplev(i,j,tck_x)
            out[i,j,1] = interpolate.bisplev(i,j,tck_y)
        '''
        ii = np.array(ii)
        jj = np.array(jj)
        x = np.array(x).reshape(ii.shape[0],jj.shape[0])
        y = np.array(y).reshape(ii.shape[0],jj.shape[0])

        rect_bi_var_spline_x = scipy.interpolate.RectBivariateSpline(ii, jj, x, bbox=[0, out.shape[0], 0, out.shape[1]], kx=1, ky=1)
        rect_bi_var_spline_y = scipy.interpolate.RectBivariateSpline(ii, jj, y, bbox=[0, out.shape[0], 0, out.shape[1]], kx=1, ky=1)
        for [i,j] in zip(idx_missing_val[0],idx_missing_val[1]):
            out[i,j,0] = rect_bi_var_spline_x.ev(i,j)
            out[i,j,1] = rect_bi_var_spline_y.ev(i,j)

        #plt.imshow(out[:,:,0].T,origin='lower',interpolation='nearest')
        #plt.figure()
        #plt.imshow(out[:,:,1].T,origin='lower',interpolation='nearest')
        #plt.show()
        #pdb.set_trace()

        #mm = out.reshape(world_pixel.shape[0],2)
        #plt.scatter(mm[:,0,], mm[:,1])
        #plt.show()
        #pdb.set_trace()


    return out


##########################################################
def regrid_irregular_grid(i_pt_grid, grid_pt, grid_pt_idx,                         \
                          mPath_camera_polygon,                                    \
                          mPath_zone_polygon,nbre_zone,                            \
                          mPath_polygon, mPath_polygon_index_lookUpTable,          \
                          radius, grid_dimension,last_zone,last_polygone ):

    if mPath_camera_polygon.contains_point(grid_pt[i_pt_grid],radius=radius): # if i_pt_grid in the camera
        
        #print i_pt_grid, '\r', 
        for i_zone in np.roll(list(range(nbre_zone)),-1*last_zone+1): # if i_pt_grid in the zone
            
            flag_find_zone = False
            if mPath_zone_polygon[i_zone].contains_point(grid_pt[i_pt_grid],radius=radius):
                flag_find_zone = True
                last_zone = i_zone 
                flag = []
                for i_poly in np.roll(list(range(len(mPath_polygon[i_zone]))), -1*last_polygone+1):
                    if mPath_polygon[i_zone][i_poly].contains_point(grid_pt[i_pt_grid],radius=radius): 
                        last_polygone = i_poly
                        index_cam = mPath_polygon_index_lookUpTable[i_zone][last_polygone]
                        #for vv in polygon[len(flag)-1]:
                        #    plt.scatter(vv[0],vv[1])
                        #plt.scatter(grid_pt[i_pt_grid][0],grid_pt[i_pt_grid][1])
                        #plt.show()
                    
                        return np.unravel_index(grid_pt_idx[i_pt_grid], (grid_dimension) ), tuple(index_cam), last_zone,last_polygone

        if not flag_find_zone:
            # happen when points are on the edge 
            return None, None,0, 0

            #plt.scatter(grid_pt[i_pt_grid][0],grid_pt[i_pt_grid][1],c='r',s=100)
            #for vertices in mPath_camera_polygon.vertices:
            #    plt.scatter(vertices[0],vertices[1],c='g',s=80)
            # 
            #for i_zone in range(nbre_zone): 
            #    for vertices in mPath_zone_polygon[i_zone].vertices:
            #        plt.scatter(vertices[0],vertices[1],c='k')
            #plt.show() 
            #pdb.set_trace()

    else:
        return None, None,0,0



######################################################
def func_star_flameDepth(args__):
    """Function to split input arguments,    
    """
    res = get_flame_depth(*args__) 
    return res



######################################################################
def get_flame_depth(time,time_saved,time_resolution, frame_vis,        \
                    front,ff_flow,         \
                    diag_res_cte,                    \
                    high_res_cte, frp_hr,     \
                    dx,dy,dx_high_res,dy_high_res,flag_parallel,path_vis):
   
    flame_depth_here = np.zeros(diag_res_cte.grid_e.shape) - 999

    if not flag_parallel : 
        #load visible
        idx_vis = np.abs( time - frame_vis.time_ignition).argmin()
        if ( abs(time - frame_vis.time_ignition[idx_vis]) < .2*time_resolution) : # only print frame where the vis image is not too far apart
            
            print('t = ', time, frame_vis.time_ignition[idx_vis])
            
            img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis])
            for i in range(img_vis.shape[2]):
                img_vis[:,:,i] = img_vis[:,:,i][::-1].T
             
            plt.figure(figsize=(12,9))
            plt.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,img_vis[:,:,0]).T,interpolation='nearest',origin='lower',\
                           extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)
            plt.imshow(np.ma.masked_where( front!=1, front).T,origin='lower',interpolation='nearest',cmap=cm.Greys,\
                extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy))
            plt.show()
            #pdb.set_trace()
       
        else:
            print('t= ', time)

        return flame_depth_here


    # loop over each point and get the lenght of the frp tail on the high resolution map
    #####################################
    idx_pts_ff = np.where(front==1)
    pts_ff = np.dstack( (diag_res_cte.grid_e[idx_pts_ff],diag_res_cte.grid_n[idx_pts_ff]) )[0]
    pts_ff_index = list(zip(idx_pts_ff[0],idx_pts_ff[1]))
    nbre_pts = pts_ff.shape[0]

    for i_nei,pt in enumerate(pts_ff):

        flame_depth_ = -999.  

        #frp in the flame trail
        normal_ff_here = np.array([ff_flow.normal_x[pts_ff_index[i_nei]],ff_flow.normal_y[pts_ff_index[i_nei]]])
        d_vec = .5*np.mean([dx,dy])
        pt_along_trail = []
        frp_along_trail = []
        for i in range(20): # max of 20m
            next_pt = pt - i * d_vec * normal_ff_here
            
            next_idx_hr = np.where( (np.abs(high_res_cte.grid_e-next_pt[0])<old_div(dx_high_res,2)) & (np.abs(high_res_cte.grid_n-next_pt[1])<old_div(dy_high_res,2)) )
            next_idx_lr = np.where( (np.abs(diag_res_cte.grid_e-next_pt[0]             )<old_div(dx,2))          & (np.abs(diag_res_cte.grid_n-next_pt[1])<old_div(dy,2))                       )
            
            if (len(next_idx_hr[0]) !=1) | (len(next_idx_lr[0]) !=1) : 
                pdb.set_trace()
            distance_to_ff_lr_index = np.sqrt( ((np.dstack(next_idx_lr)[0][0]-np.array(pts_ff_index[i_nei]))**2).sum() )
            
            if (distance_to_ff_lr_index != 0) & ( (front[next_idx_lr]==1) | (diag_res_cte.arrivalTime[next_idx_lr]<=0) ):
                break

            pt_along_trail.append(pt - i * d_vec * normal_ff_here  )
            frp_along_trail.append(frp_hr[next_idx_hr])

        pt_along_trail = np.array(pt_along_trail)
        frp_along_trail = np.array(frp_along_trail)
        distance_2ff = np.array([ np.sqrt(((pt_-pt_along_trail[0])**2).sum()) for pt_ in  pt_along_trail ])
        
        if frp_along_trail.max()<10: 
            flame_depth_ = min([2., distance_2ff.max()])
        else:
            frp_max = frp_along_trail.max()
            #flag_reach_max = False
            flag_frp_goingUp = True
            frp_previous = frp_along_trail[0]
            for i_, frp_ in enumerate(frp_along_trail):
                #print ''
                #print i_, frp_, 1.5* frp_along_trail[0], frp_max,'--d', distance_2ff[i_], 
                if i_ == 0:
                    continue
                if (frp_ == frp_max):
                    flag_frp_goingUp = False
                    if distance_2ff[i_]>2.:
                        flame_depth_ = 2.
                        break

                #if flag_frp_goingUp:
                #    if (frp_ > 1.5* frp_along_trail[0]) & (distance_2ff[i_]>2.):
                #        flame_depth_ = 2.
                #        break



                #if frp_ == frp_max:
                #    flag_reach_max = True
                if (not flag_frp_goingUp) & (frp_ <= frp_max*.7):
                    flame_depth_ = max([2.,distance_2ff[i_-1]])
                    break

                frp_previous = frp_

        if flame_depth_here[pts_ff_index[i_nei]] != -999: 
            pdb.set_trace()
        flame_depth_here[pts_ff_index[i_nei]] = flame_depth_

        if (not flag_parallel) & ( (flame_depth_ == 0) | (flame_depth_>10) ):
        #if (not flag_parallel):
            plt.figure(figsize=(15,7))
            ax = plt.subplot(121)
            ax.plot(distance_2ff,frp_along_trail,marker='o')
            ax.axvline(x=flame_depth_,c='r')
            ax.set_title('flame depth = {:4.1f}'.format(flame_depth_))
            ax = plt.subplot(122)

            mask = (diag_res_cte.plotMask!=2) | (diag_res_cte.arrivalTime<0) 
            #im = ax.imshow(np.ma.masked_where(mask,data_cte.arrivalTime).T,interpolation='nearest',origin='lower',\
            #        extent=(grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy),alpha=0.5)
            #vmin = np.ma.masked_where(mask,data_cte.arrivalTime).min()
            #vmax = np.ma.masked_where(mask,data_cte.arrivalTime).max()
            
            im = ax.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,frp_hr).T,interpolation='nearest',origin='lower',\
                    extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)

            ax.imshow(np.ma.masked_where(front!=1, front).T,origin='lower',interpolation='nearest',cmap=cm.Greys_r,\
                    extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy))
            
            for i, pt in enumerate(pt_along_trail):
                if i == 0:
                    ax.scatter(pt[0]+old_div(dx,2),pt[1]+old_div(dy,2),c='r',s=100)
                else:
                    ax.scatter(pt[0]+old_div(dx,2),pt[1]+old_div(dy,2),c='w')
            
            mask = (front !=1)
            #ax.quiver(np.ma.masked_where(mask,diag_res_cte.grid_e+.5*dx),np.ma.masked_where(mask,diag_res_cte.grid_n+.5*dy),
            #       np.ma.masked_where(mask,ff_flow.normal_x),np.ma.masked_where(mask,ff_flow.normal_y),np.ma.masked_where(mask,ff_flow.ros),
            #       units='x',scale=.1,cmap=cm.Greys)
            plt.show()
            pdb.set_trace()


    '''
    # print flame depth
    plt.figure(figsize=(14,10))
    #mask = (plotMask!=2) | (data_cte.arrivalTime<0) 
    #im = plt.imshow(np.ma.masked_where(mask,data_cte.arrivalTime).T,interpolation='nearest',origin='lower',extent=(grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy),alpha=0.5)
    #vmin = np.ma.masked_where(mask,data_cte.arrivalTime).min()
    #vmax = np.ma.masked_where(mask,data_cte.arrivalTime).max()
    
    #im = plt.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,img_vis[:,:,0]).T,interpolation='nearest',origin='lower',\
    #                          extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)

    im = plt.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,frp_hr).T,interpolation='nearest',origin='lower',\
                   extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)

    #mask = (plotMask!=2) | (fireScene2D.temp <= T_residTime_max) # T_arrivalTime)
    #im = plt.imshow(np.ma.masked_where(mask,data_cte.arrivalTime).T,interpolation='nearest',origin='lower',extent=(grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy),\
    #        vmin=vmin,vmax=vmax)
    
    #plt.colorbar(im)
    #plt.contour(grid_e+.5*dx,grid_n+.5*dy,fireScene2D.front,[0,1],color='k',cmap=cm.Greys_r)
    im = plt.imshow(np.ma.masked_where( (flame_depth_here<=0), flame_depth_here).T,origin='lower',interpolation='nearest',cmap=cm.Greys,\
                    extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy))
    plt.colorbar(im)

    plt.title('t={:5.2f}s'.format(time))

    mask = (front !=1) #| (fireScene2D.ros <= 0)
    #plt.quiver(np.ma.masked_where(mask,diag_res_cte.grid_e+.5*dx),np.ma.masked_where(mask,diag_res_cte.grid_n+.5*dy),
    #           np.ma.masked_where(mask,ff_flow.normal_x),np.ma.masked_where(mask,ff_flow.normal_y),color='pink', #np.ma.masked_where(mask,ff_flow.ros),
    #           #np.ma.masked_where(mask,ff_flow.normal_x),np.ma.masked_where(mask,ff_flow.normal_y),np.ma.masked_where(mask,ff_flow.ros),
    #           units='x',scale=.1)
    #plt.colorbar()

    plt.show()
    pdb.set_trace()
    '''
   
    return flame_depth_here


######################################################
def func_star_flame_depth2(args__):
    """Function to split input arguments,    
    """
    res = get_flame_depth2(*args__) 
    return res[0] # return only flame depth


##############################################################
def get_flame_depth2(time, frame_vis, path_vis, high_res_cte, normal_x, normal_y, dx_high_res, dy_high_res):

    flame_depth = np.zeros(high_res_cte.shape)

    #print time
    idx_vis = np.abs(time - frame_vis.time_ignition).argmin()
    img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis].decode())#[:,:,0] [::-1].T
    for k in range(img_vis.shape[2]):
        img_vis[:,:,k] = img_vis[:,:,k][::-1].T

    gray = cv2.cvtColor(img_vis,cv2.COLOR_BGR2GRAY)

    #plt.imshow(gray.T,origin='lower',cmap=cm.Greys_r)

    #extract perimeter of each cluster
    flame_mask = np.zeros(high_res_cte.shape)
    idx = np.where( (gray > 165) & (high_res_cte.plotMask==2) )
    if len(idx[0]) == 0:
        #return [[],[]], flame_depth,flame_depth
        return flame_depth , np.zeros_like(flame_mask)+999, flame_mask
    flame_mask[idx] = 1.
    #plt.imshow(np.ma.masked_where(flame_mask==0,flame_mask).T,origin='lower')
    #plt.show()


    flame_perimeter_tag_pt, flame_perimeter_tag_ct,flame_perimeter_  = get_perimeter(flame_mask, high_res_cte.plotMask,contour_nbre_pixel_threshold=5,\
                                                                                     flag_remove_peninsula=False,\
                                                                                     flag_return_mask=True,\
                                                                                     flag_fillUp=True)

    idx_pts_ff = np.where(flame_perimeter_tag_pt>0)
    
    if len(idx_pts_ff[0]) ==0:
        #return [[],[]], flame_depth,flame_depth
        return flame_depth, flame_perimeter_tag_ct, flame_mask

    pts_ff = np.dstack( (high_res_cte.grid_e[idx_pts_ff],high_res_cte.grid_n[idx_pts_ff]) )[0]
    pts_ff_index = list(zip(idx_pts_ff[0],idx_pts_ff[1]))
    nbre_pts = pts_ff.shape[0]
    #tmp = np.zeros(high_res_cte.shape)
    for i_nei,pt in enumerate(pts_ff):

        flame_depth_ = -999.  
        
        normal_ff_here = np.array([normal_x[pts_ff_index[i_nei]],normal_y[pts_ff_index[i_nei]]])
        d_vec = .1*np.mean([dx_high_res,dy_high_res])
        pt_along_trail = []
        for i in range(200): # max of 20m
            next_pt = pt - i * d_vec * normal_ff_here
            
            next_idx_hr = np.where( (np.abs(high_res_cte.grid_e-next_pt[0])<=old_div(dx_high_res,2)) & (np.abs(high_res_cte.grid_n-next_pt[1])<=old_div(dy_high_res,2)) )
            if len(next_idx_hr[0]) != 1:
                continue
                #pdb.set_trace()
                #next_idx_hr = (np.array(next_idx_hr[0][0]), np.array(next_idx_hr[1][1])) 
            
            if (next_idx_hr[0] ==  pts_ff_index[i_nei][0]) & (next_idx_hr[1] ==  pts_ff_index[i_nei][1]): # if same point continue
                continue
            
            if (high_res_cte.plotMask[next_idx_hr] != 2) | (flame_mask[next_idx_hr] != 1):  # if out of the plot or the mask flame stop
                break
            
            flame_depth_ =  np.sqrt( ((np.array(pt)-np.array([high_res_cte.grid_e[next_idx_hr][0],high_res_cte.grid_n[next_idx_hr][0]]))**2).sum() )
        
        #if flame_depth_ > 0 : 
        #    tmp[pts_ff_index[i_nei]] = 1

        flame_depth[pts_ff_index[i_nei]] = max([flame_depth_,flame_depth[pts_ff_index[i_nei]]])

    #idx = np.where(flame_depth!=0)
    return flame_depth , flame_perimeter_tag_ct, flame_mask


#####################################################
def extract_flame_depth_FI(flag_flame_depth_method,cameraName, time_line, frame_vis, path_vis, time_resolution,T_arrivalTime, T_flamedepth, diag_res_cte, high_res_cte, high_res_time, \
                           out_dir_fireScene,vis_image_ref,time_saved,frp_to_HRR_ratio,FI_correction_factor,\
                           flag_parallel=False):

    #flag_parallel = True

    dx_high_res,dy_high_res = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]
    dx,dy = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]
    
    ff_flow = np.load(out_dir_fireScene+'ff_flow.npy')  
    ff_flow = ff_flow.view(np.recarray)

    #print 'compute flame depth: it is read now from previous run' 
    #ff_flow.flameDepth = np.load('/home/paugam/ff_flow_flameDepth.npy')['flameDepth']
  
    if True:
        if flag_flame_depth_method == 'MIRcam':
            print('compute flame depth form MIR image') # : 
            if not str(T_flamedepth).isdigit() :
                print('')
                print('Temperature of flame depth threshold')
                print('')
                pdb.set_trace()

            #init ff_flow
            flameDepth_here = np.zeros(ff_flow.shape) - 999
     
            #loop over the point and compute flameDepth and fi 
            for i_time, time in enumerate(time_line[:-1]):
               
                #open fire scene
                tmp, firescene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) )
                if tmp != time:
                    print('wrong time in firescene2D at time ', time) 
                    pdb.set_trace()
                
                #get point on the ff
                pts = np.where( (firescene2D.front == 1) & (firescene2D.temp >= T_arrivalTime ) )
                
                #for each point get temperature variation along the normal direction
                for [i_pt,j_pt] in zip(pts[0],pts[1]):
                    
                    pt     = np.array([i_pt,j_pt])
                    normal = np.array([ff_flow.normal_x[i_pt,j_pt],ff_flow.normal_y[i_pt,j_pt]])
                    dx_sample = 0.5

                    temp_trail = []
                    dist = []
                    pt_along = []
                    previous_pt = None
                    for ii in range(100):
                        next_pt = pt - ii * dx_sample * normal
                        next_pt = np.array(np.round(next_pt,0),dtype=np.int)

                        if diag_res_cte.plotMask[next_pt[0],next_pt[1]] != 2:
                            break

                        if previous_pt is not None:
                            if np.array( [(previous_pt[0]-next_pt[0])**2, (previous_pt[1]-next_pt[1])**2 ]).sum() == 0 :
                                continue    
                         
                        pt_along.append(next_pt)
                        temp_trail.append(firescene2D.temp[next_pt[0],next_pt[1]])
                        dist.append(ii * dx_sample )

                        previous_pt = next_pt

                    temp_trail = np.array(temp_trail)
                    dist    = np.array(dist)
          
                    if temp_trail.shape[0] < 2: #point on the edge
                        #print '1'; pdb.set_trace()
                        break

                    if (temp_trail[0] < T_arrivalTime) | (temp_trail[1] < T_arrivalTime):
                        #print '2'; pdb.set_trace()
                        break

                    if (max(temp_trail[:2]) <  T_flamedepth):
                        #print '3'; pdb.set_trace()
                        break

                    for i_trail, temp in enumerate(temp_trail[1:]):
                        if temp < T_flamedepth:
                            distance_2ff = np.sqrt( (( np.array([dx,dy])*(pt - pt_along[i_trail+1]) )**2).sum() ) # +1 because of the loop starting at idx 1
                            flameDepth_here[pt[0],pt[1]] = max([flameDepth_here[pt[0],pt[1]],distance_2ff])
                            break

                    if False:
                    #if time > 0:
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
                        mpl.rcParams['figure.subplot.top'] = .92
                        mpl.rcParams['figure.subplot.bottom'] = .13
                        mpl.rcParams['figure.subplot.hspace'] = 0.05
                        mpl.rcParams['figure.subplot.wspace'] = 0.15
                        fig = plt.figure(figsize=(14,6))
                        
                        ax = plt.subplot(122)
                        ax.plot(dist,temp_trail,'-o',c='k',label=r'$T_{pixel}$')
                        ax.axvline(x=dist[i_trail+1],c='k',linestyle='--',label='flame depth')
                        ax.axhline(y=T_flamedepth,c='k',linestyle=':',label='$T_{depth}$ threshold')
                        
                        handles, labels = ax.get_legend_handles_labels()
                        ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False)

                        ax.set_title('{:6.3f}'.format(flameDepth_here[pt[0],pt[1]]))
                        ax.set_xlabel('distance to fire front (m)')
                        ax.set_ylabel(r'$T_{pixel}$ (K)')

                        ax = plt.subplot(121)
                        ax.set_title(r'$T_{pixel}$'+' at t = {:3.1f} s'.format(time))
                        ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,firescene2D.temp).T,origin='lower',interpolation='nearest')
                        idx = np.where(diag_res_cte.plotMask==2)
                        ax.set_xlim(idx[0].min()-3,idx[0].max()+3)
                        ax.set_ylim(idx[1].min()-3,idx[1].max()+3)
                        ax.axes.set_aspect('equal')
                        ax.set_axis_off()
                        ax.imshow(np.ma.masked_where(firescene2D.front !=1,firescene2D.front).T, origin='lower', interpolation='nearest',cmap=cm.Greys_r)
                        
                        [ax.scatter(pt_[0],pt_[1],c='w') for pt_ in pt_along]
                        ax.scatter(pt[0],pt[1],c='r',s=80)
                        ax.quiver(pt[0],pt[1],normal[0],normal[1],color='white')
                        
                        #fig.savefig('/home/paugam/Desktop/flameDepth_example_rose172.png')
                        #plt.close(fig)
                        #print 'stop here'
                        #sys.exit()
                        plt.show()
                        pdb.set_trace()
            
            #plt.imshow(np.ma.masked_where(flameDepth_here<=0,flameDepth_here).T,origin='lower',interpolation='nearest')
            #plt.colorbar()
            
            mask = flameDepth_here>0
            ff_flow.flameDepth[:,:] = interpolate_and_blur(flameDepth_here, mask, 0., diag_res_cte, method='nearest', kernel=1)
            
            #plt.figure()
            #plt.imshow(np.ma.masked_where(ff_flow.flameDepth<=0,ff_flow.flameDepth).T,origin='lower',interpolation='nearest')
            #plt.colorbar()
            
            #plt.show()
            #pdb.set_trace()

        elif flag_flame_depth_method == 'Visible':
            #interpolate ff_flow normal on the high reolution grid
            idx = np.where(diag_res_cte.plotMask ==2)
            coords = np.dstack((diag_res_cte.grid_e[idx],diag_res_cte.grid_n[idx]))
            normal_x = interpolate.griddata(coords.reshape(-1,2) , ff_flow.normal_x[idx], (high_res_cte.grid_e, high_res_cte.grid_n), \
                                           fill_value=0, method='linear' )
            normal_y = interpolate.griddata(coords.reshape(-1,2) , ff_flow.normal_y[idx], (high_res_cte.grid_e, high_res_cte.grid_n), \
                                           fill_value=0, method='linear' )
            #emnsure normal is unity
            norm = np.sqrt(normal_x**2+normal_y**2)
            idx = np.where(norm!=0)
            normal_x[idx] = old_div(normal_x[idx], norm[idx])
            normal_y[idx] = old_div(normal_y[idx], norm[idx])
            
            #remove bad image, ie badly georeference
            previous_vis = None
            idx_frame_ok = []
            for i_time, time in enumerate(frame_vis.time_ignition):
            
                idx_vis = np.abs(time - frame_vis.time_ignition).argmin()
                img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis].decode())#[:,:,0] [::-1].T
                for k in range(img_vis.shape[2]):
                    img_vis[:,:,k] = img_vis[:,:,k][::-1].T

                if (previous_vis is not None):
                    modif_metric = scipy.stats.spearmanr(img_vis[:,:,0].flatten(), previous_vis[:,:,0].flatten())
                    if modif_metric[0] < 0.5:
                        continue
                idx_frame_ok.append(i_time)
                previous_vis = img_vis

            print('compute flame depth from visible images') # : 

            #init argument
            flame_depth = np.zeros(high_res_cte.shape) - 999    
            #tmp = np.zeros(high_res_cte.shape)
            args_here = []
            for i_time, time in enumerate(frame_vis.time_ignition):
               
                if (time  < -40) & (i_time not in idx_frame_ok): # skip ref image
                    continue

                args_here.append([time, frame_vis, path_vis, high_res_cte, normal_x, normal_y, dx_high_res, dy_high_res])
           
            #start loop
            if flag_parallel: 
               
                    # set up a pool to run the parallel processing
                    cpus = multiprocessing.cpu_count()
                    pool = multiprocessing.Pool(processes=cpus)

                    # then the map method of pool actually does the parallelisation  
                    results = pool.map(func_star_flame_depth2, args_here)
                    pool.close()
                    pool.join()
                   
                    #for [idx, flame_depth_here,tmp_here] in results:
                    for flame_depth_here in results:
                        idx =  np.where(flame_depth_here!=0)
                        for [i,j] in zip(idx[0],idx[1]):
                            flame_depth[i,j] = max([flame_depth_here[i,j],flame_depth[i,j]])
                            #tmp[i,j] = tmp_here[i,j]

            else:
                for arg in args_here:
                    #flame_dept_here, tmp_here = func_star_flame_depth2(arg)
                    flame_depth_here = func_star_flame_depth2(arg)
                    idx =  np.where(flame_depth_here!=0)
                    for [i,j] in zip(idx[0],idx[1]):
                        flame_depth[i,j] = max([flame_depth_here[i,j],flame_depth[i,j]])
                        #tmp[i,j] = tmp_here[i,j]

                    if False:#time > 60: 
                        fig = plt.figure(figsize=(14,14))
                        plt.imshow(np.ma.masked_where(flame_mask!=1,flame_mask).T,interpolation='nearest',origin='lower',cmap=cm.Greys_r,\
                                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)
                        
                        plt.imshow(np.ma.masked_where(flame_depth<=0,flame_depth).T,interpolation='nearest',origin='lower',\
                                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)
                        plt.colorbar()
                        plt.title('t = {:6.3f}'.format(time))

                        mask = (high_res_cte.plotMask != 2)  | (flame_perimeter_tag_ct<=0)
                        plt.quiver(np.ma.masked_where(mask,high_res_cte.grid_e+.5*dx_high_res),np.ma.masked_where(mask,high_res_cte.grid_n+.5*dy_high_res),
                                   np.ma.masked_where(mask,normal_x),np.ma.masked_where(mask,normal_y),color='k', #np.ma.masked_where(mask,ff_flow.ros),
                                   #np.ma.masked_where(mask,ff_flow.normal_x),np.ma.masked_where(mask,ff_flow.normal_y),np.ma.masked_where(mask,ff_flow.ros),
                                   units='inches',scale=1,alpha=0.5)

                        #fig.savefig('./merde/{:04d}.png'.format(i_time))
                        #plt.close()
                        plt.show()
                        pdb.set_trace()

            mask = flame_depth > 0
            flame_depth_interp = interpolate_and_blur(flame_depth, mask, 0., high_res_cte, method='nearest', kernel=2)
            
            ff_flow.flameDepth = toolsORC.downgrade_resolution_4nadir(flame_depth_interp, diag_res_cte, flag_interpolation='max' )
       
        else: 
            print('bad selection of flame depth computation method: ', flag_flame_depth_method)
            pdb.set_trace()

        #np.save(out_dir_fireScene+'ff_flow',ff_flow)
        #pdb.set_trace()
    
        print('flame depth max = ', ff_flow.flameDepth.max())
        print('')

    ''' 
    ax = plt.subplot(131)
    im = ax.imshow(np.ma.masked_where((high_res_cte.plotMask!=2)|(flame_depth<=0),flame_depth).T,origin='lower')
    plt.colorbar(im)
    ax = plt.subplot(132)
    im = ax.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,flame_depth_interp).T,origin='lower')
    plt.colorbar(im)
    ax = plt.subplot(133)
    im = ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,ff_flow.flameDepth).T,origin='lower')
    plt.colorbar(im)
    plt.show()

    pdb.set_trace()
    '''

    '''
    #load visible
    idx_vis = np.abs( time - frame_vis.time_ignition).argmin()
    if ( abs(time - frame_vis.time_ignition[idx_vis]) < .2*time_resolution) : # only print frame where the vis image is not too far apart
        
        print 't = ', time, frame_vis.time_ignition[idx_vis]
        
        img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis])
        for i in range(img_vis.shape[2]):
            img_vis[:,:,i] = img_vis[:,:,i][::-1].T
         
        plt.figure(figsize=(12,9))
        plt.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,img_vis[:,:,0]).T,interpolation='nearest',origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)
        plt.imshow(np.ma.masked_where( front!=1, front).T,origin='lower',interpolation='nearest',cmap=cm.Greys,\
            extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy))
        plt.show()
    '''

    
    print('compute fire intensity')
    flag_plot_    = False # False if flag_parall = True
    fire_intensity = np.zeros(diag_res_cte.grid_e.shape)
    
    #create input
    args = []
    for i_time, time in enumerate(time_line[:-1]):
        
        idx_hr = np.abs( time - time_saved).argmin()
       
        tmp, firescene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ),
                                   allow_pickle=True)
        

        args.append([cameraName,time, time_saved, T_arrivalTime,            \
                                     firescene2D.front, ff_flow,       \
                                     diag_res_cte,                       \
                                     high_res_cte, high_res_time.frp_saved[:,:,idx_hr],high_res_time.temp_saved[:,:,idx_hr],    \
                                     dx,dy,dx_high_res,dy_high_res,frp_to_HRR_ratio,  \
                                     flag_parallel, flag_plot_,out_dir_fireScene])
                
    if flag_parallel: 
        # set up a pool to run the parallel processing
        cpus = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cpus)

        # then the map method of pool actually does the parallelisation  
        results = pool.map(func_star_FI, args)
        pool.close()
        pool.join()
       
        for fi_, fi_mask_hr_ in results:
            idx = np.where( (fi_ > fire_intensity ) & (fi_ > 0 ) )
            fire_intensity[idx] = fi_[idx]    


    else:
        for arg in args:    
            fi_, fi_mask = func_star_FI(arg)
            
            if False:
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
                mpl.rcParams['figure.subplot.right'] = .92
                mpl.rcParams['figure.subplot.top'] = .93
                mpl.rcParams['figure.subplot.bottom'] = .05
                mpl.rcParams['figure.subplot.hspace'] = 0.1
                mpl.rcParams['figure.subplot.wspace'] = 0.2
                fig = plt.figure(figsize=(14,5))
                    
                idx_hr = np.abs( arg[1] - time_saved).argmin()

                tmp, fireScene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(arg[1],2))*np.array([100,1]),dtype=np.int)[::-1] ) )
                
                #temperature + fi mask + ff + ROS
                ax = plt.subplot(121)
                im = ax.imshow(np.ma.masked_where(fi_mask == 0,high_res_time.temp_saved[:,:,idx_hr]).T,origin='lower',                                                     \
                           extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                           interpolation='nearest',vmin=high_res_time.temp_saved[:,:,idx_hr].min(),vmax=high_res_time.temp_saved[:,:,idx_hr].max()                         ) 
                ax.imshow(np.ma.masked_where(fi_mask == 1,high_res_time.temp_saved[:,:,idx_hr]).T,origin='lower',                                                   \
                           extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                           interpolation='nearest',vmin=high_res_time.temp_saved[:,:,idx_hr].min(),vmax=high_res_time.temp_saved[:,:,idx_hr].max(), alpha = .2             )
                
                ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',\
                           extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy),interpolation='nearest',alpha=.3,cmap=cm.Greys_r) 

                idx = np.where(diag_res_cte.plotMask==2)
                ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0]+dx)
                ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1]+dy)

                ax.set_title('FRP density mask for FI calculation')

                divider = make_axes_locatable(ax)
                cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                cbar = fig.colorbar(im ,cax = cbaxes)
                cbar.set_label('Brightness Temperature (K)',labelpad=10)

                idx = np.where( (fireScene2D.front == 1) & (diag_res_cte.arrivalTime+diag_res_cte.residenceTime > arg[1]) )
                qu = ax.quiver(diag_res_cte.grid_e[idx]+.5*dx, diag_res_cte.grid_n[idx]+.5*dy, (ff_flow.ros*ff_flow.normal_x)[idx],  (ff_flow.ros*ff_flow.normal_y)[idx])
                
                ros_legend = np.max(ff_flow.ros[idx])
                qk = ax.quiverkey(qu, 0.4, -0.07, ros_legend, r'max ROS={:3.2f} m/s'.format(ros_legend), labelpos='W',
                                fontproperties={'weight': 'bold'})
                ros_legend = np.median(ff_flow.ros[idx])
                qk = ax.quiverkey(qu, 0.4, -0.14, ros_legend, r'median ROS={:3.2f} m/s'.format(ros_legend), labelpos='W',
                                fontproperties={'weight': 'bold'})

                ax.set_axis_off()

                # fi
                ax = plt.subplot(122)
                ax.imshow(fi_.T,origin='lower',interpolation='nearest',extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy))
                
                idx = np.where(diag_res_cte.plotMask==2)
                ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0]+dx)
                ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1]+dy)

                divider = make_axes_locatable(ax)
                cbaxes = divider.append_axes("right", size="5%", pad=0.05)
                cbar = fig.colorbar(im ,cax = cbaxes)
                cbar.set_label('Fire Intensity (kW/m)',labelpad=10)
                
                ax.set_axis_off()

                fig.savefig('/home/paugam/Desktop/fireIntensity_example.png')
                plt.close(fig)
                sys.exit()

            idx = np.where( (fi_ > fire_intensity) & (fi_ > 0 ) )
            fire_intensity[idx] = fi_[idx]    
            
    mask = fire_intensity  > 0
    ff_flow.fi = FI_correction_factor * interpolate_and_blur(fire_intensity, mask, 0., diag_res_cte, method='linear', kernel=1)

    #plt.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,ff_flow.fi).T,origin='lower',interpolation='nearest') 
    #plt.show()
    #pdb.set_trace()
    
    #update ff_flow 
    np.save(out_dir_fireScene+'ff_flow',ff_flow)


    return ff_flow


###############################################
def plot_arrivalTime_residenceTime(FireName, out_dir_image_fireScene2D, diag_res_cte):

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
    
    dx_diag_res = diag_res_cte.grid_e[1,0]-diag_res_cte.grid_e[0,0]
    dy_diag_res = diag_res_cte.grid_n[0,1]-diag_res_cte.grid_n[0,0]

    extent=(diag_res_cte.grid_e.min()-0.5*dx_diag_res, diag_res_cte.grid_e.max()+0.5*dx_diag_res, \
            diag_res_cte.grid_n.min()-0.5*dy_diag_res, diag_res_cte.grid_n.max()+0.5*dy_diag_res)

    #arrival time
    fig = plt.figure(figsize=(8,7))
    ax = plt.subplot(111)
    im=ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,diag_res_cte.arrivalTime).T,origin='lower',interpolation='nearest',extent=extent)
    
    idx = np.where(diag_res_cte.plotMask==2)
    ax.set_xlim(diag_res_cte.grid_e[max([0,idx[0].min()-1]),0], diag_res_cte.grid_e[min([diag_res_cte.shape[0]-1,idx[0].max()+1]),0])
    ax.set_ylim(diag_res_cte.grid_n[0,max([0,idx[1].min()-1])], diag_res_cte.grid_n[0,min([diag_res_cte.shape[1]-1,idx[1].max()+1])])
    ax.set_axis_off()
    ax.axes.set_aspect('equal')

    cbaxes = fig.add_axes([0.2, 0.07, 0.5, 0.03])
    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
    cbar.set_label('Arrival Time (s)', labelpad=-30, x=1.25)

    fig.savefig(out_dir_image_fireScene2D+FireName+'_map_arrivalTime.png')
    plt.close(fig)
    
    #residence time
    fig = plt.figure(figsize=(8,7))
    ax = plt.subplot(111)
    im=ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,diag_res_cte.residenceTime).T,origin='lower',interpolation='nearest',extent=extent)
    
    idx = np.where(diag_res_cte.plotMask==2)
    ax.set_xlim(diag_res_cte.grid_e[max([0,idx[0].min()-1]),0], diag_res_cte.grid_e[min([diag_res_cte.shape[0]-1,idx[0].max()+1]),0])
    ax.set_ylim(diag_res_cte.grid_n[0,max([0,idx[1].min()-1])], diag_res_cte.grid_n[0,min([diag_res_cte.shape[1]-1,idx[1].max()+1])])
    #ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0])
    #ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1])
    ax.set_axis_off()
    ax.axes.set_aspect('equal')

    cbaxes = fig.add_axes([0.2, 0.07, 0.5, 0.03])
    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
    cbar.set_label('Residence Time (s)', labelpad=-30, x=1.3)

    fig.savefig(out_dir_image_fireScene2D+FireName+'_map_residenceTime.png')
    plt.close(fig)
    
    return 0


###############################################
def plot_flameDepth_FI_normal_ROS(FireName, out_dir_image_fireScene2D, diag_res_cte,ff_flow):
    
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
    
    dx_diag_res = diag_res_cte.grid_e[1,0]-diag_res_cte.grid_e[0,0]
    dy_diag_res = diag_res_cte.grid_n[0,1]-diag_res_cte.grid_n[0,0]

    extent=(diag_res_cte.grid_e.min()-0.5*dx_diag_res, diag_res_cte.grid_e.max()+0.5*dx_diag_res, \
            diag_res_cte.grid_n.min()-0.5*dy_diag_res, diag_res_cte.grid_n.max()+0.5*dy_diag_res)

    #flame Depth
    fig = plt.figure(figsize=(8,7))
    ax = plt.subplot(111)
    im=ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2, ff_flow.flameDepth).T,origin='lower',interpolation='nearest',extent=extent)
    
    idx = np.where(diag_res_cte.plotMask==2)
    ax.set_xlim(diag_res_cte.grid_e[max([0,idx[0].min()-1]),0], diag_res_cte.grid_e[min([diag_res_cte.shape[0]-1,idx[0].max()+1]),0])
    ax.set_ylim(diag_res_cte.grid_n[0,max([0,idx[1].min()-1])], diag_res_cte.grid_n[0,min([diag_res_cte.shape[1]-1,idx[1].max()+1])])
    #ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0])
    #ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1])
    ax.set_axis_off()
    ax.axes.set_aspect('equal')

    cbaxes = fig.add_axes([0.2, 0.07, 0.5, 0.03])
    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
    cbar.set_label('Flame Depth (m)', labelpad=-30, x=1.25)

    fig.savefig(out_dir_image_fireScene2D+FireName+'_map_flameDepth.png')
    plt.close(fig)
   
    #fire Intensity
    fig = plt.figure(figsize=(8,7))
    ax = plt.subplot(111)
    im=ax.imshow(np.ma.masked_where(diag_res_cte.plotMask!=2,ff_flow.fi).T,origin='lower',interpolation='nearest',extent=extent)

    idx = np.where(diag_res_cte.plotMask==2)
    ax.set_xlim(diag_res_cte.grid_e[max([0,idx[0].min()-1]),0], diag_res_cte.grid_e[min([diag_res_cte.shape[0]-1,idx[0].max()+1]),0])
    ax.set_ylim(diag_res_cte.grid_n[0,max([0,idx[1].min()-1])], diag_res_cte.grid_n[0,min([diag_res_cte.shape[1]-1,idx[1].max()+1])])
    #ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0])
    #ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1])
    ax.set_axis_off()
    ax.axes.set_aspect('equal')

    cbaxes = fig.add_axes([0.15, 0.07, 0.5, 0.03])
    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
    cbar.set_label('Fire Instensity (kW/m)', labelpad=-30, x=1.35)
   
    fig.savefig(out_dir_image_fireScene2D+FireName+'_map_fireIntensity.png')
    plt.close(fig)
   
    #ff normal
    fig = plt.figure(figsize=(8,7))
    ax = plt.subplot(111)
    qu=ax.quiver(diag_res_cte.grid_e, diag_res_cte.grid_n, ff_flow.normal_x , ff_flow.normal_y)
    
    idx = np.where(diag_res_cte.plotMask==2)
    ax.set_xlim(diag_res_cte.grid_e[max([0,idx[0].min()-1]),0], diag_res_cte.grid_e[min([diag_res_cte.shape[0]-1,idx[0].max()+1]),0])
    ax.set_ylim(diag_res_cte.grid_n[0,max([0,idx[1].min()-1])], diag_res_cte.grid_n[0,min([diag_res_cte.shape[1]-1,idx[1].max()+1])])
    #ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0])
    #ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1])
    ax.set_axis_off()
    ax.axes.set_aspect('equal')

    qk = ax.quiverkey(qu, 0.1, -0.07, 1., r'unity', labelpos='W',
                    fontproperties={'weight': 'bold'})
    fig.text(0.5, 0.07,r'Fire Front Normal',color='k',size='18',horizontalalignment='center')

    fig.savefig(out_dir_image_fireScene2D+FireName+'_map_normalFireFront.png')
    plt.close(fig)

    #ff ROS
    fig = plt.figure(figsize=(8,7))
    ax = plt.subplot(111)
    qu=ax.quiver(diag_res_cte.grid_e, diag_res_cte.grid_n, ff_flow.ros * ff_flow.normal_x , ff_flow.ros * ff_flow.normal_y)
    
    idx = np.where(diag_res_cte.plotMask==2)
    ax.set_xlim(diag_res_cte.grid_e[max([0,idx[0].min()-1]),0], diag_res_cte.grid_e[min([diag_res_cte.shape[0]-1,idx[0].max()+1]),0])
    ax.set_ylim(diag_res_cte.grid_n[0,max([0,idx[1].min()-1])], diag_res_cte.grid_n[0,min([diag_res_cte.shape[1]-1,idx[1].max()+1])])
    #ax.set_xlim(diag_res_cte.grid_e[idx[0].min()-1,0], diag_res_cte.grid_e[idx[0].max()+1,0])
    #ax.set_ylim(diag_res_cte.grid_n[0,idx[1].min()-1], diag_res_cte.grid_n[0,idx[1].max()+1])
    ax.set_axis_off()
    ax.axes.set_aspect('equal')

    idx = np.where(diag_res_cte.plotMask ==2)
    ros_legend = np.median(ff_flow.ros[idx])
    qk = ax.quiverkey(qu, 0.1, -0.07, ros_legend, r'{:3.2f}'.format(ros_legend), labelpos='W',
                    fontproperties={'weight': 'bold'})
    fig.text(0.5, 0.07,r'Rate Of Spread (m/s)',color='k',size='18',horizontalalignment='center')

    fig.savefig(out_dir_image_fireScene2D+FireName+'_map_ROSFireFront.png')
    plt.close(fig)

    return 0



######################################################
def FireScene2D(FireName,inputConfig, flag_restart, flag_parallel = False, flag_clean_all=False, flag_get_only_cf_grid=False):
######################################################

    importlib.reload(toolsORC)
    importlib.reload(tools)
    
    if socket.gethostname() == 'coreff':
        path_ = '/media/paugam/goulven/data/'

    if socket.gethostname() == 'moritz':
        path_ = '/media/paugam/toolcoz/data/'


    params_in = inputConfig.params_2DFS
    params_cte = inputConfig.params_cte

    georefMode = 'SH'
    #read input parameters
    root                       = params_in['root']
    fire_name                  = params_in['fire_name']
    fire_date                  = params_in['fire_date']
    dataInputType              = params_in['dataInputType']
    dir_postproc               = params_in['dir_postproc']
    dir_MIR                    = params_in['dir_MIR']
    dir_LWIR                    = params_in['dir_LWIR']
    #dir_gps                    = params_in['dir_gps']
    root_data_in               = params_in['root_data_in']
    contour_file               = params_in['contour_file']
    cameraLocation_file        = params_in['cameraLocation_file']
    cameraLens                 = params_in['lens']
    #number_start               = params_in['number_start']
    #number_end                 = params_in['number_end']
    grid_resolution            = params_in['grid_resolution']
    grid_size                  = params_in['grid_size']
    flag_do_georef             = params_in['flag_do_georef']
    flag_create_mir_animation  = params_in['flag_create_mir_animation']
    flag_compute_residenceTime = params_in['flag_compute_resid_Arri_Time']
    flag_extract_diag          = params_in['flag_extract_diag']
    flag_overlay_mir_vis       = params_in['flag_overlay_mir_vis']
    flag_timeSeries            = params_in['flag_timeSeries']
    flag_compute_flame_depth_FI_vis = params_in['flag_compute_flame_depth_FI_vis']
    cameraLocation             = params_in['cameraLocation']
    time_resolution            = params_in['time_resolution']
    T_arrivalTime              = params_in['T_arrivalTime']
    T_residTime_min,           \
    T_residTime_max            = params_in['T_residenseTime_min_max']
    T_flamedepth               = params_in['T_flameDepth']
    roi_window                 = params_in['roi_window']
    scaling_ratio_res          = params_in['scaling_ratio_res']
    filter_on                  = params_in['filter_on']
    filter_first_last_frame    = params_in['filter_first_last_frame']
    flag_use_old_list_frame_ok = params_in['flag_use_old_list_frame_ok']
    vis_image_ref              = params_in['vis_image_ref']
    flag_flame_depth_method    = params_in['flame_depth_method']
    flag_plot_2dfs_diag        = params_in['flag_plot_2dfs_diag']
    #camera_model               = params_in['camera_model']

    frp_to_HRR_ratio           = params_cte['frp_to_HRR_ratio']
    FI_correction_factor       = params_cte['FI_correction_factor']


    #debug:
    flag_plot = False # deprecated

    #def from above definition
    ########################## 
    root_data = root + root_data_in
    root_postproc = root + 'Postproc/'+dir_postproc+'/'
    #contour_file        = root_postproc + dir_gps + contour_file
    #if 'contour_extra_file' in list(params_in.keys()):
    #    contour_extra_file = root_postproc + dir_gps + params_in['contour_extra_file']
    #else:
    #    contour_extra_file = None

    path_mir  = root_postproc + dir_MIR
    path_lwir = root_postproc + dir_LWIR
    path_vis  = root_postproc + params_in['dir_vis']
    
    dir_out_lwir_georef_npy = path_lwir + 'Georef_refined_{:s}/npy/'.format(georefMode)
    dir_out_lwir_frame      = path_lwir + 'Frames/'

    dir_out_mir_georef_npy     = path_mir + 'Georef3_{:s}/npy/'.format(georefMode)
    dir_out_mir_georef_npy_p2p = path_mir + 'Georef3_{:s}/npy_p2p/'.format(georefMode)
    dir_out_mir_frame          = path_mir + 'Frames3/'

    out_dir_fireScene         = root_postproc + 'FromObs/'

        
    if not os.path.isdir(path_vis): 
        flag_overlay_mir_vis = False

    if flag_clean_all : 
        #clean directory
        if os.path.isdir(out_dir_fireScene) & flag_extract_diag:
            shutil.rmtree(out_dir_fireScene)
        
    #create directory
    ensure_dir(out_dir_fireScene)

    wavelength_resolution = 0.01

    #MIR set parameter for radiance/temperature conversion 
    ###################
    srf_file_mir = '../data_static/Camera/'+params_in['MIRcamera'].split('_')[0]+'/SpectralResponseFunction/'+params_in['MIRcamera'].split('_')[0]+'.txt'
    param_set_radiance_mir = [srf_file_mir, wavelength_resolution]
    param_set_temperature_mir = spectralTools.get_tabulated_TT_Rad(srf_file_mir, wavelength_resolution)

    #LWIR set parameter for radiance/temperature conversion 
    ###################
    srf_file_lwir = '../data_static/Camera/'+params_in['LWIRcamera'].split('_')[0]+'/SpectralResponseFunction/'+params_in['LWIRcamera'].split('_')[0]+'.txt'
    param_set_radiance_lwir = [srf_file_lwir, wavelength_resolution]
    param_set_temperature_lwir = spectralTools.get_tabulated_TT_Rad(srf_file_lwir, wavelength_resolution)
    

    #load ignition time
    ###################
    file_ignition_time = root_data + 'ignition_time.dat'
    f = open(file_ignition_time,'r')
    lines = f.readlines()
    ignitionTime = datetime.datetime.strptime(fire_date+'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
    endTime = datetime.datetime.strptime(fire_date+'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")
    fire_durationTime = (endTime-ignitionTime).total_seconds()

    '''
    #get last letter of the suffix of file name 
    mat_file = glob.glob(path_mir+'*.MAT')
    file_name_template = os.path.basename(mat_file[0])
    letter_mat_name = '?'
    i = 0
    for i_cc, cc in enumerate(file_name_template):
        if cc.isdigit():
            break
    letter_mat_name = file_name_template[i_cc-1]
    #and dimension of the camera frame
    res = io.loadmat(mat_file[0])
    MIRname = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]
    ny_mir, nx_mir = res[MIRname].shape
    '''


    # define some constant
    ######################
    #T_threshold = 465.
    fit_planck_constant = 3.e-9
    boltzmann_constant = 5.67e-8
    constant = [T_arrivalTime, fit_planck_constant, boltzmann_constant]
    #T_residTime_max = 600. # skukuza6
    #T_residTime_min = 550.
    #T_residTime_max = 1000.
    #T_residTime_min = 950. 

    '''
    #tools for conversion to UTM
    ############################
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    if flag_Coord_Format == 'latlong':
        centerpt = get_center_Coord_ll(flag_cf_format,contour_file)
        flag_hemisphere = 1 if centerpt[1] > 0 else  0
        utm.SetUTM(UTMZone( *centerpt), flag_hemisphere)
        conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
        conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)
    else:
        conv_ll2utm = None; conv_utm2ll = None
    '''

    #load or create the grid if not done yet
    ########################################
    tmp = np.load(root_postproc+'grid_'+fire_name+'.npy'); tmp = tmp.view(np.recarray)
    grid_e, grid_n,plotMask = tmp.grid_e, tmp.grid_n, tmp.mask 
    dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]

    print (dx)
    print(grid_e[-1,-1]-grid_e[0,0]+dx)

    #stop here to return only the grid
    ##################################
    if flag_get_only_cf_grid: 
        #stop here and return grid, plotmask and cf location
        return grid_e, grid_n, plotMask, cf_gps_utm


    # load MIR time series
    ##################################
    print('from mir, lwir and vis files ... ', end=' ')
    sys.stdout.flush()
    lwir_time = []; mir_time = []; visible_time = []
    lwir_id = []  ; mir_id = []  ; visible_id = []

    mir_id, mir_time, mir_georef = tools.load_good_mir_frame_selection(flag_restart, dir_out_mir_georef_npy,
								       fire_name, path_, georefMode=georefMode)

    lwir_id, lwir_time, lwir_georef = tools.load_good_lwir_frame_selection(flag_restart, dir_out_lwir_georef_npy,
									   path_, georefMode=georefMode)

    fire_durationTime = mir_time[-1]
    print('')
    print('fire duration   = ', fire_durationTime)
    print('nbre MIR frames = ', len(mir_id))
    print('')

    '''
    #load visible image
    #########################################
    if os.path.isfile(path_vis+'time_filename.txt'):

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

    else:
        delta_t_vis_mir = -999 # no visible camera available
        flag_overlay_mir_vis = False
        frame_vis = []
    '''

    #load arrival time map from ROS dir
    ####################################
    #dir_in = root_postproc +  inputConfig.params_2DFS['dir_ROS']
    #maps_fire = np.load(dir_in+'maps_fire_diag_res.npy',allow_pickle=True); maps_fire = maps_fire.view(np.recarray)
    #arrivalTime = maps_fire.arrivalTime
    maps_ros = np.load(root_postproc+inputConfig.params_2DFS['dir_ROS']+'maps_fire_diag_res.npy')
    maps_ros = maps_ros.view(np.recarray)


    #load residence time 
    ####################################
    resi = np.load(root_postproc+'ResiFD/resi.npy')


    #load flame depth 
    ####################################
    flameDepth =  np.load(root_postproc+'ResiFD/fd_clean_blur.npy')

    
    #load flame FI
    ####################################
    FI =  np.load(root_postproc+'FI/sku6_FI-FREROS_interp.npy')
    
    #define grid
    ####################################
    shape_domain =  (int(grid_e.shape[0]//scaling_ratio_res), int(grid_e.shape[1]//scaling_ratio_res))
    diag_res_cte = np.zeros(shape_domain, \
                             dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float)]))
    diag_res_cte = diag_res_cte.view(np.recarray)

    diag_res_cte.grid_e   = toolsORC.downgrade_resolution_4nadir(grid_e,  diag_res_cte.shape,  flag_interpolation='min') 
    diag_res_cte.grid_n   = toolsORC.downgrade_resolution_4nadir(grid_n,  diag_res_cte.shape,  flag_interpolation='min')
    diag_res_cte.plotMask = toolsORC.downgrade_resolution_4nadir(plotMask, diag_res_cte.shape, flag_interpolation='average')
    diag_res_cte.plotMask = np.where( diag_res_cte.plotMask> 1.334, 2, 0)

    np.save(out_dir_fireScene+'/'+inputConfig.params_2DFS['fire_name']+'_workArray_diag_res_cte.npy',diag_res_cte)  

    #set to resolution
    ####################################
    ff_flow_here = np.zeros(diag_res_cte.shape,dtype=np.dtype([('ros',float),('normal_x',float),('normal_y',float),\
                                                              ('residenceTime',float),('flameDepth',float),('fi',float),                  \
                                                              ('arrivalTime',float),])) 
    ff_flow_here = ff_flow_here.view(np.recarray)
    
    ff_flow_here.arrivalTime   = toolsORC.downgrade_resolution_4nadir(resi['resi_arr'], diag_res_cte.shape, flag_interpolation='max')
    ff_flow_here.residenceTime = toolsORC.downgrade_resolution_4nadir(resi['resi'],     diag_res_cte.shape, flag_interpolation='average')
    ff_flow_here.flameDepth    = toolsORC.downgrade_resolution_4nadir(np.where(flameDepth<=0,-999,flameDepth),       diag_res_cte.shape,  flag_interpolation='average')
    ff_flow_here.fi            = toolsORC.downgrade_resolution_4nadir(FI,               diag_res_cte.shape, flag_interpolation='average')

    ff_flow_here.normal_x = toolsORC.downgrade_resolution_4nadir(maps_ros.normal_x, diag_res_cte.shape, flag_interpolation='average')
    ff_flow_here.normal_y = toolsORC.downgrade_resolution_4nadir(maps_ros.normal_y, diag_res_cte.shape, flag_interpolation='average')
    ff_flow_here.ros      = toolsORC.downgrade_resolution_4nadir(maps_ros.ros,      diag_res_cte.shape, flag_interpolation='average')
   
    np.save(out_dir_fireScene+'ff_flow.npy',ff_flow_here)  
    

    #loop over diagnostic to compute time series of FRP, AFarea, ...
    ########################################################
    shutil.copyfile( root_postproc+inputConfig.params_2DFS['dir_FRP']+inputConfig.params_2DFS['fire_name']+'_frp_timeSeries.npy', 
                     out_dir_fireScene+'timeSeries.npy') 


    return out_dir_fireScene  # return directories for fireScene

######################################################
if __name__ == '__main__':
######################################################
    
    print ('noting here')
