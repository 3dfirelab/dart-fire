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
import warnings
warnings.filterwarnings('ignore', '.*Polyfit may be poorly conditioned.*',)
import asciitable
import pandas
from mpl_toolkits.axes_grid1 import make_axes_locatable

#brewed by others
import transformation 

#homebrewed
#sys.path.append('./Optris_tools/')
#import read_optris
import eulerangle



#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  

#######################################################################
def UTMZone(lon, lat):
    return int(old_div((lon + 180), 6)) + 1 


######################################################
class Index(object):
    ind = ''
    def yes(self, event):
        self.ind = 'yes'
        if self.ind == 'yes' :
            plt.close()

    def no(self, event):
        self.ind = 'no'
        if self.ind == 'no' :
            plt.close()
    
    def reset(self, event):
        self.ind = 'reset'
        if self.ind == 'reset' :
            plt.close()


#####################################################
def add_askyesorno(fig,question):

    fig.text(0.51 - .01*len(question),0.062,question)

    callback = Index()
    axyes   = plt.axes([0.51, 0.03, 0.1, 0.07])
    axno    = plt.axes([0.61, 0.03, 0.1, 0.07])
  
    byes = Button(axyes, 'yes')
    byes.on_clicked(callback.yes)

    bno = Button(axno, 'no')
    bno.on_clicked(callback.no)
        
    return callback, byes, bno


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


################################################################################
def georef_radiance(radiance, map_pixel, diag_res_cte, radiance_bckgrd,  incr=1., pixel_gridPt_lookUpTable=None):

    dx_diag_res = diag_res_cte.grid_e[1,0]-diag_res_cte.grid_e[0,0]
    dy_diag_res = diag_res_cte.grid_n[0,1]-diag_res_cte.grid_n[0,0]

    #incr =1.
    high_res_cte = np.zeros([diag_res_cte.shape[0]*incr,diag_res_cte.shape[1]*incr],dtype=np.dtype([('grid_e',float),('grid_n',float)]))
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
        zone_limit_i = old_div(np.arange(nbre_zone+1,dtype=np.int)*radiance.shape[0],nbre_zone)
        zone_limit_j = old_div(np.arange(nbre_zone+1,dtype=np.int)*radiance.shape[1],nbre_zone)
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

    
    return downgrade_resolution_4nadir(radiance_geo, diag_res_cte, flag_interpolation='conservative'), pixel_gridPt_lookUpTable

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

#######################################################################
def warp_ir(src_pts_in,dst_pts_in,img,radiance_bckgrd,high_res_cte,MIR_name,out_dir, fixCamInfo=None):
   
    if fixCamInfo is None :
        src_pts = np.dstack((src_pts_in[0,:],src_pts_in[1,:]))
        src_pts = np.array(src_pts,dtype= np.float32).reshape(-1,1,2)
        dst_pts = np.dstack((dst_pts_in[0,:],dst_pts_in[1,:]))
        dst_pts = np.array(dst_pts,dtype= np.float32).reshape(-1,1,2)

        M, mask = cv2.findHomography(src_pts,dst_pts, cv2.RANSAC,5.0)
        try:
            matchesMask = mask.ravel().tolist()
        except AttributeError:
            return None
        
        #save matrix and gcp
        np.save(out_dir + 'homography_gcps_'+MIR_name,[M,src_pts_in,dst_pts_in])
        
        #map pixel location and compute pixel size form homography
        map_pixel, pixel_size = get_map_size_pixels(img,M)
        
        #georef img
        img_geo, pixel_gridPt_lookUpTable = georef_radiance(img, map_pixel, high_res_cte, radiance_bckgrd)

    else:
        map_pixel, pixel_gridPt_lookUpTable, pixel_size = fixCamInfo

        #georef img
        img_geo, pixel_gridPt_lookUpTable = georef_radiance(img, map_pixel, high_res_cte, radiance_bckgrd, pixel_gridPt_lookUpTable=pixel_gridPt_lookUpTable)

    #plt.imshow(img_geo.T,origin='lower')
    #plt.show()
    #pdb.set_trace()

    return img_geo, img, map_pixel, pixel_gridPt_lookUpTable, pixel_size


######################################################################
def planck_radiance(wavelength,BT):
    # input: wavelength is the wavelength in micron
    #        BT is the brightness Temperature
    # output: the Radiance in W/(m2.sr.um) 
    #
    #      Quantity      Sym.     Value          Unit         Relative
    #                                                      uncertainty (ppm)
    #    -------------------------------------------------------------------
    #     speed of light   c    299792458          m/s          exact
    #      in a vacuum
    #
    #        Planck        h    6.6260755(40)   1.0e-34Js       0.60
    #       constant
    #
    #       Boltzmann      k    1.380658(12)    1.0e-index      8.5
    #       constant

    c = 299792458.e0
    h = 6.6260755e-34 
    k = 1.380658e-23

    # constant
    c1 =  2*h*c*c  # [W.m2]
    c2 =  old_div(h*c,k)    # [K.m]

    L = np.zeros(wavelength.shape)
    idx___ok = np.where(BT > 0)
    idx_nook = np.where(BT == 0)

    L[idx___ok] = old_div(c1, ( (wavelength[idx___ok]*1.e-6)**5 * ( np.exp(old_div(c2,(wavelength[idx___ok]*1.e-6*BT[idx___ok])) ) - 1 ) )) * 1.e-6
    L[idx_nook] = 0.

    return L


######################################################################
def planck_temperature(wavelength,radiance):
    # input: wavelength is the wavelength in micron
    #        Rad is the Radianace W/(m2.sr.um)
    # output: the Brightness Temperature
    #
    #      Quantity      Sym.     Value          Unit         Relative
    #                                                      uncertainty (ppm)
    #    -------------------------------------------------------------------
    #     speed of light   c    299792458          m/s          exact
    #      in a vacuum
    #
    #        Planck        h    6.6260755(40)   1.0e-34Js       0.60
    #       constant
    #
    #       Boltzmann      k    1.380658(12)    1.0e-23J/K      8.5
    #       constant
    
    c = 299792458.e0
    h = 6.6260755e-34 
    k = 1.380658e-23

    # constant
    c1 =  2*h*c*c  # [W.m2]
    c2 =  old_div(h*c,k)    # [K.m]
    
    BT = np.zeros(wavelength.shape)
    idx___ok = np.where(radiance > 0)
    idx_nook = np.where(radiance == 0)

    BT[idx___ok] = old_div(c2, ( wavelength[idx___ok]*1.e-6 * np.log( old_div(c1,( (wavelength[idx___ok]*1.e-6)**5 * radiance[idx___ok]*1.e6 )) + 1 ) ))
    BT[idx_nook] = 0.

    return BT

######################################################
def create_animation(out_dir,cameraName,suffix='goproGeoRef',extension='.jpg'):
    print('create video ...')
    #copy dir
    wk_dir = '/tmp/' + out_dir.split('/')[-2]
    #remove existing dir if already in the tmp
    if os.path.isdir(wk_dir):
        shutil.rmtree(wk_dir)
    shutil.copytree(out_dir,wk_dir)
    images = sorted(glob.glob(wk_dir+'/'+suffix+'*'+extension))
    for i,image in enumerate(images): 
        
        new_name = wk_dir+'/'+suffix+'_{:06d}'.format(i)+extension
        os.rename(image,new_name)
        
    wd = os.getcwd()
    os.chdir(wk_dir)
    outVideo = out_dir + suffix + '_' + cameraName.split('_')[0] +'.avi'
    if os.path.isfile(outVideo):
        os.remove(outVideo)
    subprocess.call(['avconv', '-r','2', '-f', 'image2', 
                     '-i', suffix+'_%06d'+extension,'-r','25','-b','65307k', outVideo])
    
    if not os.path.isfile(outVideo):
        pdb.set_trace()

    os.chdir(wd)
    shutil.rmtree(wk_dir)
   
    return 0


######################################################
def downgrade_resolution_4nadir(arr, diag_res_cte, flag_interpolation='conservative'):

    '''
    flag_interpolation is conservative, or use max value in the new grid box
    '''
    if flag_interpolation == 'max':
        return shrink_max(arr, diag_res_cte.shape[0], diag_res_cte.shape[1])

    elif flag_interpolation == 'conservative':
        scaling_ratio = old_div(arr.shape[0], diag_res_cte.shape[0])
        return old_div(shrink_sum(arr, diag_res_cte.shape[0], diag_res_cte.shape[1]), scaling_ratio**2)

    elif flag_interpolation == 'average':
        return shrink_average(arr, diag_res_cte.shape[0], diag_res_cte.shape[1])
    
    elif flag_interpolation == 'sum':
        return shrink_sum(arr, diag_res_cte.shape[0], diag_res_cte.shape[1])

    else:
        print('bad flag')
        pdb.set_trace()

######################################################
def shrink_sum(data, rows, cols):
    return data.reshape(rows, old_div(data.shape[0],rows), cols, old_div(data.shape[1],cols)).sum(axis=1).sum(axis=2)


######################################################
def shrink_max(data, rows, cols):
    return data.reshape(rows, old_div(data.shape[0],rows), cols, old_div(data.shape[1],cols)).max(axis=1).max(axis=2)


######################################################
def shrink_average(data, rows, cols):
    return (old_div((old_div(data.reshape(rows, old_div(data.shape[0],rows), cols, old_div(data.shape[1],cols)).sum(axis=1),(old_div(data.shape[0],rows)))).sum(axis=2),(old_div(data.shape[1],cols))))


######################################################
def load_and_georef(mat_file, ignitionTime, out_dir, path_cf, cf_gps_utm,   \
                    grid_e, grid_n, plotMask, constant,                     \
                    cameraName, cameraLocation, scaling_ratio_res,          \
                    filter_on, filter_first_last_frame,flag_use_old_list_frame_ok):
   
    #init constant
    dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]
    T_arrivalTime, fit_planck_constant, boltzmann_constant = constant

    #init array for hirgh resolution product
    nbre_frame = len(mat_file[:-1])
    high_res_time = np.zeros([grid_e.shape[0],grid_e.shape[1],nbre_frame], dtype=([('frp_saved',float),('temp_saved',float)]))
    high_res_cte  = np.zeros(grid_e.shape, dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float),('arrivalTime',float),('residenceTime',float)]))
    high_res_time = high_res_time.view(np.recarray); high_res_cte = high_res_cte.view(np.recarray) 

    high_res_cte.grid_e   = grid_e
    high_res_cte.grid_n   = grid_n
    high_res_cte.plotMask = plotMask
    high_res_cte.arrivalTime   = 0
    high_res_cte.residenceTime = -999  
    high_res_time.frp_saved = -999
    high_res_time.temp_saved = -999
   
    if flag_use_old_list_frame_ok  & os.path.isfile(out_dir+'../list_frame_ok.npy'): # load saved list of ok frame.
        listframeOK_old = np.load(out_dir+'../list_frame_ok.npy')

    #init array for the diagnostic
    if scaling_ratio_res> 1: 
        #define the grid for the diag array
        nx_diag_ = int( old_div((old_div(grid_e.shape[0],scaling_ratio_res)), 2) * 2 + 1)
        ny_diag_ = int( old_div((old_div(grid_e.shape[1],scaling_ratio_res)), 2) * 2 + 1) 

        x_diag_ = np.linspace(grid_e.min(), grid_e.max()+dx , nx_diag_ )
        y_diag_ = np.linspace(grid_n.min(), grid_n.max()+dy , ny_diag_ )

        nx_diag = nx_diag_ - 1; ny_diag = ny_diag_ - 1
        
        x_diag = x_diag_[:-1]
        y_diag = y_diag_[:-1]
        dx_diag = x_diag[1]-x_diag[0]
        dy_diag = y_diag[1]-y_diag[0]

        xv, yv = np.meshgrid(x_diag, y_diag)
    
        #init array
        diag_res_time = np.zeros([nx_diag, ny_diag ,nbre_frame], \
                                 dtype=np.dtype([('frp_saved',float),('temp_saved',float)]))
        diag_res_cte  = np.zeros([nx_diag, ny_diag            ], \
                                 dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float),('arrivalTime',float),('residenceTime',float)]))
        diag_res_time = diag_res_time.view(np.recarray); diag_res_cte = diag_res_cte.view(np.recarray) 

        # and fill them up
        diag_res_cte.grid_e, diag_res_cte.grid_n  = xv.T, yv.T
        diag_res_cte.plotMask = downgrade_resolution_4nadir(high_res_cte.plotMask, diag_res_cte , flag_interpolation='max' )
        diag_res_cte.arrivalTime   = 0
        diag_res_cte.residenceTime = -999

    else: # empty shell
        diag_res_time = []
        diag_res_cte  = []
    
    time_saved = np.zeros(nbre_frame) - 999
    MIR_name_saved = np.array(['mm']*nbre_frame,dtype='S100')

    f = open(os.path.dirname(mat_file[0])+'/name_checked.txt','r')
    firstLine = f.readline()
    f.close()
    if 'done!' in firstLine: 
        MIRname_filename_lut = None
    else:
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.splitter.process_line = None
        data = reader.read(os.path.dirname(mat_file[0])+'/name_checked.txt')
        MIRname_filename_lut = np.array([('XX','XX')]*len(data),dtype=np.dtype([('old','S20'),('new','S20')]))
        MIRname_filename_lut = MIRname_filename_lut.view(np.recarray)
        MIRname_filename_lut.old = data['col1']
        MIRname_filename_lut.new = data['col2']

    idx_plot = np.where(high_res_cte.plotMask == 2)
    idx_out = np.where(high_res_cte.plotMask != 2)
    frp_previous = np.zeros(high_res_cte.grid_e.shape)
    #f_modif_metric = open('./modif_metric.txt','w')
    modif_metric = [1,0]
    nbre_consecutive_bad_frame = 0
    i_file_first = -999
    listframeOK_new = []
    #loop over the frame
    ####################
    for i_file, filename in enumerate(mat_file[:-1]):

        image_name = filename
        res = io.loadmat(image_name)
        
        MIR_name = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]
        for i_cc, cc in enumerate(MIR_name):
            if not cc.isalpha():
                break
        MIR_number = int(MIR_name[i_cc:])
        in_ = np.array(res[MIR_name+'_DateTime'][0],dtype=np.int) 
        in_[-1] = 1.e3 * in_[-1]
        img_time = (datetime.datetime(*in_)-ignitionTime).total_seconds()
        img = res[MIR_name][::-1].T
        nx,ny = img.shape[:2]

        #update MIR_name if not with 6 digit in the number.
        if MIRname_filename_lut is not None:
            MIR_name = MIRname_filename_lut.new[np.where(MIRname_filename_lut.old == MIR_name)][0] 

        #remove backgrounf temperature
        T_min = img.min()
        idx_background = np.where(img < T_min+5.)
        img[idx_background] = T_min+5

        #transform img in radiance
        img = planck_radiance(np.array([3.9]*(nx*ny)),img.flatten()).reshape(nx,ny)

        #apply filter if on:
        ###################
        if filter_on:
            filter_transmission = .3
            if filter_first_last_frame[0] == 'all': # for all frame
                img = old_div(img, filter_transmission)
            else: 
                if (MIR_number >= filter_first_last_frame[0]) & (MIR_number <= filter_first_last_frame[1]):
                    img = old_div(img, filter_transmission)
        
        #get background radiance
        if i_file == 0 :
            radiance_bckgrd = img.min()

        
        #load corner fire pixel location
        #################################
        if cameraLocation == 'helicopter':
            fileCfPicxel = path_cf + 'cfPixel_'+cameraName+'_'+MIR_name+'.npy'
            if not os.path.isfile(fileCfPicxel):
                print(MIR_name, 'no cf \r', end=' ')
                continue
            src_pts = np.load(fileCfPicxel)    
       
        elif cameraLocation == 'fix':
            f = open(path_cf+'cfPixel_'+cameraName+'_all.txt','r')
            lines = f.readlines()
            f.close()
            if 'format:' in lines[0]: 
                format_cfPixel = lines[0].split(':')[1].replace(' ','').rstrip()
            else:
                'print format missing in ', path_cf+'cfPixel_'+cameraName+'_all.txt'
                pdb.set_trace()
            if format_cfPixel == 'ENVI':
                src_pts = np.zeros([2,4])
                for i_line, line in enumerate(lines[1:]):
                    src_pts[:,i_line] = line.rstrip().split()[:2]
                src_pts[1,:] = (ny*np.ones(src_pts.shape[1])) - (src_pts[1,:]-np.ones(src_pts.shape[1]))
            else:
                print('need to get an entry for this format ',  format_cfPixel)
                print('stop here')
                pdb.set_trace()

        else:
            print('bad definition of camera location = ', cameraLoc)
            pdb.set_trace()
        
        line = '{:s} t={:.2f}s'.format(MIR_name,img_time)
        print(line, end=' ')        
        #f_modif_metric.write(line + ' ')
   

        #georef MIR
        ############
        #print filename
        if (cameraLocation == 'fix') :
            if (i_file == 0) :      
                rad_geo , rad_raw, pixel_map_raw, pixel_gridPt_lookUpTable_raw, pixel_size_raw = warp_ir(src_pts[:2,:], cf_gps_utm, img,radiance_bckgrd, high_res_cte, MIR_name, out_dir)
                fixCamInfo = pixel_map_raw, pixel_gridPt_lookUpTable_raw, pixel_size_raw
            else:
                rad_geo , rad_raw, pixel_map_raw, pixel_gridPt_lookUpTable, pixel_size_raw = warp_ir(src_pts[:2,:], cf_gps_utm, img,radiance_bckgrd, high_res_cte, MIR_name, out_dir,fixCamInfo=fixCamInfo)
        else:
            rad_geo , rad_raw, pixel_map_raw, pixel_gridPt_lookUpTable, pixel_size_raw = warp_ir(src_pts[:2,:], cf_gps_utm, img,radiance_bckgrd, high_res_cte, MIR_name, out_dir)

        #plt.imshow(np.ma.masked_where(high_res_cte.plotMask!=2,rad_geo).T,origin='lower',interpolation='nearest',extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy))
        #plt.imshow(rad_geo.T,origin='lower',interpolation='nearest',extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy))
        #[plt.scatter(pt[0],pt[1],color='r',s=80) for pt in cf_gps_utm.T]
        #plt.show()
        #pdb.set_trace()


        #compute FRP from raw data
        ##########################
        frp_raw = old_div((rad_raw-rad_raw.min()) * (pixel_size_raw * boltzmann_constant),fit_planck_constant)  * 1.e-3 # kW
        nx_raw,ny_raw = rad_raw.shape 
        temp_raw = planck_temperature(np.array([3.9]*(nx_raw*ny_raw)),rad_raw.flatten()).reshape(nx_raw,ny_raw)

        #transform back to BT
        nx_geo,ny_geo = rad_geo.shape 
        temp_geo = planck_temperature(np.array([3.9]*(nx_geo*ny_geo)),rad_geo.flatten()).reshape(nx_geo,ny_geo)
 
        #calculate FRP form georef data
        ################
        psize = dx*dy
        frp_geo =  old_div((rad_geo-rad_geo.min()) * (psize * boltzmann_constant),fit_planck_constant)  * 1.e-3 # kW 

        #quality control
        ################
        totFrp_out_plot = frp_geo[idx_out].sum()
        totFrp_in__plot = frp_geo[idx_plot].sum()
        ratio_frp_outside_plot = old_div(totFrp_out_plot,totFrp_in__plot)
       
        totFrp_raw = frp_raw.sum()
     
        if not flag_use_old_list_frame_ok: 

            if (i_file > i_file_first) & (i_file_first>=0):
                modif_metric = scipy.stats.spearmanr(frp_previous.flatten(), frp_geo.flatten())
            
            if ( modif_metric[0] < 0.7) & (nbre_consecutive_bad_frame <= 2) :
                nbre_consecutive_bad_frame += 1
                print('dropped - corr = ', modif_metric[0], modif_metric[1]) 
                continue
          
            if  (nbre_consecutive_bad_frame > 2) | (modif_metric[0] < 0.85): # modif_metric[0] < 0.6 :
                fig=plt.figure(figsize=(15,15))
                extent=(grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy)
                ax = plt.subplot(111)
                #plot contour
                ax.contour(grid_e+dx,grid_n+dy,plotMask,[0,1,2],cmap=cm.Greys_r)
                #plot previous frp
                ax.imshow(np.ma.masked_where(frp_previous==0,frp_previous).T,origin='lower',interpolation='nearest',extent=extent)
                #plot new frp
                ax.contour(grid_e+dx,grid_n+dy,frp_geo,np.linspace(np.ma.masked_where(frp_geo==0,frp_geo).min(),frp_geo.max(),num=5),linewidths=2,colors='r')
                #plot cf location
                for pt in np.dstack((cf_gps_utm[0,:],cf_gps_utm[1,:]))[0]:
                    ax.scatter(pt[0],pt[1],s=100,facecolors='none')
                ax.axes.get_xaxis().set_visible(False)
                ax.axes.get_yaxis().set_visible(False)
                #
                fig.text(.2,.95,'{:s} t={:.2f}s -- corr = {:.2f} -- red contour for new time'.format(MIR_name,img_time,modif_metric[0]))
                callback,byes,bno = add_askyesorno(fig, 'Is frame ok?')
                plt.show()
                plt.close(fig)
                res = callback.ind
                if res == 'yes':
                    modif_metric = [1.,0]
                    nbre_consecutive_bad_frame = 0
                else:
                    nbre_consecutive_bad_frame += 1
                    continue

            if i_file_first == -999:
                i_file_first = i_file
            
            listframeOK_new.append(MIR_name)
        
        else:
            if MIR_name not in listframeOK_old:
                print('')
                continue

        nbre_consecutive_bad_frame = 0
        frp_previous = frp_geo

        line = 'FRP={:.2f} kW  - ratio_out={:.2f} - {:.2f} {:.2f} -- raw FRP={:.2f} kW'.format( totFrp_in__plot+totFrp_out_plot, ratio_frp_outside_plot, modif_metric[0],modif_metric[1],totFrp_raw)
        print(line, i_file_first)
        #f_modif_metric.write(line+'\n')

        # store frp and time
        ###############
        high_res_time.frp_saved[:,:,i_file] = frp_geo
        high_res_time.temp_saved[:,:,i_file] =  temp_geo
        time_saved[i_file] = img_time 
        MIR_name_saved[i_file] = MIR_name


        #fill up arrival time
        #####################################
        #T_arrivalTime = 500
        #T_arrivalTime = 600
        idx = np.where( (high_res_cte.arrivalTime == 0) & (temp_geo > T_arrivalTime) )
        high_res_cte.arrivalTime[idx] = img_time


        #fill up diag array
        ######################################
        if scaling_ratio_res> 1: 
            dx_diag, dy_diag = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]
            rad_geo_diag =  downgrade_resolution_4nadir(rad_geo, diag_res_cte , flag_interpolation='conservative' )
            n_all = rad_geo_diag.flatten().shape[0]
            
            diag_res_time.frp_saved[:,:,i_file]  = old_div(rad_geo_diag * ( (dx_diag*dy_diag) * boltzmann_constant),fit_planck_constant)  * 1.e-3 # kW
            diag_res_time.temp_saved[:,:,i_file] = planck_temperature(np.array([3.9]*n_all),rad_geo_diag.flatten()).reshape(*diag_res_cte.shape)
     
            if diag_res_time.temp_saved[:,:,i_file].min() < 300:
                pdb.set_trace()

            #plt.imshow(diag_res_time.temp_saved[:,:,i_file].T, origin='lower',interpolation='nearest')
            #plt.colorbar()
            #plt.show()
            #pdb.set_trace()
       
            ## Now arrival time is computer with the residence time
            #idx = np.where( (diag_res_cte.arrivalTime == 0) & ( diag_res_time.temp_saved[:,:,i_file] > T_arrivalTime) )
            #diag_res_cte.arrivalTime[idx] = img_time

            #ax = plt.subplot(131)
            #im = ax.imshow(diag_res_time.temp_saved[:,:,i_file].T,origin='lower',interpolation='nearest')
            #plt.colorbar(im)
            #ax = plt.subplot(132)
            #im = ax.imshow(diag_res_cte.arrivalTime.T,origin='lower',interpolation='nearest')
            #ax = plt.subplot(133)
            #im = ax.imshow(high_res_cte.arrivalTime.T,origin='lower',interpolation='nearest')
            #plt.colorbar(im)
            #plt.show()
            #pdb.set_trace()
            
        #save diagnostic in npy format (image is done after in create_mir_animation)
        ########################################
        #fig = plt.figure() 
        #ax = plt.subplot(111)
        #T_threshold = temp_geo.min()+5 # 5 for 172
        #imm = ax.imshow(np.ma.masked_where(temp_geo<T_threshold, temp_geo).T,origin='lower',interpolation='nearest')
        #ax.set_axis_off()
        #fig.text(.8, .89,'t = {:.3f} s'.format(img_time),size='18')
        #cbaxes = fig.add_axes([0.1, 0.06, 0.4, 0.03])
        #fig.colorbar(imm, orientation='horizontal',cax = cbaxes)
        #fig.savefig(out_dir + 'mir_geo_{:06d}.png'.format(MIR_number))
        #plt.close(fig)
        #
        np.save(out_dir + 'mir_frp_temp_geo_'+MIR_name,[[img_time],frp_geo,temp_geo,frp_raw,temp_raw])

    #f_modif_metric.close()

    ##create video 
    #create_animation(out_dir,cameraName,suffix='mir_geo',extension='.png')
    
    if not flag_use_old_list_frame_ok: 
         np.save(out_dir+'../list_frame_ok.npy',listframeOK_new)

    return time_saved, MIR_name_saved,  \
           high_res_time, high_res_cte, \
           diag_res_time, diag_res_cte


###################################################
#fit fct
def lamda_fct__(x,params,ambientT):
    y = np.zeros(x.shape)
    for i,x_ in enumerate(x):
        a, b, c, d, f = params
        e = ambientT
        #d = 1
        if x_ < f : 
            y[i] = e
        else:
            y[i] =  e + a**b * (x_-f)**b * math.exp(-c**d * (x_-f)**d)
    return y


#####################################################
def get_residenceTime(data_x_in,data_y_in,T_residTime, T_arrivalTime):

    #smooth scatter point over 5s time interval
    dx = 5. # 1s
    data_x = np.arange(data_x_in.min(),data_x_in.max()+2*dx,dx)
    data_y = np.zeros(data_x.shape)
    for i, x_ in enumerate(data_x[:-1]):
        idx = np.where( (data_x_in>=x_) & (data_x_in< data_x[i+1]) )
        if len(idx[0])>0:
            data_y[i] = data_y_in[idx].max()
        else:
            data_y[i] = -999.
    idx  = np.where( data_y > 0 )
    data_x = data_x[idx]
    data_y = data_y[idx]
    
    
    #plt.scatter(data_x,data_y,c='k',s=80)

    #smooth scatter point: remove singular extreme value from local mean over window of 5 pt
    for i, y in enumerate(data_y):
        if (i >= 2) & (i< data_x.shape[0]-2): 
            idx = np.arange(i-2,i+2 +1)
        elif i < 2: 
            idx = np.arange(0,5)
        elif i >= data_x.shape[0]-2:
            idx = np.arange(-6,-1)

        local_mean = data_y[idx].mean()
        local_std  = data_y[idx].std()
        #print local_mean, local_std
        if np.abs(y - local_mean) > 1.5*local_std: 
            data_x[i] = -1000
    idx  = np.where( data_x > 0 )
    data_x = data_x[idx]
    data_y = data_y[idx]

    #ArrivalTime
    ############
    ArrivalTime = -999
    #for i, time_ in enumerate(data_x_in):
    #    if data_y_in[i] > T_arrivalTime:
    #        ArrivalTime = time_
    #        break

    idx = np.where(data_y > T_residTime) # run opt only when 5 points are above T_residTime
    if len(idx[0]) < 5: 
        residenceTime = -999.
        return residenceTime, ArrivalTime, 'na'
        

    #res = np.histogram(data_y,bins=np.arange(data_y.min(),data_y.max()+20,20))
    #hist = res[0]
    #hist_edges = res[1]
    #if (hist[-2] == 0) & (hist[-1] == 1): # remove the upper point
    #    idx = np.where(data_y < hist_edges[-2])
    #    data_x = data_x[idx]
    #    data_y = data_y[idx]

    #plt.scatter(data_x,data_y,c='w')
    #plt.show()
    #pdb.set_trace()
    
    #fit fct
    def lamda_fct(x,params):
        y = np.zeros(x.shape)
        for i,x_ in enumerate(x):
            a, b, c, d, f = params
            e = ambientT
            #d = 1
            if x_ < f : 
                y[i] = e
            else:
                y[i] =  e + a**b * (x_-f)**b * math.exp(-c**d * (x_-f)**d)
        return y
    
    #residual
    def residual(params, data_y, data_x):
        y_model = lamda_fct(data_x,params)
        idx = np.where(data_y > .95*data_y.max())
        if False: #(y_model.max() < max([600,data_y[idx].mean()]) )                | \
           #(np.abs(y_model[0] - data_y[0]) > 50) :
            residual = 1.e12
        else:
            #model error
            error_model = data_y-y_model
            
            '''
            #integral error
            #for the model
            dx_new = (data_x.max()-data_x.min())/500
            x_new = np.arange(data_x.min(),data_x.max()+dx_new,dx_new)
            y_model2 = lamda_fct(x_new,params)
            int_model = y_model2.sum()*dx_new

            #for the data 
            dx_data = data_x[1] - data_x[0]  # not sorted, all tc are stored sequentially
            int_data = 0
            for i_, (x,y) in enumerate(zip(data_x[:-1],data_y[:-1])):
                int_data += y * (data_x[i_+1]-x)
            
            erro_int = int_data - int_model

            index_residual = np.where(data_x> params[-1])
            '''
            #residual = np.sum(error_model[index_residual]**2) + erro_int**2
            residual = np.sum(error_model**2)

            #print '{0:6.3f} {1:6.3f} {2:6.3f} {3:6.3f} {4:6.3f} -- residual = {5:}'.\
            #format(params[0],params[1],params[2],params[3],params[4], residual)
            #format(params[0],params[1],params[2],params[3], residual,np.sum(error_model[index_residual]**2),erro_int**2)
            #sys.stdout.flush()
        
        return residual
    
    #set up param for the fit
    x_peak = data_x[data_y.argmax()]
    ranges_param = [(1.,5.), (1.,5.), (1.e-1,1.e0),(.1,2),(x_peak-50,x_peak+20)]
    ambientT = data_y.min() # T_threshold
   
    #call brute force
    res = scipy.optimize.brute( residual, ranges_param, Ns=5, args=(data_y,data_x))#, finish=None)
    
    x_plot = np.arange(data_x.min(),data_x.max(),.1)
    T_model = lamda_fct(x_plot,res)
    idx = np.where(T_model > T_residTime)
    if (len(idx[0]) == 0) | (T_model.max() < T_residTime ): 
        return -1001, ArrivalTime, 'na'
    time_flame = x_plot[idx]
    try :
        residenceTime = time_flame.max() - time_flame.min()
    except ValueError:
        pdb.set_trace()

    nbre_zeros = 0
    for i_, x_ in enumerate(x_plot[:-1]):
        if (T_model[i_] < T_residTime) & (T_model[i_+1] >= T_residTime):
            #print '--', x_
            nbre_zeros += 1
        if (T_model[i_] > T_residTime) & (T_model[i_+1] <= T_residTime):
            #print '--', x_
            nbre_zeros += 1


    if ( nbre_zeros < 2) : 
        #plt.scatter(data_x,data_y)
        #plt.plot(x_plot,lamda_fct(x_plot,res),c='r')
        #plt.axhline(y=T_residTime)
        #plt.title('{:6.3f} -- {:6.3f}'.format(residenceTime, residual(res, data_y, data_x) ))
        #print ''
        #print T_model[0], T_residTime, nbre_zeros
        #plt.show()
        
        return -1002, ArrivalTime, 'na'

        #pdb.set_trace()
    #if residenceTime > 20:
    #    plt.scatter(data_x,data_y)
    #    plt.plot(x_plot,lamda_fct(x_plot,res),c='r')
    #    plt.axhline(y=T_residTime)
    #    plt.title('{:6.3f}'.format(residenceTime))
    #    plt.show()
    #pdb.set_trace()


    return residenceTime, ArrivalTime,res

######################################################
def get_perimeter(in_, plotMask, contour_nbre_pixel_threshold=10, \
                  flag_time = 'na',                               \
                  flag_debug = True,                              \
                  flag_remove_peninsula=True,                     \
                  flag_fillUp=False,                              \
                  flag_return_mask=False                          ):
    
    if in_.max() != 1 : 
        pdb.set_trace()
   
    #if flag_fillUp:
    #    idx = np.where(in_ == 1)
    #    for [i,j] in zip(idx[0], idx[1]):
    #        MERDE


    if flag_remove_peninsula:
        #remove  peninsula type point
        idx = np.where(in_ == 1)
        for i_pt,i in enumerate(idx[0]):
            j = idx[1][i_pt]
            roi = np.copy(in_[i-1:i+2,j-1:j+2]).flatten()
            if roi.sum() == 2 :
                in_[i,j] = 0

    out_ = np.zeros(in_.shape)
    out_contourTag = np.zeros(in_.shape)

    thresh = np.copy(in_) * 255
    thresh = np.array(thresh,dtype=np.uint8)
    if flag_fillUp:
        image, contours, hierarchy = cv2.findContours(thresh,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
        
        #fill up the mask
        in_ = np.zeros(in_.shape)
        width, height = plotMask.shape
        
        for i_c, contour in enumerate(contours):
            if hierarchy[0][i_c][-1] != -1: 
                continue
            if len(contour) < contour_nbre_pixel_threshold:
                continue

            polygon =[ tuple(pt[0]) for pt in contour ]

            img = Image.new('L', (width, height), 0)
            ImageDraw.Draw(img).polygon(polygon, outline=1, fill=1)
            idx = np.where(np.array(img) == 1)
            in_[idx] = 1

    else:
        image, contours, hierarchy = cv2.findContours(thresh,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    

    i_pt = 1
    for i_c, contour in enumerate(contours):
        
        if (flag_fillUp) & (hierarchy[0][i_c][-1] != -1): 
            continue

        if len(contour) < contour_nbre_pixel_threshold:
            continue

        for i, pt in enumerate(contour):
            out_[pt[0][1],pt[0][0]] = i_pt +1
            out_contourTag[pt[0][1],pt[0][0]] = i_c + 1
            i_pt += 1
    
    '''
    plt.figure()
    plt.imshow(np.ma.masked_where(out_==0,out_).T,origin='lower',interpolation='nearest')
    plt.figure()
    plt.imshow(np.ma.masked_where(in_==0,in_).T,origin='lower',interpolation='nearest')
    plt.show()
    pdb.set_trace()
    '''

    #ax = plt.subplot(121)
    #ax.imshow(in_.T,origin='lower',interpolation='none')

    #ax = plt.subplot(122)
    #ax.imshow(np.ma.masked_where(out_==0,out_).T,origin='lower',interpolation='none')

    #plt.show()

    if flag_time == 'tdt':
        if flag_return_mask:
            return -1 * out_, out_contourTag, in_
        else:
            return -1 * out_, out_contourTag
    
    else:
        if flag_return_mask:
            return out_, out_contourTag, in_
        else:            
            return out_, out_contourTag

    '''
    nx,ny = in_.shape

    if flag_clean:
        #fill up background pt with 4 direct neightbourgh
        idx = np.where(in_ == 0)
        for i_pt,i in enumerate(idx[0]):
            j = idx[1][i_pt]
            if (i == 0.) | (i == nx-1): 
                continue
            if (j == 0.) | (j == ny-1): 
                continue
            mask_direct_neighbourg = (np.array([i,i,i+1,i-1]),np.array([j-1,j+1,j,j]))
            tmp = in_[mask_direct_neighbourg]
            if tmp.sum() == 4 :
                in_[i,j] = 1

    out_ = np.zeros(in_.shape)
    idx = np.where(in_ == 1)
    for i_pt,i in enumerate(idx[0]):
        j = idx[1][i_pt]
        roi = np.copy(in_[i-1:i+2,j-1:j+2]).flatten()
        if 0. in roi:
            out_[i,j] = 1

    if flag_clean:
        #clean the contour
        
        #
        idx = np.where(out_ == 1)
        for i_pt,i in enumerate(idx[0]):
            j = idx[1][i_pt]
            mask_direct_neighbourg = (np.array([i,i,i+1,i-1]),np.array([j-1,j+1,j,j]))
            tmp = in_[mask_direct_neighbourg]
            if tmp.sum() == 4 :
                out_[i,j] = 0
       
        i_while = 0
        while (i_while < 2):
            idx = np.where(out_ == 1)
            for i_pt,i in enumerate(idx[0]):
                j = idx[1][i_pt]
                tmp = np.copy(in_[i-1:i+2,j-1:j+2])
                nbre_neighbourg = len(np.where(tmp == 0)[0])
                if nbre_neighbourg >= 5:
                    out_[i,j] = 0
            i_while += 1
    return out_
    '''

####################################################
def fit_fct_around_pt(x_neighbour,y_neighbour,xg_new,yg_new,dx_new,Ffront_line_new_loc,i_pt):
    
    nbre_neighbour = x_neighbour.shape[0]
    
    #sort point along the ff
    sorted_pts = sorted(zip(x_neighbour,y_neighbour))
    x_neighbour_sorted = np.zeros(nbre_neighbour); y_neighbour_sorted = np.zeros(nbre_neighbour)        
    x_neighbour_sorted[0] = sorted_pts[0][0]
    y_neighbour_sorted[0] = sorted_pts[0][1]
    sorted_pts_selected = list(zip(x_neighbour_sorted[0:1],y_neighbour_sorted[0:1]))
    #after that we populate the array _sorted with the closest neighbour
    tree_neighbour    = scipy.spatial.cKDTree(sorted_pts) # all point tree
    for i_nei in range(1,nbre_neighbour):
        point_here = (x_neighbour_sorted[i_nei-1],y_neighbour_sorted[i_nei-1])
        d_, inds_ = tree_neighbour.query(point_here, k = 4)
        #select the right index of inds
        #pdb.set_trace()
        for index in inds_:
            if index >= len(sorted_pts):
                pdb.set_trace()
            #print index, len(sorted_pts)
            if sorted_pts[index] in sorted_pts_selected:
                continue
            else:
                index_selected = index
                break
        x_neighbour_sorted[i_nei] = sorted_pts[index_selected][0]
        y_neighbour_sorted[i_nei] = sorted_pts[index_selected][1]
        sorted_pts_selected = list(zip(x_neighbour_sorted[:i_nei+1],y_neighbour_sorted[:i_nei+1]))
        #print '**', index_selected
        #print '------'

    x_neighbour = np.array(x_neighbour_sorted) 
    y_neighbour = np.array(y_neighbour_sorted) 
    
    flag_fit = False
    order = 3
    while not flag_fit :
        z = np.polyfit(x_neighbour,y_neighbour,order) # cubic least square interpolation
        f_ff_xy = np.poly1d(z)
        error_xy = math.sqrt( ((y_neighbour-f_ff_xy(x_neighbour))**2).sum())

        index_ = np.where( ( np.abs(yg_new-f_ff_xy(xg_new))< 1.5*dx_new ) & (Ffront_line_new_loc == i_pt+1) )
        if len(index_[0]) > 4 :
            return f_ff_xy,error_xy
        else:
            if order > 10 : 
                print('order of the fit in fit_fct_around_pt start to be large !:', order)
                return None, 999
                pdb.set_trace()
            order += 1


##################################################################
def get_time_advancement_ahead_of_current_normal_direction(time,i_pt,i_loc,j_loc,incres_reso,normal_pt,index,\
                                                           Ffront_line_new_loc,ArrivalTime_new,mask_plot_new):
        
    i_loc_new = int(index[0].mean())
    j_loc_new = int(index[1].mean())

    iii = 1
    iii_ = iii * normal_pt[0]
    jjj_ = iii * normal_pt[1]
    i_loc_new_ahead = i_loc_new
    j_loc_new_ahead = j_loc_new
    time_along_the_way = [time]
    while ( (int(round(iii_)) < 2 * incres_reso ) & (int(round(jjj_)) == 2 * incres_reso ))          \
                                     | ( Ffront_line_new_loc[i_loc_new_ahead,j_loc_new_ahead] != 0 ) \
                                     | ( mask_plot_new[i_loc_new_ahead,j_loc_new_ahead] == 1 ) :
        iii += 1
        iii_ = iii * normal_pt[0]
        jjj_ = iii * normal_pt[1] 
        i_loc_new_ahead = i_loc_new + iii * normal_pt[0]
        j_loc_new_ahead = j_loc_new + iii * normal_pt[1]

        if (Ffront_line_new_loc[i_loc_new_ahead,j_loc_new_ahead] != Ffront_line_new_loc[i_loc_new,j_loc_new]) & (ArrivalTime_new[i_loc_new_ahead,j_loc_new_ahead] != 0):  
            time_along_the_way.append(ArrivalTime_new[i_loc_new_ahead,j_loc_new_ahead])

        if iii >= 1000:
            break # we have enough point
            #print 'did not find the point ahead ....'
            #pdb.set_trace()
    
    if len(time_along_the_way) == 0:
        return 0,0,i_loc_new_ahead,j_loc_new_ahead,None
    
    #print time_along_the_way

    #get the trend, if time going up, all right, if not, we inverse the normal
    time_along_the_way = np.array(time_along_the_way)
    x_along_the_way = np.arange(time_along_the_way.shape[0])
    slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(x_along_the_way,time_along_the_way)
    
    return slope,r_value,i_loc_new_ahead,j_loc_new_ahead, time_along_the_way


######################################################################
def get_ros(i_t,j_t,normal_pt,mask_plot,Ffront_line_new_loc,ArrivalTime_new,time_t,time_tdt,reso,time_line):
    '''
    get_distance_to_next_contour along the normal to the fire front
    if we cannot find contour for time + dt then we compute the average ros on the longer time duration available
    '''

    flag_local_debug = False

    dx,dy = reso

    iii = .3
    iii_ = iii * normal_pt[0]
    jjj_ = iii * normal_pt[1]
    i_t_ahead = i_t
    j_t_ahead = j_t
    
    i_t_ahead_arr = [i_t]
    j_t_ahead_arr = [j_t]

    time_t_pt = ArrivalTime_new[i_t,j_t]
    #time_t_min = time_line[]
    #time_t_max = time_line[]

    if flag_local_debug:
        print('######################')
        print('####', time_t,time_tdt)

    time_along_the_way = [time_t_pt]
    while ( mask_plot[i_t_ahead,j_t_ahead] == 2) & (ArrivalTime_new[i_t_ahead,j_t_ahead] != 0) :
       
        iii += .3
        iii_ = int(round(iii * normal_pt[0],0))
        jjj_ = int(round(iii * normal_pt[1],0))
    
        #print iii, iii_, jjj_
        #pdb.set_trace()

        if (iii_ == 0) & (jjj_ == 0) :
            continue

        i_t_ahead = i_t + iii_
        j_t_ahead = j_t + jjj_
      
        i_t_ahead_arr.append(i_t_ahead)
        j_t_ahead_arr.append(j_t_ahead)
    
        #try :
        #    print i_t_ahead_arr[-1],j_t_ahead_arr[-1], '==', ArrivalTime_new[i_t_ahead_arr[-2],j_t_ahead_arr[-2]], ArrivalTime_new[i_t_ahead_arr[-1],j_t_ahead_arr[-1]], '==', time_along_the_way[-1]
        #except IndexError:
        #    pdb.set_trace()

        if (ArrivalTime_new[i_t_ahead_arr[-1], j_t_ahead_arr[-1]] < ArrivalTime_new[i_t_ahead_arr[-2], j_t_ahead_arr[-2]] ): 
            # going backward in time. stop here and estimate best ROS
            distance =  np.sqrt( (dx*(i_t_ahead_arr[-2] - i_t) )**2  + (dy*(j_t_ahead_arr[-2] - j_t) )**2 )
            if (len(time_along_the_way) == 1): 
                ros = 0.
                if flag_local_debug:
                    print('@6')
                    print(time_along_the_way)
            elif (time_along_the_way[-2] <= time_t_pt):
                ros = 0.
                if flag_local_debug:
                    print('@1',  ArrivalTime_new[i_t_ahead_arr[-2], j_t_ahead_arr[-2]],  ArrivalTime_new[i_t_ahead_arr[-1], j_t_ahead_arr[-1]])
                    print('@1', i_t, iii, iii_, i_t_ahead_arr[-1])
                    print('@1', j_t, iii, jjj_, j_t_ahead_arr[-1])
                    print('--')
                    print(i_t_ahead_arr)
                    print(j_t_ahead_arr)

                #pdb.set_trace()
            else:
                ros = old_div(distance, (time_along_the_way[-2]-time_t_pt))
            if (np.isnan(ros)) | (np.isinf(ros)):
                pdb.set_trace()
            #print 'ex1', ros
            return ros

        #print i_t_ahead, j_t_ahead, time_along_the_way[-1] 

        if ( Ffront_line_new_loc[i_t_ahead,j_t_ahead] != Ffront_line_new_loc[i_t,j_t]) & \
           ( ArrivalTime_new[i_t_ahead,j_t_ahead]     != 0):  

            time_along_the_way.append(ArrivalTime_new[i_t_ahead,j_t_ahead])

        if time_along_the_way[-1] >= time_tdt: # compute distance
            distance =  np.sqrt( (dx*(i_t_ahead - i_t) )**2  + (dy*(j_t_ahead - j_t) )**2 )            
            if (len(time_along_the_way) == 1): 
                if flag_local_debug:
                    print('@5')
                ros = 0.
            elif (time_along_the_way[-2] <= time_t_pt):
                if len(time_along_the_way) ==2 :
                    ros = old_div(distance, (time_tdt-time_t_pt)) # assume that normal is right, so this should be a peninsula that is not capture by ff at time t+dt
                else:
                    ros = 0.
                if flag_local_debug:
                    print('@2', ros)
                    print(time_along_the_way)
                #pdb.set_trace()
            else:
                ros = old_div(distance, (time_tdt-time_t_pt))

            if (np.isnan(ros)) | (np.isinf(ros)):
                pdb.set_trace()
            #print 'ex2', ros
            return ros

        if iii >= 1000:
            if flag_local_debug:
                print('@4')
            return 0
            #break # we have enough point
            #print 'did not find the point ahead ....'
            #pdb.set_trace()
     
    if len(time_along_the_way) == 1:
        if flag_local_debug:
            print('@3')        
        return 0

    if time_along_the_way[-1] == time_t_pt: 
        return 0

    distance = np.sqrt( (dx*(i_t_ahead_arr[-2] - i_t) )**2  + (dy*(j_t_ahead_arr[-2] - j_t) )**2 )
    ros = old_div(distance, (time_along_the_way[-1]-time_t_pt))
    if (np.isnan(ros)) | (np.isinf(ros)):
                pdb.set_trace()
    #print 'ex3', ros
    return ros


######################################################################
def get_direction_parallel2ff(x,y):
    slope, intercept, r_value, p_value, std_err = stats.linregress(x,y)
    error = math.sqrt(((y-(slope*x+intercept))**2).sum())
    
    return slope, intercept, error


######################################################################
def get_local_ff_length(f_ff,x,submask,extent,flag):

    #plt.figure()
    #ax = plt.subplot(111)

    x_sorted = sorted(set(np.round(x,4).tolist()))
    dist = 0
    #print x_sorted
    for i, x_ in enumerate(x_sorted[:-1]):
        xp1_ = x_sorted[i+1]
        yp1_ = f_ff(xp1_)

        xp0_ = x_
        yp0_ = f_ff(xp0_)

        dist += np.sqrt( (yp1_ - yp0_)**2 + (xp1_ - xp0_)**2)

    #print dist
    #pdb.set_trace()

    '''
    ax.imshow(np.ma.masked_where(submask==0,submask).T,interpolation='nearest',extent=extent,origin='lower')
    for x_ in x:
        if flag == 'yx':
            plt.scatter(f_ff(x_),x_,c='k',s=80)
        else:
            plt.scatter(x_,f_ff(x_),c='k',s=80)

    for i, x_ in enumerate(x_sorted):
        if flag == 'yx':
            ax.scatter(f_ff(x_),x_,c='w',s=40)        
        else:
            ax.scatter(x_,f_ff(x_),c='w',s=40)
    
    ax.set_title('dist = {:6.3f}'.format(dist))
    plt.show()

    #pdb.set_trace()
    '''

    return dist

######################################################################
def get_normal(ii, jj, arrivalTime, ff_time_t ):
   
    #with forward scheme
    iidx = 1
    while (ff_time_t[ii+iidx,jj] != 1) & (arrivalTime[ii+iidx,jj] == arrivalTime[ii,jj]) & (arrivalTime[ii+iidx,jj] != 0):
        iidx += 1
    jjdy = 1
    while (ff_time_t[ii,jj+jjdy] != 1) & (arrivalTime[ii,jj+jjdy] == arrivalTime[ii,jj]) & (arrivalTime[ii,jj+jjdy] != 0):
        jjdy += 1

    gradient_f_x = old_div(( arrivalTime[ii+iidx,jj   ]-arrivalTime[ii,jj] ), iidx)
    gradient_f_y = old_div(( arrivalTime[ii   ,jj+jjdy]-arrivalTime[ii,jj] ), jjdy)
    norm_f = np.sqrt(gradient_f_x**2+gradient_f_y**2)

    #with backward scheme
    iidx = -1
    while (ff_time_t[ii+iidx,jj] != 1) & (arrivalTime[ii+iidx,jj] == arrivalTime[ii,jj]) & (arrivalTime[ii+iidx,jj] != 0):
        iidx -= 1
    jjdy = -1
    while (ff_time_t[ii,jj+jjdy] != 1) & (arrivalTime[ii,jj+jjdy] == arrivalTime[ii,jj]) & (arrivalTime[ii,jj+jjdy] != 0):
        jjdy -= 1

    gradient_b_x = old_div(( arrivalTime[ii+iidx,jj   ]-arrivalTime[ii,jj] ), iidx)
    gradient_b_y = old_div(( arrivalTime[ii   ,jj+jjdy]-arrivalTime[ii,jj] ), jjdy)
    norm_b = np.sqrt(gradient_b_x**2+gradient_b_y**2)
    
    return [old_div(gradient_f_x,norm_f),old_div(gradient_f_y,norm_f)], [old_div(gradient_b_x,norm_b),old_div(gradient_b_y,norm_b)] 


######################################################################
def extract_fireSCene_diagnostic(cameraName,                                            \
                                 time_resolution, time_saved, MIRname_saved, frame_vis,       \
                                 data_time, data_cte, high_res_time, high_res_cte,      \
                                 roi_window, constant, T_residTime_max, T_residTime_min,\
                                 out_dir_fireScene,path_vis,flag_plot=False             ):
   
    grid_e      = data_cte.grid_e
    grid_n      = data_cte.grid_n
    plotMask    = data_cte.plotMask
    arrivalTime = data_cte.arrivalTime
    residenceTime = data_cte.residenceTime
    dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]
    dx_high_res,dy_high_res = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]
    frp_saved = data_time.frp_saved
    temp_saved = data_time.temp_saved
    time_line = []

    T_arrivalTime, fit_planck_constant, boltzmann_constant = constant
    
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 14.
    mpl.rcParams['xtick.labelsize'] = 18.
    mpl.rcParams['ytick.labelsize'] = 18.
    mpl.rcParams['figure.subplot.left'] = .1
    mpl.rcParams['figure.subplot.right'] = .9
    mpl.rcParams['figure.subplot.top'] = .9
    mpl.rcParams['figure.subplot.bottom'] = .1
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05    
     
    #plt.ion()
    #fig = plt.figure()
    #ax = plt.subplot(111)
    ff_flow = np.zeros(grid_e.shape,dtype=np.dtype([('ros',float),('normal_x',float),('normal_y',float),('flameDepth',float),('fi',float)])) 
    ff_flow = ff_flow.view(np.recarray) 
    ff_flow.ros = -999.; ff_flow.normal_x = -999.; ff_flow.normal_y = -999.
   
    #arrivalTime   = np.zeros(grid_e.shape)
    #metrics_arrivalTime = np.zeros(time_saved.shape)
    ##compute arrival time.
    ########################   
    #for i_time, time_ in enumerate(time_saved):
    #    if time_ < 0: 
    #        continue
    #    idx = np.where( (arrivalTime == 0) & ( temp_saved[:,:,i_time] > T_arrivalTime) & (plotMask == 2)  )
    #    arrivalTime[idx] = time_
    #    metrics_arrivalTime[i_time] = 1.*len(idx[0])/arrivalTime.flatten().shape[0]

    #select time_line in time_saved
    time = 0.
    mm = []
    while(time < time_saved.max()):
        idx_ = np.where( (time_saved > 0) )
        idx = np.abs(time_saved[idx_]-time).argmin()
        
        time_line.append(time_saved[idx_][idx])
        #mm.append(metrics_arrivalTime[idx_][idx])
        time += time_resolution
    time_line = np.array(time_line)
    
    #print time_line 
    #print mm

    #plt.imshow(arrivalTime.T,origin='lower')
    #plt.show()
    #pdb.set_trace()

    front_time_line = np.zeros([grid_e.shape[0],grid_e.shape[1],time_line.shape[0]])
    for i_time, time in enumerate(time_line[:-1]):

        
        print('t=', time)

        fireScene_2D = np.array(np.zeros(arrivalTime.shape),dtype=([('front',float),('normal_x',float),('normal_y',float),       \
                                                                    ('ros',float),('fi',float),('plotMask',float),('frp',float), \
                                                                    ('temp',float),('residenceTime',float),('flameDepth',float)]))
        # flameDepth and fi are added later.

        fireScene_2D = fireScene_2D.view(np.recarray)
        fireScene_2D.ros = -999
        fireScene_2D.normal_x = -999
        fireScene_2D.normal_y = -999
        
        #save plot mask
        fireScene_2D.plotMask = plotMask

        time_tdt = time_line[i_time+1]
        dt = time_tdt - time

        #save  frp
        idx_frp = np.where(time_saved == time)[0]
        if len(idx_frp)!=1: 
            pdb.set_trace()
        fireScene_2D.frp  = frp_saved[:,:,idx_frp[0]]
        
        #get temperature: get radiance form frp and to back to T 
        mean_rad = old_div(fireScene_2D.frp, ( old_div(((dx*dy) * boltzmann_constant),fit_planck_constant)  * 1.e-3))
        nx, ny  = fireScene_2D.shape
        fireScene_2D.temp =  planck_temperature(np.array([3.9]*(nx*ny)),mean_rad.flatten()).reshape(nx,ny)
        
        if fireScene_2D.temp[:,:].min() < 300.:
            pdb.set_trace()

        #plt.imshow(fireScene_2D.frp.T,origin='lower')
        #plt.show()

        #fire perimeter at time t
        idx = np.where( (arrivalTime>0) & (plotMask == 2) & (arrivalTime<time) )
        maskFF_t = np.zeros(arrivalTime.shape)
        maskFF_t[idx] = 1

        #fire perimeter at time t + dt
        idx = np.where( (arrivalTime>0) & (plotMask == 2) & (arrivalTime<time_tdt) )
        maskFF_tdt = np.zeros(arrivalTime.shape)
        maskFF_tdt[idx] = 1
  
        #plt.imshow(maskFF_t.T,origin='lower',interpolation='nearest')
        #plt.imshow(np.ma.masked_where(maskFF_tdt !=1 ,maskFF_tdt).T, origin='lower',interpolation='nearest', cmap=cm.Greys_r) 
        #plt.show()
        #pdb.set_trace()

        s = [[0,1,0], \
             [1,1,1], \
             [0,1,0]] # for diagonal
        labeled_ff, num_cluster = ndimage.label(maskFF_t, structure=s )
        nx,ny = arrivalTime.shape
        
        if num_cluster  == 0:
            time_line[i_time] = -999
            print('no cluster in the arrival time map')
            continue

        for i_cluster in range(num_cluster):
          
            #if i_cluster <= 1 :
            #    continue
           
            #roi_window = 20
            #roi_window = 40

            label = i_cluster+1
            idx = np.where(labeled_ff == label)
            imax = min([nx-1,idx[0].max() + roi_window])
            imin = max([0   ,idx[0].min() - roi_window])
            jmax = min([ny-1,idx[1].max() + roi_window])
            jmin = max([0   ,idx[1].min() - roi_window])
            ij_llcc = [imin,jmin]
            
            #exctract plotmask and arrival time for the roi
            #----------------------------------------------
            roi_arrivalTime = np.copy(arrivalTime[imin:imax,jmin:jmax])
            roi_plotMask    = np.copy(plotMask[imin:imax,jmin:jmax])
            roi_temp    = np.copy(fireScene_2D.temp[imin:imax,jmin:jmax])

            #only keep the selected cluster
            #------------------------------
            roi_t = np.copy(labeled_ff[imin:imax,jmin:jmax])
            idx_cluster = np.where(roi_t == label)
            idx = np.where(roi_t != label)
            roi_t[idx_cluster] = 1
            roi_t[idx] = 0
            roi_ff_line_t, roi_ff_contour_t_tag = get_perimeter(roi_t,roi_plotMask,flag_debug=True) 
            roi_ff_line_t_all = np.copy(roi_ff_line_t) 
            if len(idx_cluster[0]) < 10:
                #print i_cluster, len(idx_cluster[0])
                #update the big picture with location of ff
                index_ff = np.where(roi_ff_line_t_all >=1 )
                for ii in range(index_ff[0].shape[0]):
                    i = ij_llcc[0] + index_ff[0][ii]
                    j = ij_llcc[1] + index_ff[1][ii]
                    fireScene_2D.front[i,j] = roi_ff_line_t_all[index_ff[0][ii],index_ff[1][ii]]
                continue
            #else:
                #print i_cluster
           
            # create mesh for the roi
            #------------------------------
            gridx_roi = np.copy(grid_e[imin:imax,jmin:jmax]) - grid_e[imin:imax,jmin:jmax].min()
            gridy_roi = np.copy(grid_n[imin:imax,jmin:jmax]) - grid_n[imin:imax,jmin:jmax].min()
            x_roi = gridx_roi[:,0] + .5*dx
            y_roi = gridy_roi[0,:] + .5*dy

            #get perimeter at time t+dt in the same zone
            #------------------------------
            roi_tdt = np.copy(maskFF_tdt[imin:imax,jmin:jmax])
            labeled_roi_tdt, num =  ndimage.label(roi_tdt, structure=s )
            label_tdt = labeled_roi_tdt[idx_cluster[0][0],idx_cluster[1][0]]
            if label_tdt == 0 :
                print('issue: no cluster found in the new image')
                pdb.set_trace()
            
            idx_cluster_tdt = np.where(labeled_roi_tdt == label_tdt)
            idx = np.where(labeled_roi_tdt != label_tdt)
            roi_tdt[idx_cluster_tdt] = 1
            roi_tdt[idx] = 0
            roi_ff_line_tdt, roi_ff_contour_tdt_tag = get_perimeter(roi_tdt,roi_plotMask,flag_time = 'tdt', flag_debug=True)
         
            #remove point form the ff at time t that are still at same location at time t+dt
            #------------------------------
            idx = np.where( (roi_ff_line_tdt <= -1) & (roi_ff_line_t >= 1) )
            roi_ff_line_t[idx] = 0
            
            if len(np.where(roi_ff_line_t >= 1)[0]) == 0 : # no ff left
                #print 'did not move'
                #update the big picture with location of ff
                index_ff = np.where(roi_ff_line_t_all >=1 )
                for ii in range(index_ff[0].shape[0]):
                    i = ij_llcc[0] + index_ff[0][ii]
                    j = ij_llcc[1] + index_ff[1][ii]
                    fireScene_2D.front[i,j] = 1 #roi_ff_line_t_all[index_ff[0][ii],index_ff[1][ii]]
                continue

            # define point along the ff
            #--------------------------
            idx = np.where(roi_ff_line_t >= 1)
            i_loc,j_loc = idx 
            pts_ff = list(zip(x_roi[i_loc],y_roi[j_loc],np.array(roi_ff_line_t[idx],dtype=np.int)))

            if False: #flag_plot:
                plt.imshow(roi_temp.T,origin='lower',interpolation='nearest',alpha=.5)
                plt.colorbar()
                plt.imshow(np.ma.masked_where(roi_ff_line_tdt == 0, roi_ff_line_tdt).T,origin='lower',interpolation='nearest')
                idx = np.where(roi_ff_line_t_all >= 1)
                [plt.scatter(idx[0][i],idx[1][i],color='g',s=200) for i in range(len(idx[0]))]

                idx = np.where(roi_ff_line_t >= 1)
                [plt.scatter(idx[0][i],idx[1][i],color='w',s=100) for i in range(len(idx[0]))]
                plt.show()

                pdb.set_trace()

            # get normal, ros, width for the fire front
            ##############################
            #first the direction, then we ll use the arrival time to ensure the normal is pointind in the direction of the ff propagation
            normal_width_ros_fire_front = np.zeros([roi_ff_line_t.shape[0],roi_ff_line_t.shape[1],4])
            for i_pt,pt_ff in enumerate(pts_ff):
                 

                # get normal
                #-----------
                [normal_f,normal_b] = get_normal(i_loc[i_pt], j_loc[i_pt], roi_arrivalTime, roi_ff_line_t)
                

                # compute ros
                #------------
                ros_f = get_ros(i_loc[i_pt],j_loc[i_pt],normal_f, \
                                roi_plotMask, roi_ff_line_t,      \
                                roi_arrivalTime,time,time_tdt,    \
                                [dx,dy],time_line                 )

                ros_b = get_ros(i_loc[i_pt],j_loc[i_pt],normal_b, \
                                roi_plotMask, roi_ff_line_t,      \
                                roi_arrivalTime,time,time_tdt,    \
                                [dx,dy],time_line                 )

                if (ros_f> 3) | (ros_b > 3): 
                    gradient_ = [normal_f,normal_b]
                    ros_ = np.array([ros_f,ros_b])
                    arg = ros_.argmin()

                    normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],3] = ros_[arg] # ros
                    normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],:2] = gradient_[arg]

                else:
                    normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],3] = ros_f
                    normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],:2] = normal_f

                if normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],3] < 0 : 
                    print(normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],3])
                    pdb.set_trace()

                #check for nan in ros
                if len(np.where(np.isnan(normal_width_ros_fire_front[:,:,3]))[0]) != 0:
                    print('nan in ros ... ')
                    pdb.set_trace()

                #compute fire front width
                #------------------------
                normal_width_ros_fire_front[i_loc[i_pt],j_loc[i_pt],2] = -999 # Ffront_line_new_width[i_loc_new, j_loc_new].mean()  # take the mean, but all value are the same.

                
            #update the big picture
            #######################
            index_ff = np.where(roi_ff_line_t_all >= 1 )
            for ii in range(index_ff[0].shape[0]):
                i = ij_llcc[0] + index_ff[0][ii]
                j = ij_llcc[1] + index_ff[1][ii]
                fireScene_2D.front[i,j] = 1 # roi_ff_line_t_all[index_ff[0][ii],index_ff[1][ii]]
            index_ff = np.where( roi_ff_line_t >= 1 )

            for ii in range(index_ff[0].shape[0]):
                i = ij_llcc[0] + index_ff[0][ii]
                j = ij_llcc[1] + index_ff[1][ii]
                #save normal, ros, and residence time
                #####################################
                fireScene_2D.normal_x[i,j]      = normal_width_ros_fire_front[index_ff[0][ii],index_ff[1][ii],0]
                fireScene_2D.normal_y[i,j]      = normal_width_ros_fire_front[index_ff[0][ii],index_ff[1][ii],1]
                fireScene_2D.ros[i,j]           = normal_width_ros_fire_front[index_ff[0][ii],index_ff[1][ii],3] 
                fireScene_2D.residenceTime[i,j] = residenceTime[i,j]
            
            if False:
                forPlot = np.copy(roi_ff_line_t) 
                indexPlot = np.where(roi_plotMask == 2)       # plot
                forPlot[indexPlot] = 1 
                index_ff = np.where(roi_ff_line_t_all >=1 )
                forPlot[index_ff] = 2                         # all ff
                index_ff = np.where(roi_ff_line_t  >= 1 )
                forPlot[index_ff] = 3                         # moving ff


                fig = plt.figure()
                ax = plt.subplot(111)
                ax.imshow(forPlot.T,interpolation='nearest',origin='lower',extent=(x_roi.min()-0.5*dx,x_roi.max()+0.5*dx,y_roi.min()-0.5*dy,y_roi.max()+0.5*dy))
              
                #if scale == 'small':
                #    plt.plot(2.5*np.exp(-((y-y[jc])**2)/6),y,c='w')
                #elif scale == 'large__':
                #    plt.plot(18.5*np.exp(-((y-y[jc])**2)/400),y,c='w')
                #elif scale == 'large':
                #    plt.plot(51.2*np.exp(-((y-y[jc])**2)/400),y,c='w')

                for [i,j] in zip(i_loc,j_loc):
                    #ros_here = [normal_width_ros_fire_front[i,j,0], \
                    #            normal_width_ros_fire_front[i,j,1]  ] 
                    ros_here = [normal_width_ros_fire_front[i,j,0] * normal_width_ros_fire_front[i,j,3], \
                                normal_width_ros_fire_front[i,j,1] * normal_width_ros_fire_front[i,j,3]  ] 
                    #print normal_width_ros_fire_front[i,j,3]
                    ax.quiver(x_roi[i],y_roi[j],ros_here[0],ros_here[1])

                #ax.quiver(x_roi.max()*.9,y_roi.max()*.9,u_ambient[0],u_ambient[1])    
                
                ax.set_title('ff and normal')
                ax.set_axis_off()
                #fig.savefig('ffNormal_{0:03d}.png'.format(int(round(time,-1))))
                plt.show()
                plt.close()

                pdb.set_trace()
        

        #end loop over cluster
        
        if fireScene_2D.front.max() == 0:
            time_line[i_time] = -999
            print('skip frame: no cluster left in the map after peremiter extract.')
            continue            
            #pdb.set_trace() 
        
        # save the fireScene
        np.save(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ), [[time],fireScene_2D])
        front_time_line[:,:,i_time] = fireScene_2D.front


        #update fire front flow map, ff_flow
        idx = np.where( (fireScene_2D.ros != 0) & (fireScene_2D.ros !=-999.) )
        if len(idx[0])>0:
            if (ff_flow.ros[idx]**2).sum() != len(idx[0])*999**2:
                pdb.set_trace()
            ff_flow.ros[idx] = fireScene_2D.ros[idx]
            ff_flow.normal_x[idx] = fireScene_2D.normal_x[idx]
            ff_flow.normal_y[idx] = fireScene_2D.normal_y[idx]
   
    #mask = plotMask != 2
    #plt.imshow(np.ma.masked_where(mask,ff_flow.ros).T,interpolation='nearest',origin='lower',extent=(grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy))
    #plt.quiver(np.ma.masked_where(mask,grid_e+.5*dx),np.ma.masked_where(mask,grid_n+.5*dy),
    #              np.ma.masked_where(mask,ff_flow.normal_x),np.ma.masked_where(mask,ff_flow.normal_y))
    #plt.show()
    #pdb.set_trace()

    mask = ff_flow.normal_x != -999.
    ff_flow.ros      = interpolate_and_blur(ff_flow.ros,      mask,    0, data_cte, method='nearest',  kernel=2)
    ff_flow.normal_x = interpolate_and_blur(ff_flow.normal_x, mask,    0, data_cte, method='nearest',  kernel=2)
    ff_flow.normal_y = interpolate_and_blur(ff_flow.normal_y, mask,    0, data_cte, method='nearest',  kernel=2)

    #keep normal with unity norm
    idx = np.where( (ff_flow.ros >0 ) & (plotMask == 2) )
    for [i,j] in zip(idx[0],idx[1]):
        norm_ = np.sqrt(ff_flow.normal_x[i,j]**2 + ff_flow.normal_y[i,j]**2)
        if norm_ == 0: 
            mask = plotMask != 2
            plt.quiver(np.ma.masked_where(mask,grid_e+.5*dx),np.ma.masked_where(mask,grid_n+.5*dy),
                  np.ma.masked_where(mask,ff_flow.normal_x),np.ma.masked_where(mask,ff_flow.normal_y),np.ma.masked_where(mask,ff_flow.ros),
                  units='x',scale=10)
            plt.scatter(grid_e[i,j]+.5*dx,grid_n[i,j]+.5*dy)
            plt.show()
            pdb.set_trace()
        ff_flow.normal_x[i,j] = old_div(ff_flow.normal_x[i,j], norm_)
        ff_flow.normal_y[i,j] = old_div(ff_flow.normal_y[i,j], norm_)

    #plt.imshow(np.ma.masked_where(data_cte.plotMask !=2., ff_flow.ros).T,origin='lower',interpolation='nearest')
    #plt.colorbar()
    #plt.show()

    print('end of diag')
    print(time_line)    
    #pdb.set_trace()

    #clean time line to keep only value with fire scene
    idx = np.where(time_line >= 0)
    time_line_copy = np.copy(time_line)
    time_line = np.zeros(len(idx[0]))
    time_line = time_line_copy[idx]

    np.save(out_dir_fireScene+'ff_flow',ff_flow)

    return time_line


######################################################
def func_star_FI(args__):
    """Function to split input arguments,    
    """
    res = get_fire_intensity(*args__) 
    return res


######################################################
def get_fire_intensity(cameraName,time, time_saved, T_arrivalTime, \
                       front_time_line,ff_flow, \
                       diag_res_cte,\
                       high_res_cte, high_res_time_frp,high_res_time_temp, \
                       dx,dy,dx_high_res,dy_high_res,frp_to_HRR_ratio, \
                       flag_parallel,flag_plot_,out_dir_fireScene):
   
    flag_plot = flag_plot_

    if not flag_parallel : 
        print('t = ', time)

    fireIntensity = np.zeros(diag_res_cte.shape)
    fireIntensity_mask = np.zeros(high_res_cte.shape)
    
    flame_depth = ff_flow.flameDepth

    idx_hr = np.abs( time - time_saved).argmin()

    front = front_time_line
    frp_hr = high_res_time_frp
    temp_hr = high_res_time_temp

    #load the fire scene
    time_, fireScene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) )    

    idx_pts_ff = np.where(front==1)
    #pts_ff = np.dstack( (diag_res_cte.grid_e[idx_pts_ff]+dx_high_res,diag_res_cte.grid_n[idx_pts_ff]+dy_high_res) )[0]
    pts_ff = np.dstack( (diag_res_cte.grid_e[idx_pts_ff],diag_res_cte.grid_n[idx_pts_ff]) )[0]
    pts_ff_index = list(zip(idx_pts_ff[0],idx_pts_ff[1]))
    nbre_pts = pts_ff.shape[0]

    if nbre_pts == 0 : 
        print(time)
        print(time_line[:5])
        pdb.set_trace()
    
    tree_neighbour    = scipy.spatial.cKDTree(pts_ff) # all point tree
    
    for i_nei,pt in enumerate(pts_ff):
    
        inds_pt = pts_ff_index[i_nei]

        
        ''' XX MERDE to add
        #drop point if there are not on moving ff
        if  diag_res_cte.arrivalTime[inds_pt] + diag_res_cte.residenceTime[inds_pt] < time:
            continue
        '''

        d, inds = tree_neighbour.query(pt, k = 3)

        ##
        ## need to change pt_around in utm, then do the conversion to high resolution grid
        ##

        #get the area covered by flame within the 2 neighbour points and compute FRP density
        pt_around_ff_flow = []          # with smooth normal
        pt_around_hr_idx_ff_flow = []
        pt_around_fireScene = []        # with not smooth normal
        pt_around_hr_idx_fireScene = []

        pt_around_normal = []
        for idx in inds:
            
            #if idx == i_nei: # skip central point
            #    continue
            
            #with ff_flow smooth normal
            #####################
            #select the point that have a temperature > T_arrivalTime: this is to correct for mis co registration when image are georeferenced.
            pts_on_ff = np.array(pts_ff[idx])
            #pdb.set_trace()
            idx_pts_on_ff_hr = np.where( (np.abs(high_res_cte.grid_e - pts_on_ff[0]) < old_div(dx_high_res,2)) & (np.abs(high_res_cte.grid_n - pts_on_ff[1]) < old_div(dy_high_res,2) )  )
            idx_pts_on_ff_hr00 = idx_pts_on_ff_hr
            idx_pts_on_ff_lr = np.where( (np.abs(diag_res_cte.grid_e - pts_on_ff[0]) < old_div(dx,2)         ) & (np.abs(diag_res_cte.grid_n - pts_on_ff[1]) < old_div(dy,2)          )  )
            idx_pts_on_ff_lr00 = idx_pts_on_ff_lr
            ii = 1
            dd_flame = np.sqrt(dx_high_res**2+dy_high_res**2)
            flag_flame_here = True
            while(temp_hr[idx_pts_on_ff_hr] < T_arrivalTime):
                pts_on_ff = pts_on_ff - ii * dd_flame * np.array([ff_flow.normal_x[idx_pts_on_ff_lr00],ff_flow.normal_y[idx_pts_on_ff_lr00]]).T[0]
                idx_pts_on_ff_hr = np.where( (np.abs(high_res_cte.grid_e - pts_on_ff[0]) < old_div(dx_high_res,2)) & (np.abs(high_res_cte.grid_n - pts_on_ff[1]) < old_div(dy_high_res,2) ) ) 
                if ii > 5:
                    flag_flame_here = False
                    break
                    pdb.set_trace()
                ii += 1
            if not flag_flame_here:
                pts_on_ff = np.array(pts_ff[idx])
                
            pt_around_ff_flow.append(pts_on_ff) # add point
            pt_around_hr_idx_ff_flow.append(np.where( (np.abs(high_res_cte.grid_e - pt_around_ff_flow[-1][0]) < old_div(dx_high_res,2)) & ( (np.abs(high_res_cte.grid_n - pt_around_ff_flow[-1][1]) < old_div(dy_high_res,2) ) ) )  )

            #and the one at the back of the flame
            pt_behind_ff = pts_on_ff
            idx_pts_behind_ff_hr = pt_around_hr_idx_ff_flow[-1]
            ii = 1
            while(temp_hr[idx_pts_behind_ff_hr] >= T_arrivalTime):
                if ii * dd_flame > flame_depth[idx_pts_on_ff_lr00][0]:
                    break
                pt_behind_ff = np.array(pts_on_ff) - ( ii * dd_flame ) * np.array([ff_flow.normal_x[idx_pts_on_ff_lr00],ff_flow.normal_y[idx_pts_on_ff_lr00]]).T[0]
                idx_pts_behind_ff_hr = np.where( (np.abs(high_res_cte.grid_e - pt_behind_ff[0]) < old_div(dx_high_res,2)) & (np.abs(high_res_cte.grid_n - pt_behind_ff[1]) < old_div(dy_high_res,2) ) )
                if ii > 10:
                    flag_flame_here = False
                    break
                    pdb.set_trace()
                ii += 1
            #print flame_depth[idx_pts_on_ff_lr00], idx_pts_behind_ff_hr
            #pdb.set_trace()
            
            pt_around_ff_flow.append(pt_behind_ff)
            pt_around_hr_idx_ff_flow.append(idx_pts_behind_ff_hr)
            
            pt_around_normal.append([pts_ff[idx], np.array([ff_flow.normal_x[pts_ff_index[idx]],ff_flow.normal_y[pts_ff_index[idx]]]),\
                                                  np.array([fireScene2D.normal_x[pts_ff_index[idx]],fireScene2D.normal_y[pts_ff_index[idx]]])]) 
            
    
        # polygon = [(x1,y1),(x2,y2),...] or [x1,y1,x2,y2,...]
        pt_around_hr_idx_ff_flow_ordered = [pt_around_hr_idx_ff_flow[0], pt_around_hr_idx_ff_flow[2], pt_around_hr_idx_ff_flow[3], \
                                            pt_around_hr_idx_ff_flow[1], pt_around_hr_idx_ff_flow[5],  pt_around_hr_idx_ff_flow[4] ] 
        polygon_ff_flow =[ tuple( pt ) for pt in np.dstack(np.hstack(np.array(pt_around_hr_idx_ff_flow_ordered)))[0]]
        img = Image.new('L', high_res_cte.grid_e.shape , 0)
        ImageDraw.Draw(img).polygon(polygon_ff_flow, 1, 1)
        mask_ff_flow = np.copy(img).T
        
        if False:
            ax = plt.subplot(211)
            ax.imshow(np.ma.masked_where(mask_ff_flow==0,high_res_cte.arrivalTime).T,origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                       interpolation='nearest',vmin=high_res_cte.arrivalTime.min(),vmax=high_res_cte.arrivalTime.max()) 
            ax.imshow(np.ma.masked_where(mask_ff_flow==1,high_res_cte.arrivalTime).T,origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                       interpolation='nearest',vmin=high_res_cte.arrivalTime.min(),vmax=high_res_cte.arrivalTime.max(),alpha=.3) 
            ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',\
                       extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy),interpolation='nearest',alpha=.3,cmap=cm.Greys_r) 

            for mm in pt_around_ff_flow:
                print(mm)
                ax.scatter(mm[0],mm[1],c='w',s=100)
            for [pt, normal_smooth, normal] in pt_around_normal:
                 ax.quiver(pt[0],pt[1],normal[0],normal[1],color='g')
                 ax.quiver(pt[0],pt[1],normal_smooth[0],normal_smooth[1],color='w')
            ax.scatter(pt_around_ff_flow[0][0],pt_around_ff_flow[0][1],c='r')
            
            plt.show()
            pdb.set_trace()


        #check which normal gives the highest FI
        idx_flame_area_ff_flow=np.where(mask_ff_flow != 0)
        if len(idx_flame_area_ff_flow[0]) > 0 : 
            fireIntensity_ff_flow_tmp = old_div((1./frp_to_HRR_ratio) * frp_hr[idx_flame_area_ff_flow].sum(), (len(idx_flame_area_ff_flow[0])*dx_high_res*dy_high_res)) * flame_depth[inds_pt]
        else:
            fireIntensity_ff_flow_tmp = -999

        if np.isnan(fireIntensity_ff_flow_tmp)  : 
            pdb.set_trace()

        if (fireIntensity_ff_flow_tmp == -999) : 
            continue

        #select the good normal
        #######################
        #print fireIntensity_ff_flow_tmp, fireIntensity_fireScene_tmp
        
        #if fireIntensity_ff_flow_tmp > fireIntensity_fireScene_tmp:
        time_in_flame_trail = high_res_cte.arrivalTime[idx_flame_area_ff_flow]
        #if (time_in_flame_trail.mean() > 2.*time) : #| (time_in_flame_trail.min() <= 0):
        #    #print i_nei, time, time_in_flame_trail.mean(), 'ff_flow: wrong side'
        #    #flag_plot = True
        #    continue
        fireIntensity[inds_pt] = fireIntensity_ff_flow_tmp
        fireIntensity_mask[idx_flame_area_ff_flow] = 1
        title_plot = 'ff flow'
        mask             = mask_ff_flow
        pt_around        = pt_around_ff_flow
        

        #if fireIntensity[inds_pt] == 0 : 
         #   flag_plot = True

        if flag_plot:
            ax = plt.subplot(211)
            ax.imshow(np.ma.masked_where(mask==0,high_res_cte.arrivalTime).T,origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                       interpolation='nearest',vmin=high_res_cte.arrivalTime.min(),vmax=high_res_cte.arrivalTime.max()) 
            ax.imshow(np.ma.masked_where(mask==1,high_res_cte.arrivalTime).T,origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                       interpolation='nearest',vmin=high_res_cte.arrivalTime.min(),vmax=high_res_cte.arrivalTime.max(),alpha=.3) 
            ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',\
                       extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy),interpolation='nearest',alpha=.3,cmap=cm.Greys_r) 

            for mm in pt_around:
                ax.scatter(mm[0],mm[1],c='w',s=100)
            for [pt, normal_smooth, normal] in pt_around_normal:
                 ax.quiver(pt[0],pt[1],normal[0],normal[1],color='g')
                 ax.quiver(pt[0],pt[1],normal_smooth[0],normal_smooth[1],color='w')
            ax.scatter(pt_around[0][0],pt_around[0][1],c='r')
            ax.set_title(title_plot+r', $FI = {:6.3f}$'.format(fireIntensity[inds_pt]))
            
            ax = plt.subplot(212)
            im  = ax.imshow(np.ma.masked_where(mask==0,temp_hr).T,origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                       interpolation='nearest',vmin=temp_hr.min(),vmax=temp_hr.max()) 
            plt.colorbar(im)
            ax.imshow(np.ma.masked_where(mask==1,temp_hr).T,origin='lower',\
                       extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res),\
                       interpolation='nearest',vmin=temp_hr.min(),vmax=temp_hr.max(),alpha=.3) 
            ax.imshow(np.ma.masked_where(fireScene2D.front==0,fireScene2D.front).T,origin='lower',\
                       extent=(diag_res_cte.grid_e.min(),diag_res_cte.grid_e.max()+dx,diag_res_cte.grid_n.min(),diag_res_cte.grid_n.max()+dy),interpolation='nearest',alpha=.3,cmap=cm.Greys_r) 


            
            plt.show()
            pdb.set_trace()
            flag_plot = flag_plot_
   
    idx = np.where(fireIntensity>0)
    if (not flag_parallel)  & (len(idx[0])>0):
        print(fireIntensity[idx].min(),  fireIntensity.max())

    return fireIntensity, fireIntensity_mask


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


######################################################################
def load_UV(time,shape,out_dir_fireScene,cameraName):
    
    U = np.zeros(shape) - 999
    V = np.zeros(shape) - 999

    #load fireScene at time t
    #--------------
    time_, fireScene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) ) 
    if time_ != time:
        pdb.set_trace()

    idx = np.where( fireScene2D.front == 1 )
    if len(idx[0]) > 0:
        tmp = np.zeros(len(idx[0])) -999
        
        if (U[idx]-tmp).sum() != 0: 
            pdb.set_trace()
        U[idx] = (fireScene2D.ros * fireScene2D.normal_x)[idx]
   
        if (V[idx]-tmp).sum() != 0: 
            pdb.set_trace()
        V[idx] = (fireScene2D.ros * fireScene2D.normal_y)[idx]

    return U, V, fireScene2D, idx


######################################################################
def compute_timeSeries(cameraName, time_line, data_in, time_saved, MIRname_saved, \
                       out_dir_fireScene,out_dir):


    grid_e      = data_in.grid_e
    grid_n      = data_in.grid_n 
    arrivalTime = data_in.arrivalTime

    dx = grid_e[1,0]-grid_e[0,0]
    dy = grid_n[0,1]-grid_n[0,0]
    
    #load frp time series 
    item = (0.,0.,0.,0.)
    timeSeries = np.array([item]*time_line.shape[0],dtype=np.dtype([('time',float),('frp',float),('frp_geo',float),('area',float)]))
    timeSeries = timeSeries.view(np.recarray)
    for i_time, time in enumerate(time_line):

        #load fireScene
        #--------------
        idx_MirFrame = np.abs(time_saved- time).argmin()
        geo_file_ = out_dir + '/mir_frp_temp_geo_' + MIRname_saved[idx_MirFrame] + '.npy'

        time_, frp_geo_obs, temp_geo_obs, frp_raw_obs, temp_raw_obs  = np.load(geo_file_)
        if time_ != time:
            pdb.set_trace()

        timeSeries.time[i_time] = time
        
        timeSeries.frp[i_time] = frp_raw_obs.sum() * 1.e-3 # MW
        timeSeries.frp_geo[i_time] = frp_geo_obs.sum() * 1.e-3 # MW
        
        idx = np.where( (temp_geo_obs>temp_geo_obs.min() ) & ( data_in.plotMask == 2) ) #MERDE XX assume fire mode for the camera only fire show up
        timeSeries.area[i_time] = len(idx[0]) * dx*dy

    np.save(out_dir_fireScene+'timeSeries',timeSeries)

    return timeSeries

######################################################################
def overlay_fireDiag_Visible(params_in, cameraName, timeSeries, frame_vis, diag_res_cte, high_res_cte, \
                             out_dir_anim, out_dir_fireScene, path_vis, flag='ros'):

    grid_e = diag_res_cte.grid_e
    grid_n = diag_res_cte.grid_n
    plotMask = diag_res_cte.plotMask
    time_line_ok = timeSeries.time
    #dt = np.diff(time_line_ok).min()

    dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]
    dx_high_res,dy_high_res = high_res_cte.grid_e[1,1]-high_res_cte.grid_e[0,0], high_res_cte.grid_n[1,1]-high_res_cte.grid_n[0,0]

    ff_flow = np.load(out_dir_fireScene+'ff_flow.npy')
    ff_flow = ff_flow.view(np.recarray)

    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 14.
    mpl.rcParams['xtick.labelsize'] = 18.
    mpl.rcParams['ytick.labelsize'] = 18.
    mpl.rcParams['figure.subplot.left'] = .0
    mpl.rcParams['figure.subplot.right'] = 1.0
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05   
    
    levels_Temp    = params_in['levels_Temp']
    ros_legend     = params_in['ros_legend']
    ros_color      = params_in['ros_color']
    extent          = (grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy)
    extent_high_res = (high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res)
    #print image
    i_frame = 0
    for i_time, time in enumerate(time_line_ok[:-1]):

        print(time, timeSeries.frp[i_time], end=' ') 
        dt = time_line_ok[i_time+1]-time_line_ok[i_time]

        idx_vis = np.abs( time - frame_vis.time_ignition).argmin()
        if ( abs(time - frame_vis.time_ignition[idx_vis]) < .5*dt) : # only print frame where the vis image is not too far apart
           
            #load fireScene
            #--------------
            time_, fireScene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) ) 
            if time_ != time:
                pdb.set_trace()

            #load visible
            #------------
            img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis])
            img_vis = img_vis[:,:,::-1] # inverse colorband
            # and inverse y axis
            for i in range(img_vis.shape[2]):
                img_vis[:,:,i] = img_vis[:,:,i][::-1]

            print(abs(time - frame_vis.time_ignition[idx_vis]), fireScene2D.ros.max())

            # create multiple layer image
            #---------------
            fig = plt.figure(figsize=(9,9))
            ax = plt.subplot(111)
            

            if flag == 'ros' : 
                #plot visible
                #ax.imshow(img_vis,origin='lower',extent=extent)
                ax.imshow(img_vis,interpolation='nearest',origin='lower', extent=extent_high_res) 

                #plot temperature
                #cbx = ax.contourf(grid_e,grid_n,np.ma.masked_where(fireScene2D.temp<=fireScene2D.temp.min(),fireScene2D.temp),levels_Temp,origin='lower',cmap=cm.coolwarm,alpha=.4, extent=extent)
                norm = colors.BoundaryNorm(levels_Temp, cm.coolwarm.N)
                cbx = ax.imshow(np.ma.masked_where(fireScene2D.temp<=fireScene2D.temp.min(),fireScene2D.temp).T,origin='lower',cmap=cm.coolwarm,alpha=.4, extent=extent,interpolation='nearest', norm=norm)
               
                #plot fire front
                ax.imshow(np.ma.masked_where(fireScene2D.front!=1,fireScene2D.front).T,origin='lower',extent=extent,cmap=cm.Greys,interpolation='nearest')
                #print fireScene2D.front.max(), fireScene2D.front.min()

                #plot ROS
                #mask = (fireScene2D.front!=1) | ((fireScene2D.ros * fireScene2D.normal_x)**2 + (fireScene2D.ros * fireScene2D.normal_y)**2 == 0) | (fireScene2D.ros<0)
                #U =  np.ma.masked_where(mask, fireScene2D.ros * fireScene2D.normal_x)
                #V =  np.ma.masked_where(mask, fireScene2D.ros * fireScene2D.normal_y)
                
                mask = (fireScene2D.front!=1) | (fireScene2D.ros<0)
                U =  np.ma.masked_where(mask, ff_flow.ros * ff_flow.normal_x)
                V =  np.ma.masked_where(mask, ff_flow.ros * ff_flow.normal_y)
                
                Q =ax.quiver(grid_e+old_div(dx,2),grid_n+old_div(dy,2),U,V,color=ros_color,units='x',scale=.1)
                qk = ax.quiverkey(Q, 0.1, 0.07, ros_legend, r'', labelpos='W',
                        fontproperties={'weight': 'bold'})
                fig.text(0.14, 0.06,r'${:3.2f}~m/s$'.format(ros_legend),color='w',size='18')
                
                #colorbar
                cbaxes = fig.add_axes([0.3, 0.06, 0.4, 0.03])
                cbar = fig.colorbar(cbx,ticks=levels_Temp,orientation='horizontal',cax = cbaxes)
                cbar.ax.set_xticklabels([str(tick) for tick in levels_Temp],color='w')
                fig.text(.73, .06,'T (K)',color='w',size='18')
           
            elif flag == 'fd':
                #plot visible
                #ax.imshow(img_vis,origin='lower',extent=extent)
                ax.imshow(img_vis,interpolation='nearest',origin='lower', extent=extent_high_res) 
                #cbx = ax.imshow(np.ma.masked_where(plotMask!=2, fireScene2D.frp).T,origin='lower', extent=extent)
           
                #plot flame depth on fire front
                bounds = np.linspace(ff_flow.flameDepth.min(),ff_flow.flameDepth.max(),6)
                bounds_ticks = ['{:3.1f}'.format(fd) for fd in bounds]
                norm = colors.BoundaryNorm(bounds, cm.Greys_r.N)

                im = ax.imshow(np.ma.masked_where(fireScene2D.front!=1,ff_flow.flameDepth).T,origin='lower',extent=extent,interpolation='nearest',\
                                                  norm=norm ,alpha=.5                                                             )
                #                                  norm=norm ,cmap=cm.Greys_r,alpha=.9                                                             )
                #colorbar
                cbaxes = fig.add_axes([0.3, 0.06, 0.4, 0.03])
                cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes, norm=norm, boundaries=bounds)
                cbar.ax.set_xticklabels(bounds_ticks,color='w')
                fig.text(.73, .07,'flame depth (m)',color='w',size='18')
                
                #ros
                mask = (fireScene2D.front!=1) | (fireScene2D.ros<0)
                U =  np.ma.masked_where(mask, ff_flow.ros * ff_flow.normal_x)
                V =  np.ma.masked_where(mask, ff_flow.ros * ff_flow.normal_y)
                
                Q =ax.quiver(grid_e+old_div(dx,2),grid_n+old_div(dy,2),U,V,color='k',units='x',scale=.1)
                qk = ax.quiverkey(Q, 0.1, 0.07, 2, r'', labelpos='W',
                        fontproperties={'weight': 'bold'})
                fig.text(0.15, 0.06,r'$2~m/s$',color='k',size='18')
                
            elif flag == 'fi':
                #plot visible
                #ax.imshow(img_vis,origin='lower',extent=extent)
                ax.imshow(img_vis,interpolation='nearest',origin='lower', extent=extent_high_res) 
                
                bounds = np.linspace(ff_flow.fi.min(),ff_flow.fi.max(),6)
                bounds_ticks = ['{:3.1f}'.format(fd) for fd in bounds]
                norm = colors.BoundaryNorm(bounds, cm.jet.N)

                im = ax.imshow(np.ma.masked_where(fireScene2D.front!=1,ff_flow.fi).T,origin='lower',extent=extent,interpolation='nearest',\
                                                  norm=norm, cmap=cm.jet, alpha=.5)
                #colorbar
                cbaxes = fig.add_axes([0.3, 0.06, 0.4, 0.03])
                cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes, norm=norm, boundaries=bounds)
                cbar.ax.set_xticklabels(bounds_ticks,color='w')
                fig.text(.73, .07,'FI (kW/m)',color='w',size='18')
            
            else: 
                pdb.set_trace()

            ax.set_axis_off()
                
            #add compass
            north_indicator =  np.array(Image.open('../data_static/compass_invertedColor.png'))
            im = OffsetImage(north_indicator, zoom=.2)
            nn = grid_e.shape[0]
            ab = AnnotationBbox(im, [grid_e[int(.08*nn),int(.9*nn)],grid_n[int(.08*nn),int(.9*nn)]], xycoords='data', frameon=False)
            ax.add_artist(ab)

            #add time
            fig.text(.04, .76,'t = {:.2f} s'.format(time),color='w',size='14')

            #add time series of FRP and area
            bx = fig.add_axes([0.22, 0.76, 0.7, 0.2])
            bx.plot(time_line_ok,old_div(timeSeries.frp,timeSeries.area),c='w')
            bx.set_ylabel(r'$\rho_{FRP} (kW/m^2)$')
            bx.set_yscale('log')
            bx.xaxis.set_label_position('top') 
            bx.xaxis.set_ticks_position('top') # the rest is the same
            
            cx = bx.twinx()
            cx.plot(time_line_ok,timeSeries.area*1.e-4,c='w',linestyle='--')
            cx.set_ylabel(r'$- -$area ($>470~K$) ($ha$)')
           
            cx.axvline(x=time,color='w',linestyle=':')
           
            bx.spines['bottom'].set_color('w')
            bx.spines['top'].set_color('w')
            bx.spines['left'].set_color('w')
            bx.spines['right'].set_color('w')
            bx.xaxis.label.set_color('w')
            bx.yaxis.label.set_color('w')
            bx.tick_params(axis='x', colors='w')
            bx.tick_params(axis='y', colors='w')
            bx.patch.set_visible(False)
            
            cx.spines['bottom'].set_color('w')
            cx.spines['top'].set_color('w')
            cx.spines['left'].set_color('w')
            cx.spines['right'].set_color('w')
            cx.xaxis.label.set_color('w')
            cx.yaxis.label.set_color('w')
            cx.tick_params(axis='x', colors='w')
            cx.tick_params(axis='y', colors='w')
            cx.patch.set_visible(False)

            #plt.show()
            #pdb.set_trace()

            #save
            fig.savefig(out_dir_anim+'mirVis_geo_{:s}_{:06d}.png'.format(flag,i_frame))
            plt.close(fig)

            i_frame += 1

        else: 
            print('')
            
    create_animation(out_dir_anim,cameraName,suffix='mirVis_geo_'+flag ,extension='.png')


#######################################################################
def defineGrid(e,n,box_size=50.,res = 1.):
    #get the resolution 
    dxy = res           # in meters
    boxSize = box_size  # in meters
    #border
    max_e = e + boxSize*.5
    min_e = e - boxSize*.5
    max_n = n + boxSize*.5
    min_n = n - boxSize*.5

    acceptable_number = np.arange(1000) * 16.

    nx =  int( round( old_div((max_e - min_e),dxy)) //2 * 2 ) 
    ny =  int( round( old_div((max_n - min_n),dxy)) //2 * 2 ) 
   
    nx = acceptable_number[np.abs(acceptable_number-nx).argmin()]
    ny = acceptable_number[np.abs(acceptable_number-ny).argmin()]

    #reajust resolution to conserve the box size as define
    dxy = old_div(boxSize,(nx))

    grid_e = np.arange(nx)*dxy + min_e 
    grid_n = np.arange(ny)*dxy + min_n
    
    xv, yv = np.meshgrid(grid_e, grid_n)

    return dxy, xv.T, yv.T


######################################################
def get_resolution_from_camera_location(cameraLocation,cf_gps_utm,cameraLens,cameraDimension):
    
    center3D = np.average(cf_gps_utm,axis=1)
    nx, ny = cameraDimension

    if len(cameraLocation) == 1:
        loc = np.array([cameraLocation.x,cameraLocation.y,cameraLocation.z])
        distance    = np.sqrt( ((loc-center3D)**2).sum())
        pixel_ground_size = 1./(.5*nx) * distance * np.tan(.5* cameraLens * 3.14/180.) 
        return round(pixel_ground_size,2)
    
    else: # get the closest point
        distance = np.zeros(len(cameraLocation))
        for ii_loc in range(len(cameraLocation)):
            loc = np.array([cameraLocation.x[ii_loc],cameraLocation.y[ii_loc],cameraLocation.z[ii_loc]])
            distance[ii_loc] = np.sqrt( ((loc-center3D)**2).sum())
        
        distance_min = distance.min()
        pixel_ground_size = 1./nx * distance_min * np.tan(.5* cameraLens * 3.14/180.) 
        return round(pixel_ground_size,2)
        

######################################################
def create_grid(flag_cf_format, resolution, domain_size, contour_file, cf_gps_utm, cameraLocation, cameraLens, cameraDimension, \
                conv_ll2utm, conv_utm2ll, root_postproc, fireName, contour_extra_file='None'):
        
    if (domain_size == 'na'):
        print('need input of domain size')
        print('terminate here')
        print('--------------')
        # use center location
        sys.exit()
  
    if flag_cf_format.split('_')[0] == 'shapeFile':
        
        if (resolution == 'na' ) :
            resolution = get_resolution_from_camera_location(cameraLocation,cf_gps_utm,cameraLens,cameraDimension) 

        #define grid
        center = cf_gps_utm.mean(axis=1)[0:2]
        resolution, grid_e, grid_n = defineGrid(center[0],center[1],box_size=domain_size,res = resolution)
        
        #load shape file
        ctr = shapefile.Reader(contour_file)
        fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
        idx_name = np.where(fields_name == 'Comment')[0] - 1

        records = ctr.shapeRecords() #will store the geometry separately

        plotmask = np.zeros(grid_e.shape) 
        for i, record in enumerate(records):
            pts        = record.shape.points #will show you the points of the polygon
            attributes = record.record       #will show you the attributes
           
            if 'in' in  attributes[idx_name]:
                fill_val = 2
            else:
                fill_val =1

            pts_utm = []
            for ii, pt in enumerate(pts):
                pts_utm.append(list(conv_ll2utm.TransformPoint(*pt)[:2]))

            # polygon = [(x1,y1),(x2,y2),...] or [x1,y1,x2,y2,...]
            width, height = plotmask.shape
            polygon =[ tuple( np.array(np.round(old_div((np.array(pt)-np.array(center)),resolution),0) + .5*np.array([width, height]),dtype=np.int) ) for pt in pts_utm ]

            img = Image.new('L', (width, height), 0)
            ImageDraw.Draw(img).polygon(polygon, outline=i+1, fill=i+1)
            mask = np.array(img)

            idx=np.where(mask != 0)
            plotmask[idx] = fill_val

        if contour_extra_file is not None:
            
            polygon = []

            #load shape file
            ctr = shapefile.Reader(contour_extra_file)
            fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
            idx_name = np.where(fields_name == 'Comment')[0] - 1

            records = ctr.shapeRecords() #will store the geometry separately

            for i, record in enumerate(records):
                pts        = record.shape.points #will show you the points of the polygon
                attributes = record.record       #will show you the attributes
               
                pts_utm = []
                for ii, pt in enumerate(pts):
                    pts_utm.append(list(conv_ll2utm.TransformPoint(*pt)[:2]))
        
                # polygon = [(x1,y1),(x2,y2),...] or [x1,y1,x2,y2,...]
                width, height = plotmask.shape
                polygon_ =[ tuple( np.array(np.round(old_div((np.array(pt)-np.array(center)),resolution),0) + .5*np.array([width, height]),dtype=np.int) ) for pt in pts_utm ]

                [polygon.append(polygon_[i]) for i in range(len(polygon_))]

            img = Image.new('L', (width, height), 0)
            ImageDraw.Draw(img).polygon(polygon, outline=i+1, fill=i+1)
            mask = np.array(img)

            idx=np.where((mask != 0) & (plotmask==0))
            plotmask[idx] = 1

        plotmask = plotmask.T

    elif flag_cf_format.split('_')[0] == 'textFile':
        
        if (resolution == 'na' ) :
            resolution = get_resolution_from_camera_location(cameraLocation,cf_gps_utm,cameraLens,cameraDimension) 

        #define the grid
        center = cf_gps_utm.mean(axis=1)[0:2]
        resolution, grid_e, grid_n = defineGrid(center[0],center[1], box_size = domain_size, res = resolution)
        
        #and the contour of the plot
        flag_textFormat  = flag_cf_format.split('_')[1]
        f = open(contour_file,'r')
        lines = f.readlines()
        pts_utm3D = np.zeros([3,len(lines)-1])
        f.close()
        for i_line, line in enumerate(lines[1:]):
            pts_utm3D[:,i_line] = line.rstrip().split(' ')[0:3] 

            if flag_textFormat == 'latlong':
                pts_utm3D[:,i_line] = (conv_ll2utm.TransformPoint(*pts_utm3D[:,i_line]) )

        center   = [pts_utm3D[0,:].mean(), pts_utm3D[1,:].mean()]

        plotmask = np.zeros(grid_e.shape) 
        # polygon = [(x1,y1),(x2,y2),...] or [x1,y1,x2,y2,...]
        width, height = plotmask.shape
        pts_utm_list = []
        for ii in range(pts_utm3D.shape[1]):
            pts_utm_list.append((pts_utm3D[:,ii]).tolist())
        #polygon =[ tuple( np.array(np.round((np.array(pt[:2])-np.array(center))/resolution,0) + .5*np.array([width, height]),dtype=np.int) ) for pt in pts_utm_list ]
    
        polygon = []
        for pt in pts_utm_list:
            idx = np.where( (np.abs(grid_e - pt[0])<.5*resolution) & (np.abs(grid_n - pt[1])<.5*resolution) )
            if len(idx[0]) != 1:
                pdb.set_trace()
            polygon.append((idx[0][0],idx[1][0]))

        img = Image.new('L', (width, height), 0)
        ImageDraw.Draw(img).polygon(polygon, outline=1, fill=2)
        mask = np.array(img)

        idx=np.where(mask != 0)
        plotmask[idx] = mask[idx]
        
        plt.imshow(plotmask,origin='lower',interpolation='nearest')
        colors = ['w','k','r','g']
        [plt.scatter(pt[0],pt[1],color=colors[i_pt],s=60) for i_pt, pt in enumerate(polygon)]
        plt.show()
        pdb.set_trace()

        plotmask = plotmask.T

        plt.imshow(plotmask.T,origin='lower',interpolation='nearest',extent=(grid_e.min()-0.5*resolution,grid_e.max()+.5*resolution,grid_n.min()-.5*resolution,grid_n.max()+.5*resolution))
        [plt.scatter(grid_e[pt[0],pt[1]],grid_n[pt[0],pt[1]] ,color=colors[i_pt],s=60) for i_pt, pt in enumerate(polygon)]
        [plt.scatter(pt[0],pt[1] ,color=colors[i_pt],s=60) for i_pt, pt in enumerate(pts_utm_list)]
        plt.show()
        pdb.set_trace()

    else: 
        pdb.set_trace()
    
    np.save(root_postproc + 'plotMask_'+fireName,[grid_e, grid_n,plotmask])

    return grid_e, grid_n,plotmask


######################################################
def func_star_residenceTime(args__):
    """Function to split input arguments,    
    """
    res = get_residenceTime(*args__) 
    return res


######################################################
def extract_residence_arrival_time(time_saved, diag_res_cte, diag_res_time, root_postproc, dir_MIR, cameraName, T_residTime_max, T_residTime_min, T_arrivalTime,\
                                   flag_parallel=False):

    grid_e = diag_res_cte.grid_e
    plotMask =diag_res_cte.plotMask
    temp_saved = diag_res_time.temp_saved
    

    residenceTime = np.zeros(grid_e.shape)
    arrivalTime   = np.zeros(grid_e.shape)
 
    print('    arrival ...', end=' ')
    #compute arrival time.
    #######################   
    for i_time, time_ in enumerate(time_saved):
        if time_ < 0: 
            continue
        idx = np.where( (arrivalTime == 0) & (temp_saved[:,:,i_time] > T_arrivalTime) & (diag_res_cte.plotMask == 2)  )
        arrivalTime[idx] = time_
    idx_unburnt = np.where( (arrivalTime==0) & ((diag_res_cte.plotMask == 2)) )
    arrivalTime[idx_unburnt] = arrivalTime.max()+1
    print('done')

    print('   residence ...', end=' ')
    #compute residence time
    #######################
    #clean time series
    idx_time = np.where(time_saved >= 0)
    x_all = time_saved[idx_time]
    idx_plot = np.where(plotMask > 0)
    ii = 0; ii_len = len(idx_plot[0])

    args_here = []
    indices_pool = []
    for i,j in zip(idx_plot[0],idx_plot[1]):
        y = temp_saved[i,j,:] # T series
        y = y[idx_time] # clean time 
        x = x_all
        if y.min() < 300:
            pdb.set_trace()

        #idx = np.where(y==0) # clean time before fire arrived
        #y[idx] = T_threshold

        if (len(y) < 10)  : 
            continue 
        if (y.max() < 520):
            continue

        T_residTime = min([T_residTime_max,max([.8*y.max(),T_residTime_min])])

        indices_pool.append([i,j])
        args_here.append([x,y,T_residTime,T_arrivalTime])

    #flag_parallel = True
    if flag_parallel: 
   
        # set up a pool to run the parallel processing
        cpus = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cpus)

        # then the map method of pool actually does the parallelisation  
        results = pool.map(func_star_residenceTime, args_here)
        pool.close()
        pool.join()
        for k, [i,j] in enumerate(indices_pool):
            residenceTime[i,j] = results[k][0]
            #arrivalTime[i,j]   = results[k][1]
    
    else:
        k_len = len(indices_pool)
        for k, [i,j] in enumerate(indices_pool):
           
            #if (i != 217) | (j != 260):    
            if i<40 :
                continue
            print('... {:d}/{:d} ({:3.1f}%)\r'.format(k,k_len,old_div(100.*k,k_len)), end=' ')
            sys.stdout.flush()
                
            #residenceTime[i,j], arrivalTime[i,j], res = get_residenceTime(*args_here[k])
            residenceTime[i,j], tmp, res = get_residenceTime(*args_here[k])
            
            if (residenceTime[i,j] > 50):
                x_plot = np.arange(args_here[k][0].min(),args_here[k][0].max(),.1)
                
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
                mpl.rcParams['figure.subplot.bottom'] = .1
                mpl.rcParams['figure.subplot.hspace'] = 0.1
                mpl.rcParams['figure.subplot.wspace'] = 0.2


                fig = plt.figure(figsize=(14,6))
                ax = plt.subplot(121)
                im = ax.imshow(arrivalTime.T,origin='lower',interpolation='nearest')
                divider = make_axes_locatable(ax)
                cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
                cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal')
                cbar.set_label(r'$T_{a}$ (s)',labelpad=10)

                ax.set_title(r'Arrival Time $T_{a}$ (s)')
                ax.scatter(i,j,c='w',s=100)
                idx = np.where(diag_res_cte.plotMask==2)
                ax.set_xlim(idx[0].min()-3,idx[0].max()+3)
                ax.set_ylim(idx[1].min()-3,idx[1].max()+3)
                ax.axes.set_aspect('equal')
                ax.set_axis_off()

                ax = plt.subplot(122)
                ax.scatter(args_here[k][0],args_here[k][1],c='k',label='$T_{pixel}$')
                ax.plot(x_plot, lamda_fct__(x_plot,res,args_here[k][1].min()),c='r',label='$T_{pixel}$ modelled')
                ax.axhline(y=args_here[k][2], c='k',linestyle='--',label=r'$T_{resi}$ threshold')
                ax.axhline(y=T_arrivalTime, c='k',linestyle=':',label=r'$T_{a}$ threshold')

                ax.set_xlabel('time (s)')
                ax.set_xlim(0,x_plot.max())
                ax.set_ylabel(r'T_{pixel} (K)')
                
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False)

                #fig.savefig('/home/paugam/Desktop/residenceTime_example_rose172.png')
                #plt.close(fig)
                #print 'stop here'
                #sys.exit()

                plt.show()
                pdb.set_trace()

    #plt.imshow(np.ma.masked_where(residenceTime<=0, residenceTime).T,origin='lower',interpolation='nearest')
    #plt.imshow(np.ma.masked_where(plotMask!=2     ,residenceTime).T,origin='lower',interpolation='nearest')
    #plt.show()

    mask = residenceTime > 0
    residenceTime = interpolate_and_blur(residenceTime, mask, 0, diag_res_cte, method='nearest', kernel=2)

    #plt.imshow(np.ma.masked_where(residenceTime_all_blur <=0., residenceTime_all_blur).T,origin='lower',interpolation='nearest')
    #plt.colorbar()
    #plt.show()

    np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_residenceTime',[residenceTime,arrivalTime])
    print('done')

    return residenceTime, arrivalTime


########################################################
def gauss_kern(size, sizey=None):
    """ Returns a normalized 2D gauss kernel array for convolutions """
    size = int(size)
    if not sizey:
        sizey = size
    else:
        sizey = int(sizey)
    x, y = np.mgrid[-size:size+1, -sizey:sizey+1]
    g = np.exp(-(x**2/float(size) + y**2/float(sizey)))
    return old_div(g, g.sum())


#########################################################
def blur_image(im, n, ny=None) :
    """ blurs the image by convolving with a gaussian kernel of typical
        size n. The optional keyword argument ny allows for a different
        size in the y direction.
    """
    g = gauss_kern(n, sizey=ny)
    improc = signal.convolve(im, g, mode='valid')
    return(improc)


###########################################################
def interpolate_and_blur(data, mask, fill_val, diag_res_cte, method='nearest', kernel=3):
    
    out = np.zeros(data.shape) + fill_val

    #interpolated
    
    # data in plot
    idx = np.where(mask)
    coord_pts_in = np.vstack((diag_res_cte.grid_e[idx], diag_res_cte.grid_n[idx])).T
    data_in   = data[idx]

    #outside plot
    idx =  np.where(diag_res_cte.plotMask != 2)
    coord_pts_out = np.vstack((diag_res_cte.grid_e[idx], diag_res_cte.grid_n[idx])).T    
    data_out = np.zeros(coord_pts_out.shape[0]) + fill_val

    #concatenate array
    coord_pts_conc = np.concatenate((coord_pts_in, coord_pts_out), axis=0)
    data_conc      = np.concatenate((data_in,data_out))
        
    data_all = interpolate.griddata(coord_pts_conc , data_conc, (diag_res_cte.grid_e, diag_res_cte.grid_n), \
                                             fill_value=fill_val, method=method)
    #blur with a kernel of 3 pixel on the plot only
    idx = np.where(diag_res_cte.plotMask ==2)
    i_s = idx[0].min(); i_e = idx[0].max()+1
    j_s = idx[1].min(); j_e = idx[1].max()+1
    data_plot = np.array(data_all[i_s:i_e,j_s:j_e])
    data_plot_out = np.copy(data_plot)
    
    data_plot_out = ndimage.gaussian_filter(data_plot, sigma=(kernel, kernel), order=0)
    out[i_s:i_e,j_s:j_e] = data_plot_out

    idx = np.where(diag_res_cte.plotMask !=2)
    out[idx] = fill_val
    
    return out


###########################################################
def get_center_Coord_ll(flag_cf_format, contour_file):
    
    if flag_cf_format.split('_')[0] == 'shapeFile':
        
        #load shape file
        ctr = shapefile.Reader(contour_file)
        records = ctr.shapeRecords() #will store the geometry separately
        #read a firest time just to get 1 point 
        #to use in the conversion to CTM for the zone
        ###########################
        for record in records:
            pts        = record.shape.points #will show you the points of the polygon
            attributes = record.record       #will show you the attributes
            #print attributes[0]
        center = np.array(pts).mean(axis=0)
        
    elif flag_cf_format.split('_')[0] == 'textFile':
        
        flag_textFormat  = flag_cf_format.split('_')[1]
        f = open(contour_file,'r')
        lines = f.readlines()
        f.close()
        for i_line, line in enumerate(lines[1:]):
            pts[:,i_line] = line.rstrip().split(' ')[0:2] # conversion to float

        center   = [pts[0,:].mean(), pts[1,:].mean()]

    return center


#######################################################
def load_raw_rad_bt(MIRname_filename_lut,mat_file_,MIRname_,filter_on,filter_first_last_frame,flag=None):
    #plot raw image
    ################
    
    res = io.loadmat(mat_file_)
    img = res[MIRname_filename_lut.old[np.where(MIRname_filename_lut.new == MIRname_)][0]][::-1].T
    #transform img in radiance
    nx,ny = img.shape[:2]
    rad_raw = planck_radiance(np.array([3.9]*(nx*ny)),img.flatten()).reshape(nx,ny)
    rad_min_detected = rad_raw.min()
    filter_here_on = False
    #apply filter if on:
    if filter_on:
        filter_transmission = .3
        if filter_first_last_frame[0] == 'all': # for all frame
            rad_raw = old_div(rad_raw, filter_transmission)
            filter_here_on = True
        else: 
            if (MIR_number >= filter_first_last_frame[0]) & (MIR_number <= filter_first_last_frame[1]):
                rad_raw = old_div(rad_raw, filter_transmission)
                filter_here_on = True
    
    temp_raw = planck_temperature(np.array([3.9]*(nx*ny)),rad_raw.flatten()).reshape(nx,ny)

    if flag is None:
        return rad_raw, temp_raw
    elif flag == 'return_min_radiance_filter_status':
        return rad_raw, temp_raw, rad_min_detected, filter_here_on


###########################################################
def create_mir_animation(time_saved,MIRname_filename_lut,MIRname_saved,mat_file,high_res_time,high_res_cte,cf_gps_utm,camera,filter_on,filter_first_last_frame,fire_durationTime,cameraName,out_dir):
   
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.size'] = 20.
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 20.
    mpl.rcParams['xtick.labelsize'] = 20.
    mpl.rcParams['ytick.labelsize'] = 20.
    mpl.rcParams['figure.subplot.left'] = .0
    mpl.rcParams['figure.subplot.right'] = 1.0
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05  

    grid_e = high_res_cte.grid_e
    grid_n = high_res_cte.grid_n
    plotMask = high_res_cte.plotMask
    
    dx = grid_e[1,0]-grid_e[0,0]
    dy = grid_n[0,1]-grid_n[0,0]

    letter_mir_name = '?'
    idx = np.where(MIRname_saved != 'mm')[0]
    i = 0
    for i_cc, cc in enumerate(MIRname_saved[idx[0]]):
        if cc.isdigit():
            break
    letter_mir_name = MIRname_saved[idx[0]][i_cc-1]

    #create image
    #############
    i_first = True
    vmax = high_res_time.temp_saved.max()
    vmin = np.ma.masked_where(high_res_time.temp_saved<0,high_res_time.temp_saved).min()
    for i_time, time in enumerate(time_saved):
        if time < 0: 
            continue

        print('t={:4.1f} ({:3.1f}%)\r'.format(time,old_div(100.*i_time,len(time_saved))), end=' ')
        sys.stdout.flush()

        temp = high_res_time.temp_saved[:,:,i_time]
        MIR_number = int(MIRname_saved[i_time].split(letter_mir_name)[1])
        
        #open image 
        fig=plt.figure(figsize=(15,15))    
        extent=(grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy)
            
        ax = plt.subplot(111)
        #plot contour
        ax.contour(grid_e+dx,grid_n+dy,plotMask,[0,1,2],colors='k')
            
        #plot previous temperature
        if not i_first :
            im = ax.imshow(np.ma.masked_where(temp_previous<temp_previous.min()+5,temp_previous).T,origin='lower',interpolation='nearest',extent=extent,\
                           vmin=vmin,vmax=vmax)
            temp_previous = np.copy(temp)
        else: 
            im = ax.imshow(np.ma.masked_where(temp<=temp.min()+5,temp).T,origin='lower',interpolation='nearest',extent=extent,vmin=vmin,vmax=vmax)
            temp_previous = np.copy(temp)
        
        #plot new temperature
        ax.contour(grid_e+dx,grid_n+dy,temp,np.linspace(np.ma.masked_where(temp<=temp.min()+5,temp).min(),temp.max(),num=3),linewidths=2,colors='r')
        #plot cf location
        for pt in np.dstack((cf_gps_utm[0,:],cf_gps_utm[1,:]))[0]:
            ax.scatter(pt[0],pt[1],s=100,facecolors='none')
        
        #axis
        #ax.axes.get_xaxis().set_visible(False)
        #ax.axes.get_yaxis().set_visible(False)
        ax.set_axis_off()
        
        #colorbar
        cbaxes = fig.add_axes([0.05, 0.9, 0.5, 0.03])
        cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
        fig.text(.58, .91,'T (K)',color='k',size='18')


        #plot raw image
        ################
        rad_raw, temp_raw = load_raw_rad_bt(MIRname_filename_lut,mat_file[i_time],MIRname_saved[i_time],filter_on,filter_first_last_frame)
        '''
        #transform img in radiance
        nx,ny = img.shape[:2]
        img = planck_radiance(np.array([3.9]*(nx*ny)),img.flatten()).reshape(nx,ny)
        #apply filter if on:
        if filter_on:
            filter_transmission = .3
            if filter_first_last_frame[0] == 'all': # for all frame
                img = img / filter_transmission
            else: 
                if (MIR_number >= filter_first_last_frame[0]) & (MIR_number <= filter_first_last_frame[1]):
                    img = img / filter_transmission
        temp_raw = planck_temperature(np.array([3.9]*(nx*ny)),img.flatten()).reshape(nx,ny)
        '''
        bx = fig.add_axes([0.7, 0.78, 0.3, 0.3*2./3])
        im2 = bx.imshow(np.ma.masked_where(temp_raw<temp_raw.min()+5,temp_raw).T,origin='lower',vmin=vmin,vmax=vmax)
        bx.axes.get_xaxis().set_visible(False)
        bx.axes.get_yaxis().set_visible(False)
        
        #plot location of the helicopter
        ###############################
        if not i_first:
            idx = np.abs(camera.time - time_previous).argmin()
            ax.scatter(camera.x[idx],camera.y[idx],c='k',s=120) #previous frame
        
        idx = np.abs(camera.time - time).argmin()
        ax.scatter(camera.x[idx],camera.y[idx],c='r',s=120) #frame in red in the geo image

        idx_cam = np.where( (camera.time > 0) & (camera.time < fire_durationTime))
        ax.plot(camera.x[idx_cam],camera.y[idx_cam],'k-')

        #plot distance and view angle
        #############################
        cameraLocation = np.array([camera.x,camera.y,camera.z])
        distance_2center = np.zeros(cameraLocation.shape[1])
        for i in range(distance_2center.shape[0]):
            distance_2center[i] = np.sqrt( ( (cameraLocation[:,i] - cf_gps_utm.mean(axis=1))**2).sum() )
        view_angle = np.arccos(old_div((camera.z-cf_gps_utm.mean(axis=1)[2]),distance_2center)) * 180./np.pi
        cx = fig.add_axes([0.57, 0.07, 0.35, 0.2])
        cx.plot(camera.time[idx_cam],distance_2center[idx_cam],'k-',linewidth=2.)
        cx.set_xlabel('time (s)')
        cx.set_ylabel('distance (m)')
        ex = cx.twinx()
        ex.plot(camera.time[idx_cam],view_angle[idx_cam],'k--',linewidth=2.)
        ex.set_ylabel(r'$--$ view angle ($^{o}$)')
        ex.axvline(x=time,color='k',linestyle=':',linewidth=2.)

        #and write time
        fig.text(0.01, 0.97,r't={:4.1f}s'.format(time))


        fig.savefig(out_dir + 'mir_geo_{:06d}.png'.format(MIR_number))
        plt.close(fig)
        
        time_previous = time
        if i_first:
            i_first = False

    #create animation
    #################      
    create_animation(out_dir,cameraName,suffix='mir_geo',extension='.png')

    return 0

######################################################
def func_star_flame_depth2(args__):
    """Function to split input arguments,    
    """
    res = get_flame_depth2(*args__) 
    return res


##############################################################
def get_flame_depth2(time, frame_vis, path_vis, high_res_cte, normal_x, normal_y, dx_high_res, dy_high_res):

    flame_depth = np.zeros(high_res_cte.shape)

    #print time
    idx_vis = np.abs(time - frame_vis.time_ignition).argmin()
    img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis])#[:,:,0] [::-1].T
    for k in range(img_vis.shape[2]):
        img_vis[:,:,k] = img_vis[:,:,k][::-1].T

    gray = cv2.cvtColor(img_vis,cv2.COLOR_BGR2GRAY)

    #plt.imshow(gray.T,origin='lower',cmap=cm.Greys_r)

    #extract perimeter of each cluster
    flame_mask = np.zeros(high_res_cte.shape)
    idx = np.where( (gray > 165) & (high_res_cte.plotMask==2) )
    if len(idx[0]) == 0:
        return [[],[]], flame_depth,flame_depth
    flame_mask[idx] = 1.
    #plt.imshow(np.ma.masked_where(flame_mask==0,flame_mask).T,origin='lower')
    #plt.show()


    flame_perimeter_tag_pt, flame_perimeter_tag_ct,flame_perimeter_  = get_perimeter(flame_mask, high_res_cte.plotMask,contour_nbre_pixel_threshold=5,\
                                                                                     flag_remove_peninsula=False,\
                                                                                     flag_return_mask=True,\
                                                                                     flag_fillUp=True)

    idx_pts_ff = np.where(flame_perimeter_tag_pt>0)
    
    if len(idx_pts_ff[0]) ==0:
        return [[],[]], flame_depth,flame_depth

    pts_ff = np.dstack( (high_res_cte.grid_e[idx_pts_ff],high_res_cte.grid_n[idx_pts_ff]) )[0]
    pts_ff_index = list(zip(idx_pts_ff[0],idx_pts_ff[1]))
    nbre_pts = pts_ff.shape[0]
    tmp = np.zeros(high_res_cte.shape)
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
        
        if flame_depth_ > 0 : 
            tmp[pts_ff_index[i_nei]] = 1

        flame_depth[pts_ff_index[i_nei]] = max([flame_depth_,flame_depth[pts_ff_index[i_nei]]])

    idx = np.where(flame_depth!=0)
    return idx,flame_depth,tmp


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
            img_vis = cv2.imread(path_vis + frame_vis.filename[idx_vis])#[:,:,0] [::-1].T
            for k in range(img_vis.shape[2]):
                img_vis[:,:,k] = img_vis[:,:,k][::-1].T

            if (previous_vis != None):
                modif_metric = scipy.stats.spearmanr(img_vis[:,:,0].flatten(), previous_vis[:,:,0].flatten())
                if modif_metric < 0.5:
                    continue
            idx_frame_ok.append(i_time)
            previous_vis = img_vis

        print('compute flame depth from visible images') # : 

        #init argument
        flame_depth = np.zeros(high_res_cte.shape) - 999    
        tmp = np.zeros(high_res_cte.shape)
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
               
                for [idx, flame_depth_here,tmp_here] in results:
                    for [i,j] in zip(idx[0],idx[1]):
                        flame_depth[i,j] = max([flame_depth_here[i,j],flame_depth[i,j]])
                        tmp[i,j] = tmp_here[i,j]

        else:
            for arg in args_here:
                idx, flame_dept_here, tmp_here = func_star_flame_depth2(arg)
                #idx, flame_dept_here, tmp_here = get_flame_depth2(time, frame_vis, path_vis, high_res_cte, normal_x, normal_y, dx_high_res, dy_high_res)
                
                for [i,j] in zip(idx[0],idx[1]):
                    flame_depth[i,j] = max([flame_dept_here[i,j],flame_depth[i,j]])
                    tmp[i,j] = tmp_here[i,j]

                if False:#time > 60: 
                    fig = plt.figure(figsize=(14,14))
                    plt.imshow(np.ma.masked_where(flame_mask!=1,flame_mask).T,interpolation='nearest',origin='lower',cmap=cm.Greys_r,\
                                   extent=(high_res_cte.grid_e.min(),high_res_cte.grid_e.max()+dx_high_res,high_res_cte.grid_n.min(),high_res_cte.grid_n.max()+dy_high_res))#,alpha=0.5)
                    
                    plt.imshow(np.ma.masked_where(tmp==0,flame_depth).T,interpolation='nearest',origin='lower',\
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
        
        ff_flow.flameDepth = downgrade_resolution_4nadir(flame_depth_interp, diag_res_cte, flag_interpolation='max' )
   
    else: 
        print('bad selection of flame depth computation method: ', flag_flame_depth_method)
        pdb.set_trace()

    #np.save(out_dir_fireScene+'ff_flow',ff_flow)
    #pdb.set_trace()
    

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

    print('flame depth max = ', ff_flow.flameDepth.max())
    print('')
    print('compute fire intensity')
    flag_plot_    = False # False if flag_parall = True
    fire_intensity = np.zeros(diag_res_cte.grid_e.shape)
    
    #create input
    args = []
    for i_time, time in enumerate(time_line[:-1]):
        
        idx_hr = np.abs( time - time_saved).argmin()
       
        tmp, firescene2D = np.load(out_dir_fireScene+'fireScene_'+cameraName+'_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) )
        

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


######################################################
def rot_matrix_to_euler(R):
    
    R11, R12, R13 = R[0]
    R21, R22, R23 = R[1]
    R31, R32, R33 = R[2]


    y_rot1 = - math.asin(R31)
    y_rot2 = math.pi - y_rot1

    x_rot1 = math.atan2(old_div(R32,math.cos(y_rot1)),old_div(R33,math.cos(y_rot1)))    
    x_rot2 = math.atan2(old_div(R32,math.cos(y_rot2)),old_div(R33,math.cos(y_rot2)))    
    
    z_rot1 = math.atan2(old_div(R21,math.cos(y_rot1)),old_div(R11,math.cos(y_rot1)))
    z_rot2 = math.atan2(old_div(R21,math.cos(y_rot2)),old_div(R11,math.cos(y_rot2)))
    
    y_rot_angle1 = y_rot1 *(old_div(180,math.pi))
    x_rot_angle1 = x_rot1 *(old_div(180,math.pi))
    z_rot_angle1 = z_rot1 *(old_div(180,math.pi))     
    
    y_rot_angle2 = y_rot2 *(old_div(180,math.pi))
    x_rot_angle2 = x_rot2 *(old_div(180,math.pi))
    z_rot_angle2 = z_rot2 *(old_div(180,math.pi))   
    
    return x_rot_angle1,y_rot_angle1,z_rot_angle1,x_rot_angle2,y_rot_angle2,z_rot_angle2


#################################################
def get_cam_loc_angle(rvec,tvec):
    
    rotM_cam = cv2.Rodrigues(rvec)[0]

    P = np.zeros([3,4])
    P[:,:3] = rotM_cam
    P[:,3]  = tvec.T
    viewAngle_image, azimuth_image, tilt_image = cv2.decomposeProjectionMatrix(P)[-1]
    cameraPosition = np.array(-(np.matrix(rotM_cam).T * np.matrix(tvec)))


    cam_dir = np.dot(rotM_cam.T,np.array([0,0,1]))
    va = math.atan(old_div(cam_dir[2],math.sqrt(cam_dir[0]**2+cam_dir[1]**2)))
    vz = math.atan(old_div(cam_dir[1],(cam_dir[0])))
    #print 'va = ', va * 180/math.pi
    #print 'vz = ', vz * 180/math.pi
    xAxis_cam = np.dot(rotM_cam.T,np.array([1,0,0]))
    yAxis_cam = np.dot(rotM_cam.T,np.array([0,1,0]))
    
    dvt= old_div(math.pi,1000)
    vt_all = np.arange(0,math.pi+dvt,dvt)
    mm = np.zeros([3,vt_all.shape[0]])
    for i_vt, vt_ in enumerate(vt_all):
        rot_tilt = transformation.rotation_matrix(vt_, cam_dir, point=None)[:3,:3]
        xAxis_cam_rot = np.dot(rot_tilt,xAxis_cam)
        yAxis_cam_rot = np.dot(rot_tilt,yAxis_cam)

        mm[:,i_vt] = [vt_,xAxis_cam_rot[2],yAxis_cam_rot[2]]
   
    idx_1 =  np.where(mm[2,:]<0)
    idx_2 = np.abs(mm[1,idx_1]).argmin()
    vt = mm[0,idx_1[0][idx_2]]

    cameraAngle = [90+old_div(va*180,math.pi), old_div(vz*180,math.pi), old_div(vt*180,math.pi)]

    return cameraPosition, cameraAngle


######################################################
def save_camera_info(camera_model, cameraLocation, time_saved, MIRname_saved,time_line, camera, cf_gps_utm, cameraDimension, cameraLens, out_dir, out_dir_fireScene, diag_res_cte, high_res_cte):

    plot_center = np.average(cf_gps_utm,axis=1)
    nx, ny = cameraDimension
    
    item = (0,0,0,0,0,0,0,0,0,0,0,0,0,0)
    camera_info = np.array([item]*time_line.shape[0],dtype=np.dtype([('time',float),                                                                                       \
                                                                     ('x_image',float),('y_image',float),('z_image',float),                                                \
                                                                     ('viewAngle_image',float),('azimuthAngle_image',float),('tilt_image',float),('pixelSize_image',float),\
                                                                     ('x_gps',float),('y_gps',float),('z_gps',float),                                                      \
                                                                     ('viewAngle_gps',float),('azimuthAngle_gps',float),('pixelSize_gps',float)                          ]))
    camera_info = camera_info.view(np.recarray)

    for i_time, time in enumerate(time_line):
        idx_camera = np.abs(camera.time - time).argmin()
        if cameraLocation != 'fix':
            idx_MirFrame = np.abs(time_saved- time).argmin()
        else:
            idx_MirFrame = 0 # only one homography saved.

        loc = np.array([camera.x[idx_camera],camera.y[idx_camera],camera.z[idx_camera]])

        distance    = np.sqrt( ((loc-plot_center)**2).sum())
        viewAngle   = np.arctan( old_div(np.sqrt( ((loc[:2]-plot_center[:2])**2).sum()), (camera.z[idx_camera]-plot_center[2])) ) * 180./3.14
        pixel_ground_size = 1./(.5*nx) * distance * np.tan(.5* cameraLens * 3.14/180.) 
        xx, yy = (plot_center[:2] - loc[:2])
        if xx == 0:
            azimuth = 90.
        else:
            azimuth = np.arctan(old_div(yy,xx)) * 180./3.14

        camera_info.time[i_time]      = time
        camera_info.viewAngle_gps[i_time] = viewAngle
        camera_info.azimuthAngle_gps[i_time] = 180 + azimuth

        camera_info.pixelSize_gps[i_time] = pixel_ground_size
        camera_info.x_gps[i_time]         = camera.x[idx_camera]
        camera_info.y_gps[i_time]         = camera.y[idx_camera]
        camera_info.z_gps[i_time]         = camera.z[idx_camera] - plot_center[2] # above grd level


        #get homography martix
        H, gcps_cam, gcps_world = np.load(out_dir + 'homography_gcps_'+MIRname_saved[idx_MirFrame]+'.npy')    
  
        pixel_plot_range = ((gcps_cam[0].min(),gcps_cam[0].max()),(gcps_cam[1].min(),gcps_cam[1].max()))
        cam_dimension =  [round(pixel_plot_range[0][1]-pixel_plot_range[0][0],0), round(pixel_plot_range[1][1]-pixel_plot_range[1][0],0)]
        cam_origin    =  [pixel_plot_range[0][0], pixel_plot_range[1][0]]

        nbre_pt = cam_dimension[0]*cam_dimension[1]
        world_ = np.zeros([nbre_pt,3])
        cam_   = np.zeros([nbre_pt,2])
        cam_ = np.mgrid[0:cam_dimension[0],0:cam_dimension[1]].T.reshape(-1,2) +  cam_origin
        
        coord_pts_in = np.array(np.dstack([cam_[:,0],cam_[:,1]]),dtype= np.float32).reshape(-1,1,2)
        coord_pts_out = cv2.perspectiveTransform(coord_pts_in,H)
        coord_pts_out = coord_pts_out.reshape(-1,2)

        for i_pt in range(coord_pts_out.shape[0]): 
            world_[i_pt,:] = [ coord_pts_out[i_pt,0], coord_pts_out[i_pt,1], gcps_world[2,:].mean()]

        #get intrinsect and disperion matrix
        K, D = get_camera_intrinsec_distortion_matrix(camera_model, cameraDimension, cameraLens )
        #ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera([world_], [cam_], gray.shape[::-1],None,None)
        #
        
        world_2 = np.array(world_,dtype=np.float32)
        world_2[:,2] = np.average(world_2[:,2])

        cam_2 = np.array(cam_,dtype=np.float32)
        cam_2[:,1] = ny - cam_2[:,1]

        world_ref = np.copy(world_2[0])
        for i in range(world_.shape[0]):
            world_2[i,:] = world_2[i,:] -  world_ref
        
        flag, rvec, tvec = cv2.solvePnP(world_2, cam_2, K, D)
        rotM_cam = cv2.Rodrigues(rvec)[0]
        
        cameraPosition, cameraAngle = get_cam_loc_angle(rvec,tvec)

        #print '--', time
        #print 'estimate'
        #print cameraPosition.reshape(3) + world_ref - np.array([diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[0,0], world_ref[2]])
        #print cameraAngle
        #print 'true' 
        #print np.array([camera_info.x_gps[i_time],camera_info.y_gps[i_time],camera_info.z_gps[i_time]]) - np.array([diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[0,0], world_ref[2]])
        #print camera_info.viewAngle_gps[i_time], camera_info.azimuthAngle_gps[i_time]
        #print ''
    
        camera_info.x_image[i_time]         =  cameraPosition[0] + world_ref[0]
        camera_info.y_image[i_time]         =  cameraPosition[1] + world_ref[1]
        camera_info.z_image[i_time]         =  cameraPosition[2] # aboce grd level
        
        camera_info.viewAngle_image[i_time]    = cameraAngle[0]
        camera_info.azimuthAngle_image[i_time] = cameraAngle[1]
        camera_info.tilt_image[i_time]         = cameraAngle[2]

        pixel_center = np.array([[[.5*nx,.5*ny]]], dtype=np.float32)
        image_center = np.zeros(3)
        image_center[:2] = cv2.perspectiveTransform(pixel_center,H)
        image_center[2] = gcps_world[2,:].mean()
        dist_ =  np.sqrt((camera_info.x_image[i_time]-image_center[0])**2 + (camera_info.y_image[i_time]-image_center[1])**2 + (camera_info.z_image[i_time])**2)
        camera_info.pixelSize_image[i_time]    = 1./(.5*nx) * dist_ * np.tan(.5* cameraLens * 3.14/180.)

        #plt.scatter(gcps_world[0,:],gcps_world[1,:],c='k')
        #plt.scatter(camera_info.x_image[i_time],camera_info.y_image[i_time],c='y')
        #plt.scatter(camera_info.x_gps[i_time], camera_info.y_gps[i_time],c='r' )
        #plt.show()
        #pdb.set_trace()
   
    #mpl.rcdefaults()
    #plt.figure()
    #plt.plot(camera_info.y_image); plt.plot(camera_info.y_gps)
    #plt.title('y')
    #plt.figure()
    #plt.plot(camera_info.x_image); plt.plot(camera_info.x_gps)
    #plt.title('x')
    #plt.figure()
    #plt.plot(camera_info.z_image); plt.plot(camera_info.z_gps)
    #plt.title('z')

    #plt.show()
    #pdb.set_trace()

    np.save(out_dir_fireScene+'camera_obs_info',camera_info)

    camera_params = {'nx': nx ,'ny': ny ,'lens': cameraLens}
    np.save(out_dir_fireScene+'camera_params_info',[camera_params])
    
    return camera_info

    '''
    get pose from H and compute location
    cv2.decomposeHomographyMat


    or


    solvepnp
    # Set UV (image) and XYZ (real life)
    UV_cp = np.array([[1300.0, 2544.0], # left down
                      [1607.0, 1000.0], # left up
                      [3681.0, 2516.0], # right down
                      [3320.0, 983.0]], np.float32) # right up

    # Z is on 0 plane, so Z=0.0
    XYZ_gcp = np.array([[0.0, 400.0, 0.0],
                        [0.0, 0.0, 0.0],
                        [300.0, 400.0, 0.0],
                        [300.0, 0.0, 0.0]], np.float32)

    rvec, tvec = cv2.solvePnP(XYZ_gcp, UV_cp, K, D)
    rotM_cam = cv2.Rodrigues(rvec)[0]

    # calculate camera position (= translation), in mm from 0,0,0 point
    cameraPosition = -np.matrix(rotM_cam).T * np.matrix(tvec)
    '''


######################################################
def get_camera_intrinsec_distortion_matrix(camera_name, cameraDimension, cameraLens ):

    '''
    use prescribed constant for now. Could set up a claibration later. 
    '''

    if camera_name == 'AGEMA550':
        # Focal length, sensor size (mm and px)
        pix_width  = cameraDimension[0]  # sensor width
        pix_height = cameraDimension[1]  # sensor height
        sensor_width  = 10.                  # mm
        sensor_height = sensor_width * 3./4  # mm

        f = old_div((.5*sensor_width),np.tan(old_div((3.14/180) * cameraLens,2)))
        #print 'focal', f, 

        # set center pixel
        u0 = int(pix_width / 2.0)
        v0 = int(pix_height / 2.0)

        # determine values of camera-matrix
        mu = old_div(pix_width, sensor_width) # px/mm
        alpha_u = f * mu # px

        mv = old_div(pix_height, sensor_height) # px/mm
        alpha_v = f * mv # px

        # Distortion coefs 
        D = np.array([[0.0, 0.0, 0.0, 0.0]])

        # Camera matrix
        K = np.array([[alpha_u, 0.0, u0],
                      [0.0, alpha_v, v0],
                      [0.0, 0.0, 1.0]])

        return K, D

    else:
        print('')
        print('camera is not defined here')
        print('')
        pdb.set_trace()

    

######################################################
def  FireScene2D(FireName,inputConfig, flag_parallel = False, flag_get_only_cf_grid=False, flag_clean_all=False):
######################################################

    params_in = inputConfig.params_2DFS
    params_cte = inputConfig.params_cte

    #read input parameters
    root                       = params_in['root']
    cameraName                 = params_in['cameraName']
    fire_date                  = params_in['fire_date']
    dir_postproc               = params_in['dir_postproc']
    dir_MIR                    = params_in['dir_MIR']
    dir_gps                    = params_in['dir_gps']
    flag_cf_format             = params_in['flag_cf_format']
    root_data_in               = params_in['root_data_in']
    cf_file                    = params_in['cf_file']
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
    camera_model               = params_in['camera_model']

    frp_to_HRR_ratio           = params_cte['frp_to_HRR_ratio']
    FI_correction_factor       = params_cte['FI_correction_factor']


    #debug:
    flag_plot = False # deprecated

    #def from above definition
    ########################## 
    root_data = root + root_data_in
    root_postproc = root + 'Postproc/'+dir_postproc+'/'
    flag_Coord_Format  = flag_cf_format.split('_')[1]    
    contour_file        = root_postproc + dir_gps + contour_file
    if 'contour_extra_file' in list(params_in.keys()):
        contour_extra_file = root_postproc + dir_gps + params_in['contour_extra_file']
    else:
        contour_extra_file = None

    path_mir = root_postproc + dir_MIR+'/MAT/'
    path_vis = root_postproc + params_in['dir_vis']
    path_cf  = root_postproc + dir_MIR+'/cfPixel_'+cameraName+'/'

    out_dir                   = root_postproc + dir_MIR+'/geoRef_'+cameraName+'/'
    out_dir_fireScene         = root_postproc + dir_MIR+'/FireScene_'+cameraName+'/'
    out_dir_anim              = root_postproc + 'GeoRefDiagInfo_'+cameraName + '/anim/'
    out_dir_image_fireScene2D = root_postproc + 'GeoRefDiagInfo_'+cameraName + '/fireScene2D_plot/'

    #if flag_do_georef: 
    #    flag_compute_residenceTime = True
        
    if not os.path.isdir(path_vis): 
        flag_overlay_mir_vis = False

    if (not flag_get_only_cf_grid) & flag_clean_all : 
        #clean directory
        if os.path.isdir(out_dir) & flag_do_georef:
            shutil.rmtree(out_dir)
        
        if os.path.isdir(out_dir_fireScene) & flag_extract_diag:
            shutil.rmtree(out_dir_fireScene)
        
        if os.path.isdir(out_dir_anim) & flag_overlay_mir_vis:
            shutil.rmtree(out_dir_anim)
        
        if os.path.isdir(out_dir_image_fireScene2D) & flag_plot_2dfs_diag:
            shutil.rmtree(out_dir_image_fireScene2D)

    #create directory
    ensure_dir(out_dir)
    ensure_dir(out_dir_anim)
    ensure_dir(out_dir_fireScene)
    ensure_dir(out_dir_image_fireScene2D)

    if flag_use_old_list_frame_ok:
        if not os.path.isfile(out_dir+'../list_frame_ok.npy'):
            print('missing list of ok frame. stop here.')
            sys.exit()

    #load ignition time
    ###################
    file_ignition_time = root_data + 'ignition_time.dat'
    f = open(file_ignition_time,'r')
    lines = f.readlines()
    ignitionTime = datetime.datetime.strptime(fire_date+'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
    endTime = datetime.datetime.strptime(fire_date+'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")
    fire_durationTime = (endTime-ignitionTime).total_seconds()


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

    # reduce the number of input frame
    ##################################
    if not os.path.isfile(path_mir+'name_checked.txt'):
        mat_file = glob.glob(path_mir+'*.MAT')
        old_name_arr=[]
        new_name_arr=[]
        for file_ in mat_file:
            new_name = path_mir + 'SEQ{:06d}.MAT'.format(int(file_.split('/')[-1].split(letter_mat_name)[1].split('.')[0]))
            
            res = io.loadmat(file_)
            MIR_name = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]

            old_name_arr.append(MIR_name)
            new_name_arr.append(os.path.basename(new_name).split('.')[0])
            
            os.rename(file_,new_name)
        
        f = open(path_mir+'name_checked.txt','w')
        f.write('#old new \n')
        for old,new in zip(old_name_arr,new_name_arr):
            f.write('{:20s}  {:20s}\n'.format(old,new))
        f.close

    #T_min =  999.
    mat_file_all = sorted(glob.glob(path_mir+'*.MAT'))
    mat_file = []
    for ifile, file_ in  enumerate(mat_file_all):
        res = io.loadmat(file_)
        MIR_name = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]
        
        #T_min = min([T_min,res[MIR_name].min()])

        in_ = np.array(res[MIR_name+'_DateTime'][0],dtype=np.int) 
        in_[-1] = 1.e3 * in_[-1]
        img_time = (datetime.datetime(*in_)-ignitionTime).total_seconds()
    
        if (img_time > -5 ) & (img_time <= fire_durationTime + 10):
            mat_file.append(file_)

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

    #tools for conversion to UTM
    ############################
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    if flag_Coord_Format == 'latlong':
        utm.SetUTM(UTMZone( *get_center_Coord_ll(flag_cf_format,contour_file) ))
        conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
        conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)
    else:
        conv_ll2utm = None; conv_utm2ll = None

    #load the location of the corner fire
    #####################################
    if not flag_get_only_cf_grid: print('load corner fire location')
    #get first the name of the cf. it must match the order of the cf in the cornerFireLocator
    cf_gps_ll = np.zeros([3,4])
    cf_gps_utm = np.zeros([3,4])
    if flag_cf_format.split('_')[0] == 'shapeFile' : 
        f = open(root_postproc+ dir_gps + 'cornerFire_Name.txt','r')
        cf_name = np.array([line.rstrip() for line in f.readlines()])
        f.close()

        ctr = shapefile.Reader(root_postproc+dir_gps+cf_file)
        fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
        idx_name   = np.where(fields_name == 'Comment')[0]    - 1  # remove the tuple at the start
        idx_heihgt = np.where(fields_name == 'GNSS_Heigh')[0] - 1
        
        records = ctr.shapeRecords() #will store the geometry separately
        found_cf_name = 0
        for record in records:
            pts        = record.shape.points #will show you the points of the polygon
            attributes = record.record       #will show you the attributes
          
            idx = np.where( cf_name == attributes[idx_name])
            if len(idx[0]) == 1:
                cf_gps_ll[:2,idx[0][0]] =  pts[0]
                cf_gps_ll[2,idx[0][0]]  = attributes[idx_heihgt]
                found_cf_name += 1
        if found_cf_name < 4:
            print('shape file for cf location is not well set up.')
            pdb.set_trace()
        #conversion to utm
        for i in range(cf_gps_ll.shape[1]):
            cf_gps_utm[:,i] = conv_ll2utm.TransformPoint(*cf_gps_ll[:,i])
    
    elif flag_cf_format.split('_')[0] == 'textFile':
        f = open(root_postproc+ dir_gps + cf_file)
        lines = f.readlines()
        f.close()
        for i_line, line in enumerate(lines[1:]):
            cf_gps_utm[:,i_line] = line.rstrip().split(' ')[0:3] 
            if flag_Coord_Format == 'latlong':
                cf_gps_utm[:,i_line] = ( conv_ll2utm.TransformPoint(*cf_gps_utm[:,i_line]) )
    
    else: 
        pdb.set_trace()


    #load location of the camera
    ############################
    if not flag_get_only_cf_grid: print('load camera location')
    cameraLocation_file = root_postproc + dir_gps + cameraLocation_file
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

    else: # only one location
        item = (0.,0.,0.,0.,0.,0.,0.)
        camera_gps = np.array([item]*1,dtype=np.dtype([('time',float),('lon',float),('lat',float),('alt',float),('x',float),('y',float),('z',float)]))
        camera_gps = camera_gps.view(np.recarray)
        camera_gps.x[0] = float(lines[-1].rstrip().split(' ')[0])
        camera_gps.y[0] = float(lines[-1].rstrip().split(' ')[1])
        camera_gps.z[0] = float(lines[-1].rstrip().split(' ')[2])
 
    
    #load or create the grid if not done yet
    ########################################
    if not flag_get_only_cf_grid: print('load/create the grid')
    if os.path.isfile(root_postproc+'plotMask_'+cameraName.split('_')[0]+'.npy'):
        grid_e, grid_n,plotMask = np.load(root_postproc+'plotMask_'+cameraName.split('_')[0]+'.npy')
        dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]
        #plotmask: =1 are the road
        #          =2 the plot
    else:
        grid_e, grid_n, plotMask = create_grid(flag_cf_format, grid_resolution, grid_size, contour_file, cf_gps_utm, camera_gps, cameraLens, [nx_mir, ny_mir], \
                                               conv_ll2utm, conv_utm2ll, root_postproc, cameraName.split('_')[0],contour_extra_file=contour_extra_file) 
        dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]


    #stop here to return only the grid
    ##################################
    if flag_get_only_cf_grid: 
        #stop here and return grid, plotmask and cf location
        return grid_e, grid_n, plotMask, cf_gps_utm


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


    #loop over all frame, georef, keep good frame, and produce arrivalTime map
    ##########################################################################
    print('')
    print('georef:')
    print('-------')
    if flag_do_georef:
        time_saved, MIRname_saved,                                                                                                               \
           high_res_time, high_res_cte,                                                                                                          \
           diag_res_time, diag_res_cte = load_and_georef(mat_file, ignitionTime, out_dir, path_cf, cf_gps_utm,                                   \
                                                                                        grid_e, grid_n, plotMask, constant,                      \
                                                                                        cameraName, cameraLocation, scaling_ratio_res,           \
                                                                                        filter_on, filter_first_last_frame,flag_use_old_list_frame_ok)
        np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_time', time_saved)
        np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_MIRname', MIRname_saved)
       
        np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_high_res_time', high_res_time)
        np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_high_res_cte',  high_res_cte)
        np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_diag_res_time', diag_res_time)
        np.save(root_postproc+dir_MIR+'/'+cameraName+'_workArray_diag_res_cte',  diag_res_cte)
        print('done')
    else:
        time_saved    = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_time.npy')
        MIRname_saved = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_MIRname.npy')
        
        high_res_time = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_high_res_time.npy')
        high_res_cte  = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_high_res_cte.npy')
        high_res_time = high_res_time.view(np.recarray); high_res_cte = high_res_cte.view(np.recarray) 

        diag_res_time = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_diag_res_time.npy')
        diag_res_cte  = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_diag_res_cte.npy')
        diag_res_time = diag_res_time.view(np.recarray); diag_res_cte = diag_res_cte.view(np.recarray) 
        print('loaded')
        
        #arrivalTime   = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_arrivalTime.npy')
        #frp_saved     = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_frp.npy')
        #temp_saved    = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_T.npy')
    #time_saved is the time of the MIR image
    #time_line is the time line for the final product, currently with a 2s period
   
    
    #load with MIRname lut
    f = open(os.path.dirname(mat_file[0])+'/name_checked.txt','r')
    firstLine = f.readline()
    f.close()
    if 'done!' in firstLine: 
        MIRname_filename_lut = None
    else:
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.splitter.process_line = None
        data = reader.read(os.path.dirname(mat_file[0])+'/name_checked.txt')
        MIRname_filename_lut = np.array([('XX','XX')]*len(data),dtype=np.dtype([('old','S20'),('new','S20')]))
        MIRname_filename_lut = MIRname_filename_lut.view(np.recarray)
        MIRname_filename_lut.old = data['col1']
        MIRname_filename_lut.new = data['col2']

    #create MIR animation:
    ######################
    if flag_create_mir_animation:
        print('')
        print('create MIR animation')
        print('-------')
        create_mir_animation(time_saved,MIRname_filename_lut, MIRname_saved, mat_file, \
                             high_res_time, high_res_cte,         \
                             cf_gps_utm, camera_gps,                  \
                             filter_on,filter_first_last_frame,   \
                             fire_durationTime,                   \
                             cameraName,out_dir                   )
        print('done')



    '''
    #define the time line of the final product
    #########################################
    idx = np.where(time_saved >=0)
    time_start = time_saved[idx].min()
    time___end = time_saved[idx].max()
    time_line = [time_start]
    t = time_line[0]
    while t < time___end:
        idx_pos = np.where(time_saved-t > 0)
        idx = np.abs(time_saved[idx_pos] - (t+time_resolution)).argmin()
        time_line.append(time_saved[idx_pos[0][idx]])
        t = time_line[-1]
    time_line = np.array(time_line)
    #time_line = np.arange(time_start, time___end , time_resolution)
    '''

    #compute residence time by fitting a 
    ####################################
    print('')
    print('Residence and arrival time')
    print('-------')
    if flag_compute_residenceTime: 

        residenceTime, arrivalTime = extract_residence_arrival_time(time_saved, diag_res_cte, diag_res_time, root_postproc, dir_MIR, cameraName, \
                                                             T_residTime_max, T_residTime_min, T_arrivalTime,flag_parallel=flag_parallel)
        print('done')
    else:
        residenceTime, arrivalTime = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_residenceTime.npy')
        #residenceTime = np.zeros(grid_e.shape)-999
        print('loaded')
  
    diag_res_cte.arrivalTime = arrivalTime
    diag_res_cte.residenceTime = residenceTime

    if flag_plot_2dfs_diag:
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

    #loop over good frame to diagnose ff locaton, ROS and FI
    ########################################################
    print('')
    print('fire front diagnostic')
    print('-------')    
    if flag_extract_diag:
        
        time_line  = extract_fireSCene_diagnostic(cameraName,                                               \
                                     time_resolution, time_saved, MIRname_saved, frame_vis,          \
                                     diag_res_time, diag_res_cte, high_res_time, high_res_cte, \
                                     roi_window, constant, T_residTime_max, T_residTime_min,   \
                                     out_dir_fireScene, path_vis, flag_plot=flag_plot          )
        
        np.save(out_dir_fireScene+'time_line',time_line)
        print('done')

    else:
        time_line = np.load(out_dir_fireScene+'time_line.npy')
        print('loaded') 


    # dump camera information for futur simulaiton with DART
    ########################################################
    camera_obs_info = save_camera_info(camera_model, cameraLocation, time_saved, MIRname_saved,\
                                       time_line, camera_gps, cf_gps_utm, [nx_mir, ny_mir], cameraLens, out_dir, out_dir_fireScene,diag_res_cte, high_res_cte)

    #extract flame depth from visible
    #################################
    print('')
    print('Flame depth and Fire Intensity')
    print('-------')    
    if flag_compute_flame_depth_FI_vis:
        ff_flow =  extract_flame_depth_FI(flag_flame_depth_method,cameraName,time_line, frame_vis, path_vis, time_resolution,T_arrivalTime,T_flamedepth,\
                                          diag_res_cte, high_res_cte, high_res_time,                 \
                                          out_dir_fireScene, vis_image_ref, time_saved, frp_to_HRR_ratio,FI_correction_factor,\
                                          flag_parallel=flag_parallel)
        print('done')
    else:
        ff_flow = np.load(out_dir_fireScene+'ff_flow.npy') 
        ff_flow = ff_flow.view(np.recarray)   
        print('loaded')

    if flag_plot_2dfs_diag:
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

    #loop over diagnostic to compute time series of FRP, AFarea, ...
    ########################################################
    print('')
    print('timeSeries of FRP, AFArea:') 
    print('-------')
    if flag_timeSeries:
        
        timeSeries = compute_timeSeries(cameraName,time_line[:-1], high_res_cte, time_saved, MIRname_saved,  \
                                        out_dir_fireScene,out_dir)
        print('done')
    else:
        timeSeries = np.load(out_dir_fireScene+'timeSeries.npy')
        timeSeries = timeSeries.view(np.recarray)
        print('loaded')

    
    #loop over good frame and create product with visible image, ff locaton, Temperature and ROS 
    ########################################################
    if flag_overlay_mir_vis:
        print('') 
        print('create images ...')
        print('-------')
        #with ROS and Temperature
        overlay_fireDiag_Visible(params_in, cameraName, timeSeries, frame_vis, diag_res_cte, high_res_cte,\
                                 out_dir_anim, out_dir_fireScene, path_vis)
        
        #with flame Depth
        overlay_fireDiag_Visible(params_in, cameraName, timeSeries, frame_vis, diag_res_cte, high_res_cte,\
                                 out_dir_anim, out_dir_fireScene, path_vis,flag='fd')
       
        #with fire Intensity
        overlay_fireDiag_Visible(params_in, cameraName, timeSeries, frame_vis, diag_res_cte, high_res_cte,\
                                 out_dir_anim, out_dir_fireScene, path_vis,flag='fi')
       
        
        #pdb.set_trace()

    #end temporal loop

    return out_dir_fireScene  # return directories for fireScene

######################################################
if __name__ == '__main__':
######################################################
    
    #pc_name = socket.gethostname()
    #if pc_name == 'ubu':
    #    root = '/mnt/discE/KNP14/'
    #elif pc_name == 'landlord':
    #    root = '/home/paugam/2014_SouthAfrica/'
    #else:
    #    print 'who am I?'
    #    sys.exit()

    run_skukuza6 = False
    run_172 = True

    if run_skukuza6:
        params = {#misc
                  'cameraName': 'skukuza6_mir',
                  'fire_date' : '2014-08-26',
                  #dir
                  'root'      : '/home/paugam/2014_SouthAfrica/',
                  'root_data_in'   : '26th/burn1/',
                  'dir_postproc'   : 'Skukuza6',
                  'dir_MIR'        : 'MIR',           #no trailing /
                  'dir_gps'        : 'contourPlot/',
                  #location file and grid info
                  'flag_cf_format' : 'shapeFile',
                  'cf_file'        : 'R082610A/Point_ge',
                  'contour_file'   : 'R082610A/Area_gen',
                  'grid_resolution': 1.,
                  'grid_size'      : 550.,
                  #camera info
                  'cameraLocation_file':'na',
                  'lens'               : 40.,
                  'cameraLocation'     : 'helicopter',
                  #mir file selection
                  'number_start'   : 31154,             # mircam image
                  'number_end'     : 33000,
                  #diag product characteristic
                  'time_resolution': 2.,
                  #flag
                  'flag_do_georef'            : True,
                  'flag_compute_residenceTime': False,
                  'flag_extract_diag'         : False,
                  'flag_timeSeries'           : True,
                  'flag_overlay_mir_vis'      : False
                 }
   
    if run_172:
        params = {#misc
                  'cameraName': '172_mir',
                  'fire_date'      : '2013-06-17',
                  #dir
                  'root'      : '/home/paugam/2013_rose/',
                  'root_data_in'   : '17_june_2013/RUN2/',
                  'dir_postproc'   : '17_june_2013/RUN2',
                  'dir_MIR'        : 'Tower_MirCam_new',
                  'dir_gps'        : 'Instrument_location/',
                  #location file and grid info
                  'flag_cf_format' : 'textFile_relative',   # or textFile_latlong
                  'cf_file'        : '172_cf_location.txt', # corner plot here, missing corner fire.
                  'contour_file'   : '172_cf_location.txt', # use Point in cfFile
                  'grid_resolution': 'na',  # if na estimated from the distance of the camera to the plot
                  'grid_size'      : 9.,  # m
                  #camera info
                  'cameraLocation_file': '172_agema_top_tower.txt',
                  'lens'               : 20., 
                  'cameraLocation'     : 'fix',
                  #mir file selection
                  'number_start'   : 59,             # mircam image
                  'number_end'     : 1836,
                  #diag product characteristic
                  'time_resolution': 2.,
                  #flag
                  'flag_do_georef'            : True,
                  'flag_compute_residenceTime': True,
                  'flag_extract_diag'         : True,
                  'flag_timeSeries'           : True,
                  'flag_overlay_mir_vis'      : True
                 }

    #generate 2D fire scene
    #######################
    directories = FireScene2D(params)


