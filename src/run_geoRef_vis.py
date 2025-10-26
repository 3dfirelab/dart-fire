from __future__ import division
from builtins import range
from past.utils import old_div
import numpy as np
import sys
import os
import glob
import imp
import pdb
import asciitable 
from osgeo import gdal,osr,ogr

#homebrewed 
sys.path.append('./nadir_vis_image/')
import geoRef_vis_ff2 as visible

#######################################################################
def UTMZone(lon, lat):
    return int(old_div((lon + 180), 6)) + 1 


###########################################################
def get_center_Coord_ll(pts):
    return [pts[0,:].mean(), pts[1,:].mean()]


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


###################################################
if __name__ == '__main__':
###################################################

    reload(visible)
    
    FireName = 'fireFlux2'
    ignitionTime = 0
    endTime = 0
    plotMask = None
    res_grid = .2

    inputConfig = imp.load_source('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py')

    root = inputConfig.params_2DFS['root']+ 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/'
    path_instrument = root + 'Instruments_Location/'

    #read control point 
    #------------------
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(path_instrument+'gcp.txt')
    latlon_pts = np.array([data['col4'],data['col3']]) 

    #tools for conversion to UTM
    ############################
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    utm.SetUTM(UTMZone( *get_center_Coord_ll(latlon_pts) ))
    conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
    conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)

    #conversion to utm
    utm_pts = np.zeros(latlon_pts.shape)
    for i in range(latlon_pts.shape[1]):
        utm_pts[:,i] = conv_ll2utm.TransformPoint(*latlon_pts[:,i])[:2]


    #generate the grid
    #-------------------
    dxy, grid_e, grid_n = defineGrid(utm_pts[0,:].mean(),utm_pts[1,:].mean(),box_size=400.,res = res_grid)
    inputConfig

    visible.test(FireName, ignitionTime, endTime, inputConfig, grid_e, grid_n, plotMask, utm_pts, flag_keepinputGrid=False)

    
