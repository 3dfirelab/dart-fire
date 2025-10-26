from __future__ import print_function
from __future__ import division
from builtins import zip
from past.utils import old_div
import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
import os
import glob
import asciitable
import argparse
import datetime
import imp 
from netCDF4 import Dataset
import pdb 
import subprocess
from osgeo import gdal,osr,ogr
from mpl_toolkits.basemap import Basemap, cm, shiftgrid
from PIL import Image, ImageDraw
from matplotlib.offsetbox import TextArea, DrawingArea, OffsetImage, AnnotationBbox

#homebrewed and chewed
import fireScene2D as fs2D


#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  


#############################################################
def dump_frame_netcdf(outputDir,Fire_name,sat_name,x,y,time_cam,time_sat,data):

    frp_geo = data[0]
    temp_geo = data[1]

    filename_out = os.path.join(outputDir,"cameraFrame_"+Fire_name+"_"+sat_name+".nc")

    if os.path.isfile(filename_out):
        os.remove(filename_out)
    ncfile = Dataset(filename_out,'w')
    
    ncfile.description = 'MIR camera collected for '+ Fire_name          + \
                         ' on ' + time_cam.strftime("%Y-%m-%d") + ' at time ' + \
                         time_cam.strftime("%H:%M:%S.%f") + ' matching satellite overpass of ' + sat_name + 'from time' + time_sat.strftime("%H:%M:%S.%f")
   
    # Global attributes
    setattr(ncfile, 'created', 'R. Paugam') 
    setattr(ncfile, 'company', 'KCL Geog')
    setattr(ncfile, 'title', '3Dfirescene')

    # dimensions
    ncfile.createDimension('x',x.shape[0])
    ncfile.createDimension('y',y.shape[0])

    # variables
    ncx = ncfile.createVariable('x', 'f8', ('x',))
    setattr(ncx, 'long_name', 'x')
    setattr(ncx, 'standard_name', 'x')
    setattr(ncx, 'units','m')

    ncy = ncfile.createVariable('y', 'f8', ('y',))
    setattr(ncy, 'long_name', 'y')
    setattr(ncy, 'standard_name', 'y')
    setattr(ncy, 'units','m')

    ncEasting    = ncfile.createVariable('easting',    'f8', ('y', 'x',))
    setattr(ncEasting, 'long_name', 'Easting - WGS 84') 
    setattr(ncEasting, 'standard_name', 'easting') 
    setattr(ncEasting, 'units', 'm') 
    setattr(ncEasting, 'valid_min', '{0:6.3f}'.format( x.min())) 
    setattr(ncEasting, 'valid_max', '{0:6.3f}'.format( x.max())) 
    
    ncNorthing    = ncfile.createVariable('northing',    'f8', ('y', 'x',))
    setattr(ncNorthing, 'long_name', 'Northing - WGS 84') 
    setattr(ncNorthing, 'standard_name', 'northing') 
    setattr(ncNorthing, 'units', 'm') 
    setattr(ncNorthing, 'valid_min', '{0:6.3f}'.format( y.min())) 
    setattr(ncNorthing, 'valid_max', '{0:6.3f}'.format( y.max())) 
    
    ncTemp    = ncfile.createVariable('Temp_geo',    'f8', ('y', 'x',))
    setattr(ncTemp, 'long_name', 'georeferenced Temperature') 
    setattr(ncTemp, 'standard_name', 'Theta') 
    setattr(ncTemp, 'units', 'K') 
    setattr(ncTemp, 'valid_min', '{0:6.3f}'.format( temp_geo.min())) 
    setattr(ncTemp, 'valid_max', '{0:6.3f}'.format( temp_geo.max())) 
    
    ncFrp    = ncfile.createVariable('frp_geo',    'f8', ('y', 'x',))
    setattr(ncFrp, 'long_name', 'georeferenced FRP') 
    setattr(ncFrp, 'standard_name', 'frp') 
    setattr(ncFrp, 'units', 'kW') 
    setattr(ncFrp, 'valid_min', '{0:6.3f}'.format( frp_geo.min())) 
    setattr(ncFrp, 'valid_max', '{0:6.3f}'.format( frp_geo.max())) 

    ncx[:] = np.arange(0,x.shape[0])
    ncy[:] = np.arange(0,x.shape[1])
    
    ncEasting[:,:]  = x.T
    ncNorthing[:,:] = y.T
    
    ncFrp[:,:]   = frp_geo.T
    ncTemp[:,:]  = temp_geo.T
    
    ncfile.close()
   
    #and copy a version without hdf for paraview
    filename_out_2 = os.path.join(filename_out.split('.')[0]+"_nohdf.nc")
    subprocess.call(["nccopy", "-k", "1", filename_out, filename_out_2 ])
    
    return 0


#############################################################
def dump_timeSeries(outputDir,timeSeries,Fire_name,sat_name,time_sat,overpassTime,ignitionTime):

    f = open(outputDir+FireName+"_"+inputConfig.params_satOverPass['satellite']+'.txt','w')
    
    #header
    lines = ['MIR camera data collected for '+ Fire_name ]
    lines.append('on ' + time_sat.strftime("%Y-%m-%d") + ' matching satellite overpass of ' + sat_name + ' at time ' + time_sat.strftime("%H:%M:%S.%f"))
    lines.append('{:4.1f} s after ignition time '.format(overpassTime) + ignitionTime.strftime("%H:%M:%S.%f"))
    lines.append('')
    lines.append('In the time series below, FRP is computed deirectly from the raw radiance image with pixel size estimated from the homography matrix,')
    lines.append('when FRP_geo is computed after georefencing on a regular grid.')
    lines.append('AF area is the Active fire Area which is formed of all pixels detected by the AGEMA camera with a temperature higher than its minimum ')
    lines.append('threshold temperature wich is 470K with filter off and 540K with filter on.')
    lines.append('')
    lines.append('time(s)        FRP(MW)        FRP_geo(MW)          AF area(m2)       min Temperature (K)')
    lines.append('########################################################################################')
    
    for line in lines:
        f.write(line+'\n')
    
    #data
    lines  = []
    for time, frp, frp_geo, area, minT in zip(timeSeries.time,timeSeries.frp,timeSeries.frp_geo,timeSeries.area,timeSeries.minT): 
        lines.append( '{:6.1f}      {:10.3f}         {:10.3f}           {:10.3f}          {:10.3f}'.format(time, frp, frp_geo, area, minT) )
    
    for line in lines:
        f.write(line+'\n')

    f.close()

    return 0

########################################
if __name__ == '__main__':
########################################
    
    parser = argparse.ArgumentParser(description='this code extract image from fire processed with FireScene for comparison with sat overpass.')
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

    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('run for ', FireName)
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    inputConfig = imp.load_source('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py')

    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/'+ inputConfig.params_2DFS['dir_postproc']+'/'
    dir_MIR       = inputConfig.params_2DFS['dir_MIR']
    cameraName    = inputConfig.params_2DFS['cameraName']
    out_dir       = root_postproc + dir_MIR+'/geoRef_'+cameraName+'/'

    #load ignition time
    ###########################
    file_ignition_time = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] + 'ignition_time.dat'
    f = open(file_ignition_time,'r')
    lines = f.readlines()
    ignitionTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
    endTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")
    fire_durationTime = (endTime-ignitionTime).total_seconds()

    
    #load grid
    ###########################
    high_res_cte  = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_high_res_cte.npy')
    high_res_cte  = high_res_cte.view(np.recarray)


    #get time of the overpass
    ###########################
    overpassTime_absolute = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+\
                                                       inputConfig.params_satOverPass['time'], "%Y-%m-%d_%H:%M:%S.%f")
    overpassTime = (overpassTime_absolute-ignitionTime).total_seconds()


    #load MIR camera frame
    ###########################
    time_saved    = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_time.npy')
    MIRname_saved = np.load(root_postproc+dir_MIR+'/'+cameraName+'_workArray_MIRname.npy')

    idx_cam = np.abs(time_saved-overpassTime).argmin()
    MIR_name = MIRname_saved[idx_cam]
    [img_time],frp_geo,temp_geo,frp_raw,temp_raw = np.load(out_dir + 'mir_frp_temp_geo_'+MIR_name+'.npy')
    #[img_time],frp_geo,temp_geo = np.load(out_dir + 'mir_frp_temp_geo_'+MIR_name+'.npy')
  
    
    #load time series
    ###########################
    out_dir_fireScene = root_postproc + dir_MIR+'/FireScene_'+cameraName+'/'
    timeSeries = np.load(out_dir_fireScene+'timeSeries.npy')
    timeSeries = timeSeries.view(np.recarray)


    #dump time series
    #################
    outputDir = root_postproc + inputConfig.params_satOverPass['outputDir']+'/'
    ensure_dir(outputDir)
    dump_timeSeries(outputDir,timeSeries,FireName,inputConfig.params_satOverPass['satellite'],overpassTime_absolute,overpassTime,ignitionTime)


    # dump netcdf
    ###########################
    outputDir = root_postproc + inputConfig.params_satOverPass['outputDir']+'/'
    ensure_dir(outputDir)
    dump_frame_netcdf(outputDir,FireName,inputConfig.params_satOverPass['satellite'],high_res_cte.grid_e,high_res_cte.grid_n,     \
                      ignitionTime+datetime.timedelta(seconds=time_saved[idx_cam]),overpassTime_absolute,\
                      [frp_geo,temp_geo])

    #get interpolate FRP at sat time and get difference
    #############################
    idx_m = np.where( ((timeSeries.time-overpassTime) < 0) )[0][-1]
    idx_p = np.where( ((timeSeries.time-overpassTime) > 0) )[0][0]
    FRP_cam = old_div((timeSeries.frp[idx_p]-timeSeries.frp[idx_m]),(timeSeries.time[idx_p]-timeSeries.time[idx_m])) * (overpassTime-timeSeries.time[idx_m]) + timeSeries.frp[idx_m]
    FRP_sat = inputConfig.params_satOverPass['FRP']
    print('FRP from camera    = ', FRP_cam)
    print('FRP from satellite = ', FRP_sat)
    print('difference of = ',  100 * (old_div(abs(FRP_sat-FRP_cam), FRP_cam)))

    #plot frame and FRP time series
    #############################
    # tool to convert lon lat to UTM
    contour_file        = root_postproc + inputConfig.params_2DFS['dir_gps'] + inputConfig.params_2DFS['contour_file']

    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    utm.SetUTM(fs2D.UTMZone( *fs2D.get_center_Coord_ll(inputConfig.params_2DFS['flag_cf_format'],contour_file) ))
    conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
    conv_utm2ll = osr.CoordinateTransformation(utm,wgs84) 
    
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 14.
    mpl.rcParams['xtick.labelsize'] = 18.
    mpl.rcParams['ytick.labelsize'] = 18.
    mpl.rcParams['figure.subplot.left'] = .0
    mpl.rcParams['figure.subplot.right'] = 1.
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05    

    fig = plt.figure(figsize=(10,10))
    ax = plt.subplot(111)
   
    grid_e = high_res_cte.grid_e
    grid_n = high_res_cte.grid_n

    nx, ny = grid_e.shape
    dx = grid_e[1,0]-grid_e[0,0]
    dy = grid_n[0,1]-grid_n[0,0]
    

    llcrnrlon, llcrnrlat, tmp = conv_utm2ll.TransformPoint(grid_e[0,0]      , grid_n[0,0]       )
    urcrnrlon, urcrnrlat, tmp = conv_utm2ll.TransformPoint(grid_e[-1,-1] +dx, grid_n[-1,-1] + dy)
    width_ =   (grid_e[-1,-1]    +dx) - grid_e[0,0]
    height_ =  (grid_n[-1,-1]    +dy) - grid_n[0,0]

    lon_0, lat_0, tmp         = conv_utm2ll.TransformPoint(grid_e[old_div(nx,2),old_div(ny,2)],grid_n[old_div(nx,2),old_div(ny,2)])
    m = Basemap(width=width_, height=height_, projection='tmerc', lon_0=lon_0, lat_0=lat_0, resolution='i')

    extent=(llcrnrlon,urcrnrlon,llcrnrlat,urcrnrlat)
    
    im = m.imshow(temp_geo.T,interpolation='nearest',extent=extent,cmap=mpl.cm.CMRmap)
    
    #plot contour
    lons = np.zeros(grid_e.shape)
    lats = np.zeros(grid_e.shape)
    idx = np.where(grid_e!=np.nan)
    for i,j in zip(idx[0],idx[1]):
        lon_, lat_, tmp = conv_utm2ll.TransformPoint(grid_e[i,j]+old_div(dx,2), grid_n[i,j]+old_div(dy,2))
        lons[i,j]=lon_
        lats[i,j]=lat_
    x, y = m(lons, lats)           
    m.contour(x,y,high_res_cte.plotMask,[0,1,2],colors='w')   
   
    #darw map scale
    m.drawmapscale(
        llcrnrlon+.1*abs(llcrnrlon-urcrnrlon), llcrnrlat+.1*abs(llcrnrlat-urcrnrlat),
        urcrnrlon, llcrnrlat,
        50.,
        units='m',
        barstyle='fancy', labelstyle='simple',
        fillcolor1='w', fillcolor2='k',
        fontcolor='w',fontsize=16,
        zorder=5)
    
    #add compass
    north_indicator =  np.array(Image.open('../data_static/compass_invertedColor.png'))
    im_compass = OffsetImage(north_indicator, zoom=.4)
    ab = AnnotationBbox(im_compass, [.08*m.urcrnrx,.9*m.urcrnry], xycoords='data', frameon=False)
    ax.add_artist(ab)
   
    #add colorbar
    cbaxes = fig.add_axes([0.18, 0.09, 0.75, 0.025])
    cbar = fig.colorbar(im,orientation='horizontal',cax = cbaxes)
    
    cbxtick_obj = plt.getp(cbar.ax.axes, 'xticklabels') 
    plt.setp(cbxtick_obj, color='w')
    cbar.outline.set_color('w')                   #set colorbar box color
    cbar.ax.yaxis.set_tick_params(color='w')      #set colorbar ticks color 
    cbar.set_label('MIR Temperature (K)',labelpad=8,color='w')

    #add time series of FRP
    bx = fig.add_axes([0.6, 0.7, 0.38, 0.28])
    bx.plot(timeSeries.time,timeSeries.frp,color='k')
    
    bx.set_xlim(0.,timeSeries.time.max())
    bx.set_ylim(0,1.1*timeSeries.frp.max())

    #show camera
    loc_text_agema = [item for item in bx.get_yticks().tolist()][-3]
    bx.axvline(x=img_time,color='0.75',linestyle='-')
    bx.text(img_time,loc_text_agema,'AGEMA',color='k',size=14,rotation=90)
    #show sat
    bx.scatter(overpassTime,inputConfig.params_satOverPass['FRP'],color='r',marker='o',s=50)
    if inputConfig.params_satOverPass['FRP_std'] is not None:
        bx.errorbar(overpassTime,inputConfig.params_satOverPass['FRP'],yerr=inputConfig.params_satOverPass['FRP_std'],color='r',linewidth=2)
    bx.annotate(inputConfig.params_satOverPass['satellite'], 
                xy=(overpassTime,inputConfig.params_satOverPass['FRP']),xycoords='data',\
                xytext=(5,5),textcoords='offset points',
                horizontalalignment='left', verticalalignment='bottom',color='r',size=14)
    bx.set_xticklabels([int(item) for item in bx.get_xticks().tolist()],color='w',size=16)
    bx.set_yticklabels([int(item) for item in bx.get_yticks().tolist()],color='w',size=16)
    bx.set_xlabel('time (s)',color='white')
    bx.set_ylabel('FRP (MW)',color='white')

    #plt.show()
    fig.savefig(outputDir+"cameraFrame_"+FireName+"_"+inputConfig.params_satOverPass['satellite']+'.png',dpi=200)
    plt.close(fig)


