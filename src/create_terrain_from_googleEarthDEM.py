from builtins import zip
from builtins import range
import numpy as np 
import matplotlib.pyplot as plt
import scipy
import asciitable
from osgeo import gdal,osr,ogr
import shapefile
import pdb 
from scipy import stats

import fireScene2D as fS2D

######################################################
def load_gps_points(root_postproc,dir_gps,cf_file):
    
    ctr = shapefile.Reader(root_postproc+dir_gps+cf_file)
    
    records = ctr.shapeRecords() #will store the geometry separately
    found_cf_name = 0
    pts_all = []
    for record in records:
        pts        = record.shape.points #will show you the points of the polygon
        attributes = record.record       #will show you the attributes
        heights     = record.shape.z #will show you the points of the polygon
    
        for pt,h in zip(pts,heights):
            pts_all.append([pt[0],pt[1],h])
   
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    utm.SetUTM(fS2D.UTMZone(  *pts_all[0][:2] ))
    conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
    conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)
    
    #conversion to utm
    pts_utm_all = np.zeros(len(pts_all),dtype=np.dtype([('easting',float),('northing',float),('height',float)]))
    pts_utm_all = pts_utm_all.view(np.recarray)
    for i in range(pts_utm_all.shape[0]):
        pts_utm_all.easting[i], pts_utm_all.northing[i], _ = conv_ll2utm.TransformPoint(*pts_all[i][:2])
        pts_utm_all.height[i] = pts_all[i][2]

    return pts_utm_all


'''
1. create polygon that scan the region of interest

2. save it in kml format

3. upload it on http://www.gpsvisualizer.com/elevation to get altitude

4. get a text file with the following format
type	latitude	longitude	altitude (m)
T	-25.105468065	31.452035851	406.3	
T	-25.105426016	31.452040769	406.3				
T	-25.105355933	31.452048964	406.3				
T	-25.105284286	31.452041598	406.4				
T	-25.105214203	31.452049793	406.4

5. run this script
'''

dir_DEM = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/DEM/'
filename_DEM = dir_DEM + 'knp14_skukuza6_dem.txt'
root_postproc = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/'
dir_gps           = 'Instruments_Location/'
cf_file           = 'R082610A/Area_gen'
grid_e, grid_n, plotMask = np.load(root_postproc+'plotMask_skukuza6.npy')
dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]

nx,ny = grid_e.shape
xx = np.linspace(grid_e[0,0]-100*dx,grid_e[-1,-1]+100*dx,nx+200)
yy = np.linspace(grid_n[0,0]-100*dy,grid_n[-1,-1]+100*dx,ny+200)
grid_n2, grid_e2 = np.meshgrid(yy,xx)


gcps_world = load_gps_points(root_postproc,dir_gps,cf_file)

#read google earth dem
reader = asciitable.Basic()
reader.header.splitter.delimiter = '\t'
reader.data.splitter.delimiter = '\t'
reader.header.splitter.process_line = None
reader.data.splitter.process_line = None
reader.data.start_line = 1
data = reader.read(filename_DEM)
lat = data['latitude']
lon = data['longitude']
alt = data['altitude (m)']

googleDEM = np.zeros(len(lat),dtype=np.dtype([('lat',float),('lon',float),\
                                               ('easting',float),('northing',float),\
                                               ('terrain',float)]))
googleDEM = googleDEM.view(np.recarray)
googleDEM.lat = lat
googleDEM.lon = lon
googleDEM.terrain = alt


#convert to utm
wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
utm = osr.SpatialReference()
utm.SetWellKnownGeogCS( 'WGS84' )
utm.SetUTM(fS2D.UTMZone(googleDEM.lon[0], googleDEM.lat[0]  ))
conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)

terrainMAP_data = np.zeros(grid_e2.shape)
for i in range(googleDEM.shape[0]):
    googleDEM.easting[i], googleDEM.northing[i], _ = conv_ll2utm.TransformPoint(googleDEM.lon[i],googleDEM.lat[i])

    
    idx = np.where( (grid_e2[1:,1:] > googleDEM.easting[i])  & (grid_e2[:-1,:-1] <= googleDEM.easting[i]) &  \
                    (grid_n2[1:,1:] > googleDEM.northing[i]) & (grid_n2[:-1,:-1] <= googleDEM.northing[i])   )

    if len(idx[0]) != 1: 
        continue
    else:
        terrainMAP_data[idx] = googleDEM.terrain[i]

idx = np.where(terrainMAP_data!=0)
x = grid_e2[idx]
y = grid_n2[idx]
z = terrainMAP_data[idx]

interp = scipy.interpolate.Rbf(x, y, z, function='multiquadric')
terrainMAP_interp = np.array( [interp(xi,yi) for xi,yi in zip(grid_e.flatten(), grid_n.flatten()) ] ).reshape(grid_e.shape)


gcps_world_px = np.zeros([gcps_world.shape[0],2],dtype=np.int)
for icf in range(gcps_world.shape[0]):
    idx = np.where( (gcps_world.easting[icf]>=grid_e[:-1,:-1]) & (gcps_world.easting[icf]<grid_e[1:,1:]) &\
                    (gcps_world.northing[icf]>=grid_n[:-1,:-1]) & (gcps_world.northing[icf]<grid_n[1:,1:])  )
    if len(idx[0])!=1:
        pdb.set_trace()
    gcps_world_px[icf,:] = (idx[1][0], idx[0][0]) 


x = terrainMAP_interp[gcps_world_px[:,0],gcps_world_px[:,1]]
y = gcps_world.height
slope, intercept, r_value, p_value, std_err = stats.linregress(x,y)

ax = plt.subplot(121)
extent = (grid_e.min(),grid_e.max()+dx,grid_n.min(),grid_n.max()+dy)
ax.imshow(np.ma.masked_where(terrainMAP_interp==0,terrainMAP_interp).T,origin='lower',extent=extent)
ax.scatter(gcps_world.easting,gcps_world.northing,c='k')
ax = plt.subplot(122)
ax.scatter(terrainMAP_interp[gcps_world_px[:,0],gcps_world_px[:,1]],gcps_world.height, c='k')
xx = np.linspace(x.min(),x.max(),10)
ax.plot(xx,xx*slope+intercept,c='g')
plt.draw()
plt.pause(0.001)



terrainMAP_interp_bias_correct = slope*terrainMAP_interp + intercept

np.save(filename_DEM.split('.')[0],terrainMAP_interp_bias_correct)
