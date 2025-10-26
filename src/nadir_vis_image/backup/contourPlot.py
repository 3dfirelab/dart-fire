'''
create the contour of the plot using the differnetial GPS data
The idea was to use this to georeference the image, 
however it is relatively difficult to extract matching contour from the image.
the georeferencing of the visible is made with the corner of the plot only

The mask is for now only use to in geoRef_RefImage.py to find the corner of the plot

'''

import shapefile
from osgeo import gdal,osr,ogr
import pdb 
import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
#from matplolib import nxutils

from PIL import Image, ImageDraw




#######################################################################
def UTMZone(lon, lat):
    return int((lon + 180) / 6) + 1 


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

    nx =  int( round( (max_e - min_e)/dxy) ) + 1
    ny =  int( round( (max_n - min_n)/dxy) ) + 1
    
    grid_e = np.arange(nx)*dxy + min_e 
    grid_n = np.arange(ny)*dxy + min_n
    xv, yv = np.meshgrid(grid_e, grid_n)

    return xv, yv

####################################################
def point_in_poly(x,y,poly):

    n = len(poly)
    inside = False

    p1x,p1y = poly[0]
    for i in range(n+1):
        p2x,p2y = poly[i % n]
        if y > min(p1y,p2y):
            if y <= max(p1y,p2y):
                if x <= max(p1x,p2x):
                    if p1y != p2y:
                        xints = (y-p1y)*(p2x-p1x)/(p2y-p1y)+p1x
                    if p1x == p2x or x <= xints:
                        inside = not inside
        p1x,p1y = p2x,p2y

    return inside


#load shape file
ctr = shapefile.Reader('./contourPlot/R082610A/Area_gen')
records = ctr.shapeRecords() #will store the geometry separately
#read a firest time just to get 1 point 
#to use in the conversion to CTM for the zone
###########################
for record in records:
    pts        = record.shape.points #will show you the points of the polygon
    attributes = record.record       #will show you the attributes
    print attributes[0]

#tools for conversion to UTM
############################
wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
utm = osr.SpatialReference()
utm.SetWellKnownGeogCS( 'WGS84' )
utm.SetUTM(UTMZone(*pts[0]))
conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
conv_utm2ll = osr.CoordinateTransformation(utm,wgs84) 

#conversion to utm of the last contour to set up the grid
#########################################################
pts_utm = np.zeros([2,len(pts)])
for i,pt in enumerate(pts):
    pts_utm[:,i] = (conv_ll2utm.TransformPoint(*pt)[:2] )
center = [pts_utm[0,:].mean(), pts_utm[1,:].mean()]

dx = .5
grid_e, grid_n = defineGrid(center[0],center[1],box_size=700.,res = dx)
grid_e_, grid_n_ = grid_e.flatten(), grid_n.flatten()
grid_pts = np.vstack((grid_e_,grid_n_)).T

plotmask = np.zeros(grid_e.shape) 
for i, record in enumerate(records):
    pts        = record.shape.points #will show you the points of the polygon
    attributes = record.record       #will show you the attributes
   
    print  attributes[0], len(pts)

    pts_utm = []
    for ii, pt in enumerate(pts):
        pts_utm.append(list(conv_ll2utm.TransformPoint(*pt)[:2]))

    # polygon = [(x1,y1),(x2,y2),...] or [x1,y1,x2,y2,...]
    width, height = plotmask.shape
    polygon =[ tuple( np.array(np.round((np.array(pt)-np.array(center))/dx,0) + .5*np.array([width, height]),dtype=np.int) ) for pt in pts_utm ]

    img = Image.new('L', (width, height), 0)
    ImageDraw.Draw(img).polygon(polygon, outline=i+1, fill=i+1)
    mask = np.array(img)

    idx=np.where(mask != 0)
    plotmask[idx] = mask[idx]

roadmask = np.zeros(plotmask.shape)
idx = np.where(plotmask == 1)
roadmask[idx] =1
np.save('./roadMask_skukuza6',roadmask)
plt.imshow(plotmask,interpolation='nearest')
plt.show()

