from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
import numpy as np
import matplotlib as mpl
import shapefile
from osgeo import gdal,osr,ogr
import matplotlib.pyplot as plt
import pdb 
from PIL import Image, ImageDraw
import cv2 
from scipy import interpolate,ndimage
import scipy 
from matplotlib import cm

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


#######################################################################
def UTMZone(lon, lat):
    return int(old_div((lon + 180), 6)) + 1 


#######################################################################
def smooth_peninsula(img,kernel_size,max_iteration=1):
    max_img = img.max()
    data = old_div(np.array(img),max_img)
    idx = np.where(data!=0)
    data[idx] = 1
    data_in = np.copy(data)

    kk = 1
    kernel = np.ones([2*kk+1,2*kk+1])
    nbre_pixel_removed = 0
    for ii in range(max_iteration):
        
        idx = np.where(data == 1)

        for (i,j) in zip(idx[0],idx[1]):
            conv = kernel * data[i-kk:i+kk+1,j-kk:j+kk+1]
            
            #conv[kk+1,kk+1] = 0
            #s = [[1,1,1], \
            #     [1,1,1], \
            #     [1,1,1]] # for diagonal
            #labeled, num_cluster = ndimage.label(conv, structure=s )
            
            #if num_cluster > 1:
            #    plt.imshow(conv.T,origin='lower',interpolation='nearest')
            #    plt.show()
            #    pdb.set_trace()
            #    data[i,j] = 0
           
            idx = np.where(conv == 0)
            if len(idx[0])>=5 : 
                #plt.imshow(conv.T,origin='lower',interpolation='nearest')
                #plt.show()
                #pdb.set_trace()
                data[i,j] = 0
        idx = np.where( (data==0) & (data_in==1) )
        if len(idx[0]) == nbre_pixel_removed:
            break
        nbre_pixel_removed = len(idx[0])
        
    idx = np.where( (data==0) & (data_in==1) )
    data[idx] = 2

    #plt.imshow(data.T,origin='lower',interpolation='nearest')
    #plt.show()

    return np.array(data * max_img,dtype=np.uint8)


##########################################
if __name__ == '__main__':
##########################################

    flag_readFile = True

#corner_quality_flag could be selected by the algo when checking for the size of the box around the plot
#and comparing it with the size of the mask

    dir_inout = '/home/paugam/2014_SouthAfrica/Postproc/Shabeni3/Instruments_Location/plot/'
    id_ctr_to_select = 1
    corner_quality_flag = .5

    #dir_inout = '/home/paugam/2014_SouthAfrica/Postproc/Shabeni1/Instruments_Location/plot/'
    #id_ctr_to_select = 2
    #corner_quality_flag = .2

    resolution = .5
    contour_file = dir_inout + 'Area_gen'


#load shape file
    ctr = shapefile.Reader(contour_file)
    fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
    idx_name = np.where(fields_name == 'Comment')[0] - 1

    records = ctr.shapeRecords() #will store the geometry separately


#get the center of the contour
###########################
    id_ctr=1
    for i, (record,shape) in enumerate(zip(ctr.records(),ctr.shapes())):
        if 'plot' in record[idx_name]:
            if id_ctr != id_ctr_to_select:
                id_ctr+=1
                continue   
            pts        = shape.points #will show you the points of the polygon
            alts       = shape.z
            print('nbre pts in contour ', record[idx_name] ,': ', len(pts))
            pt_ref =  [np.dstack(pts)[0][0].mean(),np.dstack(pts)[0][1].mean()]


#tools for conversion to UTM
############################
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    utm.SetUTM(UTMZone( *pt_ref))
    conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
    conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)

#transform it to UTM
####################
    pt_utm_ref = conv_ll2utm.TransformPoint(pt_ref[0],pt_ref[1],0)


#define the grid
################
    resolution, grid_e, grid_n  = defineGrid(pt_utm_ref[0],pt_utm_ref[1],box_size=700.,res = resolution)


#extract plot contour and height from gps file
##############################################
    if flag_readFile:
        plotcontour = np.zeros_like(grid_e)
        height      = np.zeros_like(grid_e)
        id_ctr=1
        for i, (record,shape) in enumerate(zip(ctr.records(),ctr.shapes())):
            if 'plot' in record[idx_name]:
                if id_ctr != id_ctr_to_select:
                    id_ctr+=1
                    continue
                pts        = shape.points #will show you the points of the polygon
                alts        = shape.z

                for pt,alt in zip(pts,alts):
                    pt_utm = conv_ll2utm.TransformPoint(pt[0],pt[1],alt)
                    idx = np.where( (np.abs(grid_e-pt_utm[0])<.5*resolution) & (np.abs(grid_n-pt_utm[1])<.5*resolution) )
                    #print pt_utm, idx
                    plotcontour[idx] = 1
                    height[idx] = alt
        
        np.save('./workArray',[plotcontour,height])
    else:
        plotcontour,height = np.load('./workArray.npy')


#select point along the contour to form a closed contour
########################################################
    idx = np.where(plotcontour==1)
    pts_ctr = list(zip(grid_e[idx],grid_n[idx])) 
    tree_neighbour = scipy.spatial.cKDTree(pts_ctr) # all point tree

    if flag_readFile:
        point_here = pts_ctr[0]
        polygon = []
        polygon_id = []
        flag_fuckIT = True
        while (len(polygon) < len(pts_ctr)) | (flag_fuckIT):
            
            pt_not_found = True
            kk = 3
            while pt_not_found:
                if kk == 20 : 
                    pt_not_found = False
                    flag_fuckIT = False
                    break
                d, inds = tree_neighbour.query(point_here, k = kk)            
                idx = np.where( (d>0) & ([ind not in polygon_id for ind in inds]) )
                if len(idx[0]>0):
                    pt_not_found = False
                else:
                    kk += 1 
            if not flag_fuckIT : 
                break
            idx_ = d[idx].argmin()
            poly_id = inds[idx[0][idx_]]
            polygon_id.append(poly_id)
            
            idx2 = np.where( (np.abs(grid_e-pts_ctr[poly_id][0])<.5*resolution) & (np.abs(grid_n-pts_ctr[poly_id][1])<.5*resolution) )
            
            polygon.append(tuple([idx2[0][0],idx2[1][0]]))
            point_here = pts_ctr[poly_id]
        
        np.save('./workArray2',[polygon,polygon_id,poly_id])

    else:

        polygon,polygon_id,poly_id = np.load('./workArray2.npy')


#form a mask
############
    width_, height_ = plotcontour.shape
    img = Image.new('L', (width_, height_), 0)
    ImageDraw.Draw(img).polygon(polygon, outline=1, fill=1)
    mask = 255*np.array(img,dtype=np.uint8).T

#smootht the edge
#################
    mask = smooth_peninsula(mask,3,max_iteration=5)

#interpolate height
###################
    y,x = np.meshgrid(np.arange(height.shape[0]),np.arange(height.shape[1]))
    idx =  np.where(height != 0)
    coord_pts     = np.vstack((idx[0], idx[1])).T    
    data          = height[idx]
    height_interpolated = interpolate.griddata(coord_pts , data, (x,y), \
                                                 fill_value=-999, method='nearest')

#select possible corners
########################
    corners = cv2.goodFeaturesToTrack(mask,25,corner_quality_flag,10,blockSize=10)
    corners = np.int0(corners)

#plt.imshow(mask.T,origin='lower',interpolation='nearest',cmap=cm.Greys)
#for corner in corners:
#    y,x = corner.ravel()
#    plt.scatter(x,y,c='w',s=80)


#select the four corners of the plot
####################################
    idx_ref = np.where( (np.abs(grid_e-pt_utm_ref[0])<.5*resolution) & (np.abs(grid_n-pt_utm_ref[1])<.5*resolution) )
    idx_ref = tuple([idx_ref[0][0],idx_ref[1][0]])

    distance_2_refpt = np.zeros_like(grid_e)
    for corner in corners:
        y,x = corner.ravel()
        distance_2_refpt[x,y] = np.sqrt((x-idx_ref[0])**2+(y-idx_ref[1])**2)


#divide image in four area split by axes of best rectangle covering the plot
    dummy = np.copy(mask) 
    _, thresh = cv2.threshold(dummy,1,255,cv2.THRESH_BINARY)
    img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cnt = contours[0]
    x,y,w,h = cv2.boundingRect(cnt)

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.int0(box)

    four_corner = np.zeros_like(mask)
    for i_pt, pt in enumerate(box):
        four_corner[pt[1],pt[0]] = i_pt + 1

#fill up four_corner
    y,x = np.meshgrid(np.arange(four_corner.shape[0]),np.arange(four_corner.shape[1]))
    idx =  np.where(four_corner != 0)
    coord_pts     = np.vstack((idx[0], idx[1])).T    
    data          = four_corner[idx]
    four_corner = interpolate.griddata(coord_pts , data, (x,y), \
                                                 fill_value=-999, method='nearest')


#plot results
#############
    idx_corners = []
    for i_corner in range(1,5):
        idx = np.where( (four_corner==i_corner) )
        x, y = np.where( distance_2_refpt == distance_2_refpt[idx].max())
        idx_corners.append( tuple([x,y]) )

    window_size = 100
    for i_corner in range(1,5):
        
        i_min = idx_corners[i_corner-1][0]-window_size
        i_max = idx_corners[i_corner-1][0]+window_size+1
        j_min = idx_corners[i_corner-1][1]-window_size
        j_max = idx_corners[i_corner-1][1]+window_size+1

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
        mpl.rcParams['figure.subplot.left'] = .0
        mpl.rcParams['figure.subplot.right'] = 1
        mpl.rcParams['figure.subplot.top'] = 1
        mpl.rcParams['figure.subplot.bottom'] = 0
        mpl.rcParams['figure.subplot.hspace'] = 0.1
        mpl.rcParams['figure.subplot.wspace'] = 0.2
        fig = plt.figure()
        ax = plt.subplot(111)
        ax.imshow(mask[i_min:i_max,j_min:j_max].T,origin='lower',interpolation='nearest',cmap=cm.Greys)
        ax.imshow(np.ma.masked_where(mask==255,four_corner)[i_min:i_max,j_min:j_max].T,origin='lower',interpolation='nearest')
        ax.scatter(window_size,window_size,c='g',s=60)
        fig.savefig(dir_inout+'plotCornerLocation_zoom_corner_{:1d}.png'.format(i_corner))
        #plt.show()


#save result in shapefile
#########################
    point_file = dir_inout + 'Point_ge'
#load shape file
    sf = shapefile.Reader(point_file)

#create new shapefile
    w = shapefile.Writer(shapeType=11) # point with height
    for field in sf.fields:
        if (field[0] == 'Comment') | (field[0] == 'Latitude') | (field[0] == 'Longitude') | (field[0] == 'GNSS_Heigh')  :
            w.field(*field)

#keep existing point
    for rec_sf,shape in zip(sf.records(),sf.shapes()):
        
        height   = shape.z[0]
        longitude, latitude =  shape.points[0]

        rec = []
        for field in w.fields:
            if field[0] == 'Comment':
                rec.append(rec_sf[idx_name])
            if field[0] == 'Latitude':
                rec.append('{:.10f}'.format(latitude))
            if field[0] == 'Longitude':
                rec.append('{:.10f}'.format(longitude))
            if field[0] == 'GNSS_Heigh':
                rec.append(height)
        w.point(longitude,latitude,height)
        w.record(*rec) 


#add plotcorner
    for i_corner, idx_corner in enumerate(idx_corners):
        easting  = grid_e[idx_corner][0]
        northing = grid_n[idx_corner][0]
        height   = height_interpolated[idx_corner][0]

        longitude, latitude, _=  conv_utm2ll.TransformPoint(easting,northing)

        rec = []
        for field in w.fields:
            if field[0] == 'Comment':
                rec.append('cornerPlot_{:02d}'.format(i_corner+1))
            if field[0] == 'Latitude':
                rec.append('{:.10f}'.format(latitude))
            if field[0] == 'Longitude':
                rec.append('{:.10f}'.format(longitude))
            if field[0] == 'GNSS_Heigh':
                rec.append(height)

        w.point(longitude,latitude,height)
        w.record(*rec) 
        

    w.save( dir_inout + 'Point_ge_ronan') 

