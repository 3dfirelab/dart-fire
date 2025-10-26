import shapefile
from osgeo import gdal,osr,ogr
import pdb 
import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
#from matplolib import nxutils
import matplotlib.cm as cm
from PIL import Image, ImageDraw
import cv2
import os
import sys
import shutil

sys.path.append('../')
import cornerFirePicker as cFP



reload(cFP)

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d) 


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

    return xv.T, yv.T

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

#####################################
if __name__ == '__main__':
#####################################

    ask_for_gps_corner   = False  #if False, use file present in the root_postproc dir
    ask_for_pixel_corner = False
    create_grid = True
    dx = 1.
    domain_size = 550. 

    fireName = 'Skukuza4'
    #root = '/mnt/discE/KNP14/'
    root = '/home/paugam/2014_SouthAfrica/'
    
    if fireName == 'Skukuza6':
        use_dgps_cf_location = False  #if False use corner plot
        imageRef = 'GOPR2875.JPG'
        root_data_in = '26th/burn1/'
        shapeFile_point = 'R082610A/Point_ge'
        shapeFile_area = 'R082610A/Area_gen'
    elif fireName == 'Skukuza4':
        use_dgps_cf_location = True  #if True use corner fire
        imageRef = 'GOPR5218.JPG'
        root_data_in = '26th/burn2/'
        shapeFile_point = 'point/Point_ge'
        shapeFile_area  = 'contour/Area_gen'
    else:
        print 'wrong fireName def = ', fireName
        
    root_data = root + root_data_in
    root_postproc = root + 'Postproc/'+fireName+'/'
    path_vis  = root_data + 'helicopter_gopro/'

    out_dir = root_postproc + 'visible/'
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)

    imageRef = path_vis + imageRef
    if create_grid:
        ask_for_pixel_corner = True

    #########################
    ## create/load the grid
    #########################
    if create_grid: 
        #load shape file
        ctr = shapefile.Reader(root_postproc + 'contourPlot/'+shapeFile_area)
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

        grid_e, grid_n = defineGrid(center[0],center[1],box_size=domain_size,res = dx)
        grid_e_, grid_n_ = grid_e.flatten(), grid_n.flatten()
        ax=plt.subplot(111)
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

            pdb.set_trace()

            img = Image.new('L', (width, height), 0)
            ImageDraw.Draw(img).polygon(polygon, outline=i+1, fill=i+1)
            mask = np.array(img)

            idx=np.where(mask != 0)
            plotmask[idx] = mask[idx]

        roadmask = np.zeros(plotmask.shape)
        idx = np.where(plotmask == 1)
        roadmask[idx] =1

        np.save(root_postproc + 'plotMask_'+fireName,[grid_e, grid_n,plotmask.T])

    else:
        grid_e, grid_n,plotmask = np.load(root_postproc + 'plotMask_'+fireName+'.npy')
        roadmask = np.zeros(plotmask.shape)
        idx = np.where(plotmask == 1)
        roadmask[idx] =1
    
    
    ###################
    #load control point
    ###################
    if not use_dgps_cf_location: # use corner of the plot to georef ref image
        if ask_for_gps_corner:
            fig = plt.figure(figsize=(15,10))
            ax=plt.subplot(111)
            ax.imshow(roadmask,interpolation='nearest',cmap=cm.get_cmap('Greys'))
            line, = ax.plot([0],[0],linestyle='None', marker='+', color='r', markersize=20)
            nx,ny = roadmask.shape
            ax.set_ylim(150,450)
            ax.set_xlim(100,500)
            cFP.cornerFirePicker(line,fireName,'',suffix='cplotCoord',outdir=root_postproc)
            plt.show()
            dst_pts= np.load(root_postproc+'cplotCoord_'+fireName+'.npy')     
        else:
            print 'load cf location'
            dst_pts = np.load(root_postproc+'cplotCoord_'+fireName+'.npy')     

    else:
        if ask_for_gps_corner:

            #load the location of the corner fire
            #####################################
            #get first the name of the cf. it must match the order of the cf in the cornerFireLocator
            f = open(root_postproc+'contourPlot/cornerFire_Name.txt','r')
            cf_name = np.array([line.rstrip() for line in f.readlines()])
            f.close()

            cf_gps_ll = np.zeros([2,4])
            cf_gps_utm = np.zeros([2,4])
            ctr = shapefile.Reader(root_postproc+'contourPlot/'+shapeFile_point)
            records = ctr.shapeRecords() #will store the geometry separately
            for record in records:
                pts        = record.shape.points #will show you the points of the polygon
                attributes = record.record       #will show you the attributes
                if len(attributes) > 1: 
                    attributes = attributes[1]
                else:
                    attributes = attributes[0]

                print attributes
                print pts
                print '--'
                
                idx = np.where( cf_name == attributes)
                if len(idx[0]) == 1:
                    cf_gps_ll[:,idx[0][0]] =  pts[0]    

            #conversion to utm
            utm.SetUTM(UTMZone(*cf_gps_ll[:,0]))
            conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
            conv_utm2ll = osr.CoordinateTransformation(utm,wgs84) 
            for i in range(cf_gps_ll.shape[1]):
                cf_gps_utm[:,i] = conv_ll2utm.TransformPoint(*cf_gps_ll[:,i])[:2] 
            
            #conversion to the grid
            dst_pts = np.zeros(cf_gps_utm.shape)
            for i in range(cf_gps_utm.shape[1]):
                tmp = ((cf_gps_utm[0,i]-grid_e)**2 + (cf_gps_utm[1,i]-grid_n)**2)
                idx  = np.where( tmp == tmp.min() )
                dst_pts[:,i] = [idx[0],idx[1]]    

            plt.imshow(roadmask)
            for i in range(cf_gps_utm.shape[1]):
                plt.scatter(dst_pts[0,i],dst_pts[1,i])            
            plt.show()
            pdb.set_trace()

            np.save(root_postproc+'cfCoord_'+fireName+'.npy',dst_pts)

        else:
            dst_pts= np.load(root_postproc+'cfCoord_'+fireName+'.npy')     


    ######################################
    # cornerPlot location on the ref image
    ######################################
    img = cv2.imread(imageRef)
    if ask_for_pixel_corner:
        ny,nx = img.shape[:2]

        fig = plt.figure(figsize=(15,10))
        ax = fig.add_subplot(111)
        ax.set_title('click to build line segments')
        ima = ax.imshow(img,origin='lower')
        line, = ax.plot([0],[0],linestyle='None', marker='+', color='r', markersize=20)
        ax.set_xlim(0,nx-1)
        ax.set_ylim(ny-1,0)
        #line, = ax.plot([0], [0])  # empty line
        linebuilder = cFP.cornerFirePicker(line,fireName,imageRef,suffix='cfPixel',outdir=root_postproc)
        plt.show()
        src_pts = np.load(root_postproc+'cfPixel_'+fireName+'_'+os.path.basename(imageRef).split('.')[0]+'.npy')     
    else:
        src_pts = np.load(root_postproc+'cfPixel_'+fireName+'_'+os.path.basename(imageRef).split('.')[0]+'.npy')    


    #get homography matrix for georefernecing ref image
    src_pts_in = np.dstack((src_pts[0,:]-1,src_pts[1,:]-1))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
    dst_pts_in = np.dstack((dst_pts[0,:]-1,dst_pts[1,:]-1))
    dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)

    M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)

    h,w = img.shape[:2]
    pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
    dst = cv2.perspectiveTransform(pts,M)

    img_geo = np.zeros([grid_e.shape[0],grid_e.shape[1],3])
    for i_band in range (3): 
        img_geo[:,:,i_band] = cv2.warpPerspective(img[:,:,i_band], M, (grid_e.shape[1],grid_e.shape[0]),borderValue=0).T
    
    #save matrix M
    np.save(root_postproc+'./homographyMatrix_GeoRef_'+os.path.basename(imageRef).split('.')[0],M)

    plt.imshow(img_geo[:,:,0].T,origin='lower')
    plt.show()

