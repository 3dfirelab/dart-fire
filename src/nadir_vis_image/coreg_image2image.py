from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import map
from builtins import range
from past.utils import old_div
import numpy as np
import cv2
import socket
import matplotlib as mpl
#mpl.use('Agg')
from matplotlib import pyplot as plt
import glob
import os
import multiprocessing
import pdb
import sys
from PIL import Image
from PIL.ExifTags import TAGS
import datetime
import subprocess
import shutil
import struct
import asciitable
import imp
sys.path.append('./correlation-master/')
import correlation
from skimage.measure import structural_similarity as ssim_here
from matplotlib import cm
from osgeo import gdal,osr,ogr
import matplotlib.image as mpimg
from scipy import io,ndimage,stats,signal,optimize 
import math 
from mpl_toolkits.axes_grid1 import make_axes_locatable

#homebrewed
sys.path.append('../')
import cornerFirePicker as cFP
import fireScene2D as fS2D
'''
coreg image 2 image
tested on kno14s4, it diverges when homography matrix are meltiplied.
may be we could add some optimization to correct for the divergence.
'''
#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)

#################################################
def warpImage(img1,          img_ref,                   \
              img1_ir = None,img_ir_ref = None,         \
              img_backgrd = None,                       \
              mask_plume_img=None, mask_plume_ref=None  ):

    MIN_MATCH_COUNT = 10
    FLANN_INDEX_KDTREE = 0
    flag_versionCode = 'new'

    index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
    search_params = dict(checks = 50)

    #Visible
    #-------
    sift = cv2.xfeatures2d.SIFT_create()

    # find the keypoints and descriptors with SIFT
    #print '@1'
    kp1_vis, des1_vis = sift.detectAndCompute(img1,None)
    #print '@2'
    kp2_vis, des2_vis = sift.detectAndCompute(img_ref,None)

    if flag_versionCode == 'old':
        #print '@3'
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        #print '@4'
        matches_vis = flann.knnMatch(des1_vis,des2_vis,k=2)
        #print '@5'
    else:  
        bf_vis = cv2.BFMatcher()
        matches_vis = bf_vis.knnMatch(des1_vis,des2_vis, k=2)

    # store all the good matches as per Lowe's ratio test.
    good_vis = []
    for m,n in matches_vis:
        if m.distance < 0.8*n.distance:
            good_vis.append(m)
        
    if mask_plume_img is not None: # filter out point selected in the plume
        nbre_pt_removed = 0
        #ax = plt.subplot(121)
        #ax.imshow(np.transpose(img1,(1,0,2)),origin='lower')
        #bx = plt.subplot(122)
        #bx.imshow(np.transpose(img_ref,(1,0,2)),origin='lower')
        index_to_remove = []; index_to_keep = []
        for ii in range(len(good_vis)):
            #pdb.set_trace()
            idx_src = kp1_vis[good_vis[ii].queryIdx].pt; idx_src = (np.int(np.round(idx_src[1])),np.int(np.round(idx_src[0])))
            idx_dst = kp2_vis[good_vis[ii].trainIdx].pt; idx_dst = (np.int(np.round(idx_dst[1])),np.int(np.round(idx_dst[0])))
            
            if (mask_plume_img[idx_src] == 1) | (mask_plume_ref[idx_dst] == 1):
                index_to_remove.append(ii)
                nbre_pt_removed +=1
            else:
                index_to_keep.append(ii)
                #ax.scatter(idx_src[0],idx_src[1],facecolors='none',edgecolor='r',s=80)
                #bx.scatter(idx_dst[0],idx_dst[1],facecolors='none',edgecolor='g',s=80)

        #print 'remove ', nbre_pt_removed, ' points'
        good_vis = [good_vis[ii] for ii in index_to_keep]

        #plt.show()
        #pdb.set_trace()

    #IR
    #-------
    if img1_ir is not None:
        sift_ir = cv2.xfeatures2d.SIFT_create()

        # find the keypoints and descriptors with SIFT
        #print '@1'
        kp1_ir, des1_ir = sift_ir.detectAndCompute(img1_ir,None)
        #print '@2'
        kp2_ir, des2_ir = sift_ir.detectAndCompute(img_ir_ref,None)
        
        if flag_versionCode == 'old':
            #print '@3'
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            #print '@4'
            matches_ir = flann.knnMatch(des1_ir,des2_ir,k=2)
            #print '@5'
        else:  
            bf_ir = cv2.BFMatcher()
            matches_ir = bf_ir.knnMatch(des1_ir,des2_ir, k=2)

        # store all the good matches as per Lowe's ratio test.
        good_ir = []
        for m,n in matches_ir:
            if m.distance < 0.8*n.distance:
                good_ir.append(m)


    else:
        good_ir = []; kp1_ir=''; kp2_ir=''


    #background image
    #-------
    if img_backgrd is not None:
        sift_bck = cv2.xfeatures2d.SIFT_create()

        # find the keypoints and descriptors with SIFT
        #print '@1'
        kp1_bck, des1_bck = sift_bck.detectAndCompute(img1,None)
        #print '@2'
        kp2_bck, des2_bck = sift_bck.detectAndCompute(img_backgrd,None)
        
        if flag_versionCode == 'old':
            #print '@3'
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            #print '@4'
            matches_bck = flann.knnMatch(des1_bck,des2_bck,k=2)
            #print '@5'
        else:  
            bf_bck = cv2.BFMatcher()
            matches_bck = bf_bck.knnMatch(des1_bck,des2_bck, k=2)

        # store all the good matches as per Lowe's ratio test.
        good_bck = []
        for m,n in matches_bck:
            if m.distance < 0.8*n.distance:
                good_bck.append(m)
    else:
        good_bck = []; kp1_bck=''; kp2_bck=''


    good = good_vis + good_ir + good_bck
    kp1_all  = [kp1_vis]*len(good_vis) + [kp1_ir]*len(good_ir) + [kp1_bck]*len(good_bck)
    kp2_all  = [kp2_vis]*len(good_vis) + [kp2_ir]*len(good_ir) + [kp2_bck]*len(good_bck)

    print(len(good_vis), len(good_ir), len(good_bck), end=' ') 

    if len(good)>MIN_MATCH_COUNT:
        #print '  nbre match Point = ', len(good)
        src_pts = np.float32([ kp1[m.queryIdx].pt for m,kp1 in zip(good,kp1_all) ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp2[m.trainIdx].pt for m,kp2 in zip(good,kp2_all) ]).reshape(-1,1,2)

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
        try:
            matchesMask = mask.ravel().tolist()
        except AttributeError:
            print('Homography matrix not found', end=' ')
            return   [[-999.]], None, None 
    else:
        print("Not enough matches are found - %d/%d" % (len(good),MIN_MATCH_COUNT), end=' ')
        matchesMask = None

        return   [[-999.]] , None, None

    if False:
        img1_coreg = np.zeros(img1.shape)
        for i_band in range (3):
            img1_coreg[:,:,i_band] = cv2.warpPerspective(img1[:,:,i_band], M, (img1.shape[1],img1.shape[0]),borderValue=0)
        plt.figure()
        ax = plt.subplot(121)
        ax.imshow(img_ref)
        ax = plt.subplot(122)
        ax.imshow(img1_coreg)
        plt.show()

    return  M, src_pts, dst_pts


###################################################
def coreg_ir_vis(gcp_file):
    
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(gcp_file)

    src_pts = np.array([data['col3'],data['col4']]) 
    dst_pts = np.array([data['col1'],data['col2']])
    #get homography matrix for georefernecing ref image
    src_pts_in = np.dstack((src_pts[0,:]-1,src_pts[1,:]-1))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
    dst_pts_in = np.dstack((dst_pts[0,:]-1,dst_pts[1,:]-1))
    dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)

    M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)

    return M


###################################################
def georef_Ref_image(img_ref, src_pts, utm_pts, grid_e, grid_n):

    dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]

    #cornerPlot location on the grid
    dst_pts = np.zeros(src_pts.shape)
    for i, pt in enumerate(zip(utm_pts[0],utm_pts[1])):
        idx = np.where( (np.abs(grid_e-pt[0])<old_div(dx,2)) & (np.abs(grid_n-pt[1])<old_div(dy,2)) )
        dst_pts[:,i] = [idx[0],idx[1]]
    mm = np.copy(dst_pts)

    #get homography matrix for georefernecing ref image
    src_pts_in = np.dstack((src_pts[0,:]-1,src_pts[1,:]-1))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
    dst_pts_in = np.dstack((dst_pts[0,:],dst_pts[1,:]))
    dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)

    M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)

    #h,w = img_ref.shape[:2]
    #pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
    #dst = cv2.perspectiveTransform(pts,M)

    img_geo = np.zeros([grid_e.shape[0],grid_e.shape[1],3])
    for i_band in range (3): 
        img_geo[:,:,i_band] = cv2.warpPerspective(img_ref[:,:,i_band], M, (grid_e.shape[0],grid_e.shape[1]),flags=cv2.INTER_NEAREST,borderValue=0).T

    #plt.imshow(img_ref,interpolation='nearest')
    #plt.show()
    #plt.imshow(img_geo,interpolation='nearest')
    #plt.show()
    #pdb.set_trace()

    return M, img_geo
    

###################################
def geoRef_fromgcp(img_filename,img1,grid_e, grid_n,path_instrument,utm_pts): 
    
    #load gcp index 
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(path_instrument+'gcp_'+os.path.basename(img_filename).split('.')[0]+'.pts')
    ij_pts = np.array([data['col1'],data['col2']])
    
    #georef image
    M_geoRef, img_geoRef = georef_Ref_image(img1, ij_pts, utm_pts, grid_e, grid_n)
    img_ref = np.array(img_geoRef,dtype=np.uint8)
    
    #put coutour to zero
    #get zone with valid pixel
    dummy = np.zeros([img_ref.shape[0],img_ref.shape[1]], dtype=np.uint8)
    idx_image = np.where(cv2.cvtColor(np.uint8(img_ref), cv2.COLOR_BGR2GRAY)>0)
    dummy[idx_image] = 1 
    _, thresh = cv2.threshold(dummy,0,2,cv2.THRESH_BINARY)
    img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    cnt = contours[0].reshape(contours[0].shape[0],contours[0].shape[2])
    window=2
    for idx in cnt:
        for ii in np.arange(-window,window):
            for jj in np.arange(-window,window):
                dummy[idx[1]+ii  ,idx[0]+jj  ] = 2        
    idx_cnt = np.where(dummy==2)# extended border
    for i_band in range(3):
        for idx in zip(idx_cnt[0],idx_cnt[1]):
            img_ref[idx[0],idx[1],i_band]=0

    return M_geoRef, img_ref


####################################################
def warp_ir(img_filename, path_ir, M_corReg_ir_vis, M_geoRef, img_geo ): 
    img_ir = cv2.imread(path_ir+os.path.basename(img_filename))
    M = np.dot(M_geoRef,M_corReg_ir_vis)
    img_ir_geo = np.zeros_like(img_geo)
    for i_band in range(3):
        img_ir_geo[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M, \
                                                     (img_geo.shape[1],img_geo.shape[0]),flags=cv2.INTER_NEAREST,borderValue=0).T
    return img_ir_geo


#####################################################
def mse_here(imageA, imageB,mask=None):
	# the 'Mean Squared Error' between the two images is the
	# sum of the squared difference between the two images;
	# NOTE: the two images must have the same dimension
        if mask is None: 
            err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
	    err /= float(imageA.shape[0] * imageA.shape[1])
	else:
            err = np.sum((imageA[mask] - imageB[mask]) ** 2)
	    err /= float(len(imageA[mask]))

	# return the MSE, the lower the error, the more "similar"
	# the two images are
	return err


#####################################################
def plot_image(image,filename):
    fig = plt.figure(figsize=(10,10))
    mpl.rcdefaults()
    ax = plt.subplot(111)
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
    mpl.rcParams['figure.subplot.right'] = 1.
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.2
    ax.imshow(np.transpose(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),(1,0,2)),origin='lower')
    fig.savefig(filename,dpi=old_div(image.shape[0],10))
    plt.close(fig)
    return 0


#####################################################
def load_image(filename):
    image = np.array(np.transpose(mpimg.imread(filename)[::-1],(1,0,2)))
    return np.array( 255. / image.max() * image ,dtype=np.uint8)

#####################################################
def compute_similarity(img1, img2 ):
   
    img1_ = cv2.cvtColor(np.uint8(img1), cv2.COLOR_BGR2GRAY)
    img2_ = cv2.cvtColor(np.uint8(img2), cv2.COLOR_BGR2GRAY)

    #compute mse
    idx_match = np.where( (img1_>0) & (img2_>0) )
    mse_ = mse_here(img1_, img2_, mask=idx_match)
  
    #get zone with valid pixel
    dummy = np.zeros(img1_.shape, dtype=np.uint8)
    dummy[idx_match] = 2 
    _, thresh = cv2.threshold(dummy,1,255,cv2.THRESH_BINARY)
    img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cnt = contours[0]
    x,y,w,h = cv2.boundingRect(cnt)

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    j_min=max([np.array(box)[:,0].min(),0])
    j_max=min([np.array(box)[:,0].max(),img1_.shape[1]])
    i_min=max([np.array(box)[:,1].min(),0])
    i_max=min([np.array(box)[:,1].max(),img1_.shape[0]])
    
    #compute structural similarity
    try :
        img1_ssim = img1_[i_min:i_max,j_min:j_max]
        img2_ssim = img2_[i_min:i_max,j_min:j_max]
        ssim_ = ssim_here( img1_ssim,img2_ssim,                            \
                           dynamic_range=img2_ssim.max() - img2_ssim.min() )
    except ValueError:
        print('')
        print(i_min,i_max)
        print(j_min,j_max)
        fig = plt.figure(figsize=(14,8))
        ax=plt.subplot(121)
        ax.imshow(img1_[i_min:i_max,j_min:j_max],cmap=cm.Greys)
        ax.set_title('new')
        ax=plt.subplot(122)
        ax.imshow(img2_[i_min:i_max,j_min:j_max],cmap=cm.Greys)
        ax.set_title('ref')
        plt.show()

        pdb.set_trace()

    return mse_, np.round(ssim_,2)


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


###########################################################
def get_center_Coord_ll(pts):
    return [pts[0,:].mean(), pts[1,:].mean()]


###################################################
if __name__ == '__main__':
###################################################
    
    flag_create_bckgrd   = False
    
    flag_georef          = False
    flag_im2im_no_resume = True

    flag_ros             = True
    flag_use_copy_dir    = True
    flag_load_frames     = False # False used npy array
    flag_map_arrivalTime = False

    pc_name = socket.gethostname()
    if pc_name in ['landlord','kro','palm']:
        root = '/mnt/duvel/Data/FF2/'
    else:
        root = '/home/paugam/Data/FF2/'
    
    path_instrument = root + 'Intruments/'
    path_vis        = root + 'vis/'
    path_vis_raw    = root + 'vis_raw/'
    path_ir         = root + 'ir/'
    path_ir_raw     = root + 'ir_raw/'
   
    if flag_use_copy_dir:
        outDir          = root + 'im2im_copy/'
        outDirImage     = root + 'vis_georef_copy/'
        outDir_ir_Image = root + 'ir_georef_copy/'
    else:
        outDir          = root + 'im2im/'
        outDirImage     = root + 'vis_georef/'
        outDir_ir_Image = root + 'ir_georef/'
    outDirRos = root + 'ros/'

    if (flag_georef) & (not flag_im2im_no_resume):
        if os.path.isdir(outDir)     : shutil.rmtree(outDir)
        if os.path.isdir(outDirImage): shutil.rmtree(outDirImage)
        if os.path.isdir(outDir_ir_Image): shutil.rmtree(outDir_ir_Image)
    ensure_dir(outDir)
    ensure_dir(outDirImage)
    ensure_dir(outDir_ir_Image)
    ensure_dir(outDirRos)
    
    fireName = 'ff2'
    start_image_number = 00#1414
    
    res_grid = .2
    resize_ir_frame_ratio = 10  # 2m grid for the ros diagnostic
    dt_time_line = 5
    time_threshold = 5. # time threshold for arrival time estimation

    #get list of image to process and load ref image
    #-----------------------------------------------
    imgs_filename= np.array(sorted(glob.glob(path_vis+'*.png')))
    imgs_filename_id = []
    for img1_filename in imgs_filename:
        imgs_filename_id.append(int(os.path.basename(img1_filename).split('r-')[-1].split('.')[0]))
    imgs_filename_id = np.array(imgs_filename_id,dtype=np.int)
    imgs_filename_all    = np.copy(imgs_filename)
    imgs_filename_id_all = np.copy(imgs_filename_id)

    idx = np.where(imgs_filename_id >= start_image_number )
    imgs_filename = imgs_filename[idx]
    imgs_filename_id = imgs_filename_id[idx]

    img_ref_filename = imgs_filename[0]
    img_ref_raw = cv2.imread(img_ref_filename)
 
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

    #georeference first image
    #------------------------
    M_geoRef, img_ref = geoRef_fromgcp(img_ref_filename,img_ref_raw,grid_e, grid_n,path_instrument,utm_pts)
    if (flag_georef) & (not flag_im2im_no_resume):
        plot_image(img_ref,outDirImage+os.path.basename(img_ref_filename))

    #coregister ir and vis
    #------------------------
    gcp_file = path_ir_raw+'ir_vis.pts'
    M_corReg_ir_vis = coreg_ir_vis(gcp_file)
    
    #warp ref ir
    img_ir_ref = warp_ir(img_ref_filename, path_ir, M_corReg_ir_vis, M_geoRef, img_ref ) 
    
    #img_ir = cv2.imread(path_ir+os.path.basename(img_ref_filename))
    #M = np.dot(M_geoRef,M_corReg_ir_vis)
    #img_ir_ref = np.zeros_like(img_ref)
    #for i_band in range(3):
    #    img_ir_ref[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M, \
    #                                                 (img_ref.shape[1],img_ref.shape[0]),flags=cv2.INTER_NEAREST,borderValue=0).T
    if (flag_georef) & (not flag_im2im_no_resume):
        plot_image(img_ir_ref,outDir_ir_Image+os.path.basename(img_ref_filename))

    #pdb.set_trace()
    #plt.imshow(np.transpose(img_ref,(1,0,2)),origin='lower',interpolation='nearest')    
    #plt.contour(cv2.cvtColor(img_ir_ref, cv2.COLOR_BGR2GRAY),interpolation='nearest')
    #plt.show()

    #create bckground image
    ##############################
    if flag_create_bckgrd:

        # here the ir background is kept constant

        mask_white_frame = np.load(root+'white_frame_mask_vis.npy')
        #enlarge the mask
        idx = np.where(mask_white_frame==1)
        window=3
        for i,j in zip(idx[0],idx[1]):
            for ii in np.arange(-window,window):
                for jj in np.arange(-window,window):
                    if i+ii > mask_white_frame.shape[0]-1 : break
                    if i+ii < 0                           : break
                    if j+jj > mask_white_frame.shape[1]-1 : break
                    if j+jj < 0                           : break
                    mask_white_frame[i+ii  ,j+jj  ] = 1

        _, img1_ref = geoRef_fromgcp(imgs_filename_all[0],cv2.imread(imgs_filename_all[0]),grid_e, grid_n,path_instrument,utm_pts)
        
        img_backgrd = np.zeros_like(img1_ref)
        nbre_missed_frame = 0
        idx_ = np.arange(1,imgs_filename_all.shape[0],10)
        i_start = 0
        for i, (img1_filename, img1_filename_id) in enumerate( zip(imgs_filename_all[idx_],imgs_filename_id_all[idx_]) ) :
            
            print('backgrd ', os.path.basename(img1_filename), end=' ') 
            sys.stdout.flush()
            img1 = cv2.imread(img1_filename)
            img1_raw = np.copy(img1)
            #remove mask painting
            idx_painting = np.where(mask_white_frame==1)
            for i_band in range(3):
                for i,j in zip(idx_painting[0],idx_painting[1]):
                    img1[i,j,i_band] = 0
          
            #plt.imshow(img1); plt.show()

            M_last, src_pts, dst_pts = warpImage(img1, img1_ref)
            
            if M_last[0][0] == -999.:
                print('  bad') 
                nbre_missed_frame += 1
                if nbre_missed_frame > 10:
                    sys.exit()
                continue

            M = np.copy(M_last)
            
            img1_geo = np.zeros_like(img1_ref)
            img1_raw_geo = np.zeros_like(img1_ref)
            for i_band in range (3): 
                img1_geo[:,:,i_band]    = cv2.warpPerspective(img1[:,:,i_band],    M, (img1_ref.shape[1],img1_ref.shape[0]),flags=cv2.INTER_NEAREST,borderValue=0)
                img1_raw_geo[:,:,i_band]    = cv2.warpPerspective(img1_raw[:,:,i_band],    M, (img1_ref.shape[1],img1_ref.shape[0]),flags=cv2.INTER_NEAREST,borderValue=0)

            if i_start == 0 :
                i_start = 1
                print('')
            else: #check correlation
                
                simularity1, simularity2  = compute_similarity(img1_raw_geo, img1_ref)
                print(simularity1, simularity2, end=' ') 
                
                if simularity2 < .8:
                    print('  bad') 
                    nbre_missed_frame += 1
                    if nbre_missed_frame > 10:
                        sys.exit()
                    continue

                if simularity2 < .91:
                    img1_ref = img1_raw_geo
                print('  ok') 
                nbre_missed_frame = 0

            #populate img_backgrd if fire will plume is not away from the camera
            if img1_filename_id < 600:
                #put coutour of img1 to zero
                #get zone with valid pixel
                
                dummy = np.zeros([img1_geo.shape[0],img1_geo.shape[1]], dtype=np.uint8)
                idx_image = np.where(cv2.cvtColor(np.uint8(img1_geo), cv2.COLOR_BGR2GRAY)>0)
                dummy[idx_image] = 1 
                _, thresh = cv2.threshold(dummy,0,2,cv2.THRESH_BINARY)
                img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                cnt = contours[0].reshape(contours[0].shape[0],contours[0].shape[2])
                window=2
                for idx in cnt:
                    for ii in np.arange(-window,window):
                        for jj in np.arange(-window,window):
                            dummy[idx[1]+ii  ,idx[0]+jj  ] = 2  

                idx_cnt = np.where(dummy==2)# extended border
                dummy = np.copy(img1_geo)
                for i_band in range(3):
                    for idx in zip(idx_cnt[0],idx_cnt[1]):
                        dummy[idx[0],idx[1],i_band]=0
                idx_new = np.where((dummy>0)&(img_backgrd==0))
                img_backgrd[idx_new] = dummy[idx_new]
                #plt.imshow(img_backgrd,interpolation='nearest'); plt.show()
            else: 
                break
            #save backgrd image
            plot_image(img_backgrd,root+'vis_background.png')
    else:
        img_backgrd = load_image(root+'vis_background.png')
    img_backgrd_gray = cv2.cvtColor(img_backgrd, cv2.COLOR_BGR2GRAY)

    #plt.imshow(np.transpose(img_backgrd,(1,0,2)),origin='lower',interpolation='nearest'); plt.show()
    #pdb.set_trace()

    #loop over image and georef
    ##############################
    if flag_georef:

        nbre_missed_frame = 0
        idx_ = np.arange(1,imgs_filename.shape[0],1)
        i_start = 0
        M_previous              = M_geoRef            
        img1_geo_previous       = np.copy(img_ref)
        img1_ir_geo_previous    = np.copy(img_ir_ref)
        img1_previous_filename  = img_ref_filename

        #for i, (img1_filename, img1_filename_id) in enumerate( zip(imgs_filename[idx_],imgs_filename_id[idx_]) ) :
        i = 0
        while i < len(idx_):

            img1_filename    = imgs_filename[idx_[i]]
            img1_filename_id = imgs_filename_id[idx_[i]]
            
            if img1_filename_id < 1798: 
                i += 1
                continue

            if (flag_im2im_no_resume) & (os.path.isfile(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id))): 
                M_last, img_ref,img_ir_ref, img_ref_filename =  np.load(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id))
                

                if img_ref_filename is None:
                    print(os.path.basename(img1_filename), 'was skipped') 
                else:
                    print(os.path.basename(img1_filename), os.path.basename(img_ref_filename), 'loaded')
                    
                    img1 = cv2.imread(img1_filename)
                    
                    img_ir = cv2.imread(path_ir+os.path.basename(img1_filename))
                    img1_ir = np.zeros_like(img1)
                    for i_band in range(3):
                        img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                                 (img1.shape[1],img1.shape[0]),borderValue=0)
                    
                    M = np.copy(M_last)
                    img1_geo = np.zeros_like(img_ref)
                    img1_ir_geo = np.zeros_like(img_ir_ref)
                    for i_band in range (3): 
                        img1_geo[:,:,i_band]    = cv2.warpPerspective(img1[:,:,i_band],    M, (img_ref.shape[1],img_ref.shape[0]),borderValue=0)
                        img1_ir_geo[:,:,i_band] = cv2.warpPerspective(img1_ir[:,:,i_band], M, (img_ref.shape[1],img_ref.shape[0]),borderValue=0)

                    img1_geo_previous      = np.copy(img1_geo)
                    img1_ir_geo_previous   = np.copy(img1_ir_geo)
                    img1_previous_filename = img1_filename 
                    M_previous             = M_last
                
                i+=1
                continue
            
            print(os.path.basename(img1_filename), os.path.basename(img_ref_filename), end=' ') 
            sys.stdout.flush()
            img1 = cv2.imread(img1_filename)
          
            #if there is gcp available we use them to reset the image
            if os.path.isfile(path_instrument+'gcp_'+os.path.basename(img1_filename).split('.')[0]+'.pts'):
            
                M_last, img1_geo = geoRef_fromgcp(img1_filename,img1,grid_e, grid_n,path_instrument,utm_pts)
                img1_ir_geo = warp_ir(img1_filename, path_ir, M_corReg_ir_vis, M_last, img1_geo ) 

                #set as ref
                img_ref    = np.copy(np.uint8(img1_geo))
                img_ir_ref = np.copy(np.uint8(img1_ir_geo))
                img_ref_filename = img1_filename
                
                print('reset from gcp') 
                nbre_missed_frame = 0
                img1_geo_previous      = np.copy(img1_geo)
                img1_ir_geo_previous   = np.copy(img1_ir_geo)
                img1_previous_filename = img1_filename 
                M_previous             = M_last

                plot_image(img1_geo, outDirImage+os.path.basename(img1_filename))
                plot_image(img1_ir_geo, outDir_ir_Image+os.path.basename(img1_filename))
                np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[M_last,img_ref,img_ir_ref,img_ref_filename])
                
                i += 1
                continue

            #load sync ir image and map it on the vis
            #img_ir_gray = cv2.cvtColor(cv2.imread(path_ir+os.path.basename(img1_filename)), cv2.COLOR_BGR2GRAY)
            img_ir = cv2.imread(path_ir+os.path.basename(img1_filename))
            img1_ir = np.zeros_like(img1)
            for i_band in range(3):
                img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                                 (img1.shape[1],img1.shape[0]),borderValue=0)

            #get plume mask on coarser resolution
            nx_new = old_div(img1_geo_previous.shape[0],10); ny_new = old_div(img1_geo_previous.shape[1],10)
            img1_geo_previous_gray_low_res = cv2.resize(cv2.cvtColor(img1_geo_previous, cv2.COLOR_BGR2GRAY), (nx_new,ny_new))
            img_backgrd_gray_low_res       = cv2.resize(img_backgrd_gray,  (nx_new,ny_new))
            idx = np.where(   ((np.array(img1_geo_previous_gray_low_res,dtype=np.float)-np.array(img_backgrd_gray_low_res,dtype=np.float)) > 10 ) \
                             & (img1_geo_previous_gray_low_res>0)                                                                          \
                             & (img_backgrd_gray_low_res>0)                                                                                )
            mask = np.zeros([img1_geo_previous_gray_low_res.shape[0],img1_geo_previous_gray_low_res.shape[1]])
            mask[idx] = 1
            
            #consider the plume only if cluster is large
            s = [[0,1,0], \
                 [1,1,1], \
                 [0,1,0]] # for diagonal
            label, num_cluster = ndimage.label(mask, structure=s )
            fraction_cluster = np.zeros(num_cluster)
            for i_cluster in range(num_cluster):
                idx = np.where(label == i_cluster+1)
                fraction_cluster[i_cluster] = old_div(1.*len(idx[0]),(mask.shape[0]*mask.shape[1]))
            if  fraction_cluster.max() > .03 : # we consider the plume 
                mask_plume = np.zeros_like(mask)
                idx_plume = np.where(label==fraction_cluster.argmax()+1)
                mask_plume[idx_plume]=1
                
                #fill gap by iverting the clustering
                mask_gap = np.zeros_like(mask_plume)
                idx = np.where(mask_plume==0)
                mask_gap[idx]=1
                label_gap, num_gap = ndimage.label(mask_gap, structure=s )
                for i_gap in range(num_gap):
                    idx = np.where(label_gap == i_gap+1)
                    if 1.*len(idx[0])>.5*(mask_gap.shape[0]*mask_gap.shape[1]):
                        continue
                    else:
                        mask_plume[idx] = 1

                mask_plume_geo = cv2.resize(mask_plume,img1_geo_previous.shape[:2],interpolation=0)
                #mm = cv2.cvtColor(img1_geo_previous, cv2.COLOR_BGR2GRAY)
                #plt.imshow(np.ma.masked_where(mask_plume==1,mm))
                #plt.show()

                #inverse mask_plume_geo in raw image frame 
                mask_plume = cv2.warpPerspective(mask_plume_geo.T,    np.linalg.inv(M_previous), (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)

            else:
                mask_plume = None
                mask_plume_geo = None

            M_last, src_pts, dst_pts = warpImage(img1, img_ref, img1_ir=img1_ir, img_ir_ref=img_ir_ref, img_backgrd=img_backgrd, mask_plume_img=mask_plume, mask_plume_ref=mask_plume_geo)

            if M_last[0][0] == -999.:
                print('  no homography') 
                nbre_missed_frame += 1
                if nbre_missed_frame > 10:
                    sys.exit()
                if img_ref_filename == img1_previous_filename:
                    np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[M_last,None,None,None])
                    i+=1
                continue

            M = np.copy(M_last)
            
            img1_geo = np.zeros_like(img_ref)
            img1_ir_geo = np.zeros_like(img_ir_ref)
            for i_band in range (3): 
                img1_geo[:,:,i_band]    = cv2.warpPerspective(img1[:,:,i_band],    M, (img_ref.shape[1],img_ref.shape[0]),borderValue=0)
                img1_ir_geo[:,:,i_band] = cv2.warpPerspective(img1_ir[:,:,i_band], M, (img_ref.shape[1],img_ref.shape[0]),borderValue=0)
           
            #plt.imshow(np.transpose(img1_ir_geo,(1,0,2)),origin='lower');plt.show()
            
            #check correlation
                
            simularity1, simularity2  = compute_similarity(img1_geo, img1_geo_previous)
            print(simularity1, simularity2, end=' ') 
            
            if False:
                fig = plt.figure(figsize=(14,8))
                ax=plt.subplot(121)
                ax.imshow(img1,cmap=cm.Greys)
               
                img1_gray = cv2.cvtColor(np.uint8(img1), cv2.COLOR_BGR2GRAY)
                brightness_ccp = np.zeros(src_pts.shape[0])
                for ii in range(src_pts.shape[0]) :
                    brightness_ccp[ii] = img1_gray[tuple(np.array(src_pts[ii,0,:],dtype=np.int)[::-1])]
                idx_fire = np.where(brightness_ccp > 220)[0]
                idx_nofire = np.where(brightness_ccp <= 220)[0]

                for x,y,label in zip(src_pts[idx_fire,:,0],src_pts[idx_fire,:,1],\
                                     list(map(str,np.arange(src_pts.shape[0])[idx_fire]))):
                    ax.scatter(x,y,facecolors='none',edgecolor='r')
                    ax.text(x,y,label)
                for x,y,label in zip(src_pts[idx_nofire,:,0],src_pts[idx_nofire,:,1],\
                                     list(map(str,np.arange(src_pts.shape[0])[idx_nofire]))):
                    ax.scatter(x,y,facecolors='none',edgecolor='g')
                    ax.text(x,y,label)

                ax.set_title('new')
                ax=plt.subplot(122)
                ax.imshow(img_ref,cmap=cm.Greys)
                ax.scatter(dst_pts[:,:,0],dst_pts[:,:,1],facecolors='none',edgecolor='r')
                for x,y,label in zip(dst_pts[:,:,0],dst_pts[:,:,1],list(map(str,np.arange(dst_pts.shape[0])))):
                    ax.text(x,y,label)
                ax.set_title('ref; mse = {:6.3f}, ssim = {:6.3f} '.format(simularity1, simularity2))
                plt.show()

            if simularity2 < .91:
                print('  bad') 
                nbre_missed_frame += 1
                if nbre_missed_frame > 10:
                    sys.exit()
                
                if img_ref_filename != img1_previous_filename:
                    img_ref    = np.copy(np.uint8(img1_geo_previous))
                    img_ir_ref = np.copy(np.uint8(img1_ir_geo_previous))
                    img_ref_filename = img1_previous_filename
                else:
                    np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[M_last,None,None,None])
                    i += 1
                continue    

            if simularity2 < .92:
                img_ref    = np.copy(np.uint8(img1_geo))
                img_ir_ref = np.copy(np.uint8(img1_ir_geo))
                img_ref_filename = img1_filename
            
            print('  ok') 
            nbre_missed_frame = 0
            img1_geo_previous      = np.copy(img1_geo)
            img1_ir_geo_previous   = np.copy(img1_ir_geo)
            img1_previous_filename = img1_filename 
            M_previous             = M_last

            plot_image(img1_geo, outDirImage+os.path.basename(img1_filename))
            plot_image(img1_ir_geo, outDir_ir_Image+os.path.basename(img1_filename))
            np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[M_last,img_ref,img_ir_ref,img_ref_filename])
            
            i += 1

    #compute rate of spread
    #######################
    if flag_ros:
        
        print('compute ros')

        corrupted_ir_frame = [[963,1007],]

        if flag_load_frames:
            print('   load ir frames and resize them')
            ir_frame_names = sorted(glob.glob(outDir_ir_Image+'*png'))
            number_frames = len(ir_frame_names)
            time_frames_all=np.zeros(number_frames)
            id_frame_m1 = int(os.path.basename(ir_frame_names[0]).split('.')[0].split('-')[1])
            for i, ir_frame_name in enumerate(ir_frame_names[1:]):
                id_frame = int(os.path.basename(ir_frame_name).split('.')[0].split('-')[1])
                time_frames_all[i+1]   = time_frames_all[i] + (id_frame-id_frame_m1)* 1./25.  # 0 is set to the reference frame start_image_number
                id_frame_m1 = id_frame


            #remove corrupted frames and start frame when not surpersaturated yet 
            #---------------------------------------------------
            idx_frame_to_remove = []
            for i_frame, ir_frame_name in enumerate(ir_frame_names):
                
                ir_frame_id = int(os.path.basename(ir_frame_name).split('.')[0].split('-')[1])

                if ir_frame_id < 360:
                    idx_frame_to_remove.append(i_frame)
                    continue

                for range_corrupted in corrupted_ir_frame:
                    if (ir_frame_id >= range_corrupted[0]) & (ir_frame_id <= range_corrupted[1]):
                        idx_frame_to_remove.append(i_frame)
                        break
            
            
            #load all ir frame, resize them to 1/5 of the original size and stack them all in one array
            #------------------------------------------------------------------------------------------
            number_frames = number_frames - len(idx_frame_to_remove)
            #init
            ir_frame_xx = cv2.imread(ir_frame_names[0]) # to get dimension
            ir_frames   = np.zeros([old_div(ir_frame_xx.shape[0],resize_ir_frame_ratio),old_div(ir_frame_xx.shape[1],resize_ir_frame_ratio),number_frames])
            time_frames = np.zeros(number_frames) 
            if_frame_names_selected = []
            i_frame_ = 0
            for i_frame, ir_frame_name in enumerate(ir_frame_names):
       
                if i_frame in idx_frame_to_remove:
                    continue
                
                ir_frame_red =  cv2.resize(cv2.imread(ir_frame_name)[:,:,2][::-1].T,ir_frames.shape[:2],interpolation=0)
                ir_frames[:,:,i_frame_] = ir_frame_red
                time_frames[i_frame_] =  time_frames_all[i_frame]
                if_frame_names_selected.append(ir_frame_name)
                i_frame_ += 1

            np.save(root + 'ir_georef_frames_all',ir_frames)
            np.save(root + 'time_frames_all',time_frames)
            np.save(root + 'ir_georef_frame_name',np.array(if_frame_names_selected))

        else: 
            time_frames = np.load(root + 'time_frames_all.npy')
            ir_frames   = np.load(root + 'ir_georef_frames_all.npy') 
            if_frame_names_selected = np.load(root + 'ir_georef_frame_name.npy')
       


        if flag_map_arrivalTime: 
            print('   render arrival time map')
            #map arrival time
            #---------------
            #the fire front is considered to be arrived at a pixel when the red band stored in ir_frames stayed above
            red_threshold1 = 180 
            red_threshold2 = 210 
            #for more than time_threshold (define above)

            arrivalTime = np.zeros([ir_frames.shape[0],ir_frames.shape[1]])
            index = np.where(arrivalTime>=0)
            for (i,j) in zip(index[0],index[1]):
            #for (i,j) in zip([340],[245]):
                
                red_band_ij =  ir_frames[i,j,:]
                #time_fire_on = time_frames[320]

                if red_band_ij.max() < red_threshold1: continue
                
                sigma_ij = np.zeros(red_band_ij.shape)
                for ii in range(sigma_ij.shape[0]):
                    sigma_ij[ii] =  max([0.5,red_band_ij[max([0,ii-10]):min([sigma_ij.shape[0],ii+10])].std()])

                derivative = old_div((red_band_ij[1:] - red_band_ij[:-1]), (time_frames[1:]-time_frames[:-1]))
                derivative = np.concatenate((derivative,[0]))

                def func(x,ymax,x0,sigma): 
                    return ymax + ((old_div(ymax,(3.14/2.)))*np.arctan(old_div((x-x0),sigma)))
                
                def err(coeff,x,y,sigma):
                    a,b,c = coeff
                    return (old_div((func(x,a,b,c)-y)**2,(2*sigma**2)))
      
                def residual(coeff,*args):
                    return err(coeff,args[0],args[1],args[2]).sum()
                
                myranges_bfg = tuple([(100./2,255./2),(0,time_frames.max()),(1.e-3,100)])
                coeff0 = np.array([50.,40,1.e-1])
                popt = optimize.fmin_l_bfgs_b( residual, coeff0, args=([time_frames,red_band_ij,sigma_ij]), bounds=myranges_bfg, approx_grad=True, iprint=-1)

                func_max = popt[0][0]*2
                idx = np.where( (1-(old_div(func(time_frames,*popt[0]),func_max))) < 1.e-1  )[0]
              

                relative_err = old_div(err(popt[0],time_frames,red_band_ij,np.ones(red_band_ij.shape[0])),func(time_frames,*popt[0])) 

                if (len(idx) > 0):
                    
                    if (time_frames.max() - time_frames[idx[0]]) < 5:
                        continue

                    time_fire_on = time_frames[0]
                    for time,red in zip(time_frames,red_band_ij):
                    
                        if (red <= red_threshold1) | (red > red_threshold2):
                            time_fire_on = time
                        delta_time = time - time_fire_on

                        if delta_time >= time_threshold:
                            arrivalTime[i,j] = time_fire_on 
                            break


                    #arrivalTime[i,j] = time_frames[idx[0]]

                    if False:
                        ax = plt.subplot(211)
                        ax.plot(time_frames[:],red_band_ij[:])
                        ax.plot(time_frames,func(time_frames,*popt[0]),c='r')
                        ax.axvline(x=arrivalTime[i,j],c='g')
                        ax = plt.subplot(212)
                        ax.plot(time_frames,old_div(err(popt[0],time_frames,red_band_ij,np.ones(red_band_ij.shape[0])),func(time_frames,*popt[0])) )
                        ax.axvline(x=arrivalTime[i,j],c='g')
                        plt.show()

            plt.imshow(arrivalTime.T,origin='lower',interpolation='nearest')
            plt.show()

            np.save(root+'arrival_time',arrivalTime)
        else:
            arrivalTime = np.load(root+'arrival_time.npy')



        #filling up gap in arrival time map
        #----------------------------------
        idx_no_val = np.where(arrivalTime == 0)
        nx,ny = arrivalTime.shape
        for (i,j) in zip(idx_no_val[0],idx_no_val[1]):
            roi_arrivalTime = arrivalTime[max([i-1,0]):min([i+2,nx]),max([j-1,0]):min([j+2,ny])]
            idx = np.where( roi_arrivalTime > 0 )
            if len(idx[0])>4:
                #plt.imshow(roi_arrivalTime ,interpolation='nearest')
                #plt.show()
                #pdb.set_trace()
                arrivalTime[i,j] = roi_arrivalTime[idx].mean()


        #plt.imshow(arrivalTime,interpolation='nearest')
        #plt.show()

        #create a plotmask 
        #----------------------------------
        idx = np.where(arrivalTime>0)
        plotMask = np.zeros_like(arrivalTime)
        plotMask[idx] = 2
        idx_plot = np.where(plotMask == 2)

        data_cte = np.zeros(arrivalTime.shape,dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float)]))
        data_cte = data_cte.view(np.recarray)
        data_cte.grid_e = ndimage.zoom(grid_e, 1./resize_ir_frame_ratio, order=0)
        data_cte.grid_n = ndimage.zoom(grid_n, 1./resize_ir_frame_ratio, order=0)
        data_cte.plotMask = plotMask
        dx,dy = data_cte.grid_e[1,1]-data_cte.grid_e[0,0], data_cte.grid_n[1,1]-data_cte.grid_n[0,0]

        #time line to extract fire perimeter
        #----------------------------------
        time_line = np.arange(np.round(arrivalTime[idx].min(),0)+2,np.round(arrivalTime.max(),0),dt_time_line)
       
        #loop over time and points around the fire line to get normal and ros
        #----------------------------------
        ros_bigPict    = np.zeros_like(arrivalTime)               ; ros_bigPict[idx_plot] = -999.
        normal_bigPict = np.zeros([ros_bigPict.shape[0],ros_bigPict.shape[1],2])  
        for ii in range(2): 
            normal_bigPict[:,:,ii] = ros_bigPict
        
        fireScene_2D = np.array(np.zeros([arrivalTime.shape[0],arrivalTime.shape[1],time_line.shape[0]]),\
                                dtype=([('front',float),('normal_x',float),('normal_y',float),       \
                                        ('ros',float)]))
        fireScene_2D = fireScene_2D.view(np.recarray)
        
        for i_time, time in enumerate(time_line[:-1]):
            
            ros    = np.zeros_like(arrivalTime); ros[idx_plot] = -999.
            normal = np.zeros([ros.shape[0],ros.shape[1],2])  
            for ii in range(2): 
                normal[:,:,ii] = ros

            time_tdt = time_line[i_time+1]
            dt = time_tdt - time


            #fire perimeter at time t
            idx = np.where( (arrivalTime>0) & (plotMask == 2) & (arrivalTime<time) )
            maskFF_t = np.zeros(arrivalTime.shape)
            maskFF_t[idx] = 1

            #fire perimeter at time t + dt
            idx = np.where( (arrivalTime>0) & (plotMask == 2) & (arrivalTime<time_tdt) )
            maskFF_tdt = np.zeros(arrivalTime.shape)
            maskFF_tdt[idx] = 1
        
            #get perimeter
            ff_line_t, ff_contour_t_tag  = fS2D.get_perimeter(maskFF_t,plotMask,flag_debug=True)
            ff_line_tdt, ff_contour_tdt_tag = fS2D.get_perimeter(maskFF_tdt,plotMask,flag_time = 'tdt', flag_debug=True)

            fireScene_2D.front[:,:,i_time ]   = ff_line_t


            #remove point form the ff at time t that are still at same location at time t+dt
            #------------------------------
            idx = np.where( (ff_line_tdt <= -1) & (ff_line_t >= 1) )
            ff_line_t[idx] = 0

            # define point along the ff
            #--------------------------
            idx = np.where(ff_line_t >= 1)
            i_loc,j_loc = idx 
            pts_ff = list(zip(grid_e[i_loc],grid_n[j_loc],np.array(ff_line_t[idx],dtype=np.int)))
            
            for i_pt,pt_ff in enumerate(pts_ff):
            
                # get normal
                #-----------
                [normal_f,normal_b] = fS2D.get_normal(i_loc[i_pt], j_loc[i_pt], arrivalTime, ff_line_t)
        
                
                # compute ros
                #------------
                ros_f = fS2D.get_ros(i_loc[i_pt],j_loc[i_pt],normal_f, \
                                     plotMask, ff_line_t,              \
                                     arrivalTime,time,time_tdt,        \
                                     [dx,dy],time_line                 )

                ros_b = fS2D.get_ros(i_loc[i_pt],j_loc[i_pt],normal_b, \
                                     plotMask, ff_line_t,      \
                                     arrivalTime,time,time_tdt,    \
                                     [dx,dy],time_line                 )

                if (ros_f> 3) | (ros_b > 3): 
                    gradient_ = [normal_f,normal_b]
                    ros_ = np.array([ros_f,ros_b])
                    arg = ros_.argmin()

                    ros[i_loc[i_pt],j_loc[i_pt]] = ros_[arg] # ros
                    normal[i_loc[i_pt],j_loc[i_pt],:2] = gradient_[arg]

                else:
                    ros[i_loc[i_pt],j_loc[i_pt]] = ros_f
                    normal[i_loc[i_pt],j_loc[i_pt],:2] = normal_f

                if ros[i_loc[i_pt],j_loc[i_pt]] < 0 : 
                    print('ros is negative, ros = ', ros[i_loc[i_pt],j_loc[i_pt]])
                    pdb.set_trace()

                #check for nan in ros
                if len(np.where(np.isnan(ros[:,:]))[0]) != 0:
                    print('nan in ros ... ')
                    pdb.set_trace()

            fireScene_2D.ros[:,:,i_time] = ros
            fireScene_2D.normal_x[:,:,i_time] = normal[:,:,0]
            fireScene_2D.normal_y[:,:,i_time] = normal[:,:,1]

            #update the bigPicture
            idx = np.where(ros != -999.)
            ros_bigPict[idx]           = ros[idx]
            normal_bigPict[:,:,0][idx] = normal[:,:,0][idx]
            normal_bigPict[:,:,1][idx] = normal[:,:,1][idx]

        mask = ros_bigPict != -999.
        ros_bigPict           = fS2D.interpolate_and_blur(ros_bigPict,           mask,    0, data_cte, method='linear',  kernel=1)
        normal_bigPict[:,:,0] = fS2D.interpolate_and_blur(normal_bigPict[:,:,0], mask,    0, data_cte, method='nearest',  kernel=1)
        normal_bigPict[:,:,1] = fS2D.interpolate_and_blur(normal_bigPict[:,:,1], mask,    0, data_cte, method='nearest',  kernel=1)

        #plot image
        ############
        for i_time, time in enumerate(time_line[:-1]):

            #get the visible
            idx = np.abs(time_frames-time).argmin()
            vis_frame = outDirImage + os.path.basename(if_frame_names_selected[idx])
            image = np.transpose(cv2.cvtColor(cv2.imread(vis_frame), cv2.COLOR_BGR2RGB),(1,0,2))
            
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
            mpl.rcParams['figure.subplot.right'] = 1.
            mpl.rcParams['figure.subplot.top'] = 1.
            mpl.rcParams['figure.subplot.bottom'] = .1
            mpl.rcParams['figure.subplot.hspace'] = 0.1
            mpl.rcParams['figure.subplot.wspace'] = 0.2
            
            fig = plt.figure(figsize=(10,10))
            ax = plt.subplot(111)
            
            fig.text(0.1, 0.95,r't={:4.1f}s'.format(time),color='w',size='16',horizontalalignment='center')

            ax.imshow(np.transpose(image,(1,0,2)),\
                      extent=(data_cte.grid_e.min(),data_cte.grid_e.max()+dx,data_cte.grid_n.min(),data_cte.grid_n.max()+dy) )
            ax.set_axis_off() 
            idx_mask_ff =  np.where(fireScene_2D.front[:,:,i_time] >= 1)
            ff = np.zeros_like(arrivalTime); ff[idx_mask_ff] = 1
            im = ax.imshow( np.ma.masked_where(ff!=1,ff).T,origin='lower',interpolation='nearest',cmap=cm.Greys_r,\
                        extent=(data_cte.grid_e.min(),data_cte.grid_e.max()+dx,data_cte.grid_n.min(),data_cte.grid_n.max()+dy) )
            qu = ax.quiver(np.ma.masked_where(ff!=1,data_cte.grid_e+.5*dx),np.ma.masked_where(ff!=1,data_cte.grid_n+.5*dy),
                       np.ma.masked_where(ff!=1,ros_bigPict*normal_bigPict[:,:,0]),np.ma.masked_where(ff!=1,ros_bigPict*normal_bigPict[:,:,1]),color='k', 
                       units='inches',scale=4,alpha=1.)
            ros_legend = 1.5
            qk = ax.quiverkey(qu, 0.15, -0.07, ros_legend, r'ROS={:3.2f} m/s'.format(ros_legend), labelpos='W',
                    fontproperties={'weight': 'bold'})
            
            fig.savefig(outDirRos+'ros_'+os.path.basename(if_frame_names_selected[idx])+'.png')
            plt.close(fig)


        #zoom on the plotmask
        roi_window = 20.
        idx = np.where(data_cte.plotMask==2)
        imax = min([nx-1,idx[0].max() + roi_window])
        imin = max([0   ,idx[0].min() - roi_window])
        jmax = min([ny-1,idx[1].max() + roi_window])
        jmin = max([0   ,idx[1].min() - roi_window])

        roi_plotMask    = data_cte.plotMask[imin:imax,jmin:jmax]
        roi_grid_e      = data_cte.grid_e[imin:imax,jmin:jmax]
        roi_grid_n      = data_cte.grid_n[imin:imax,jmin:jmax]
        roi_ros_bigPict = ros_bigPict[imin:imax,jmin:jmax]
        roi_normal_x_bigPict = normal_bigPict[imin:imax,jmin:jmax,0]
        roi_normal_y_bigPict = normal_bigPict[imin:imax,jmin:jmax,1]
        

        #plot ros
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
        mpl.rcParams['figure.subplot.right'] = 1.
        mpl.rcParams['figure.subplot.top'] = 1.
        mpl.rcParams['figure.subplot.bottom'] = .1
        mpl.rcParams['figure.subplot.hspace'] = 0.1
        mpl.rcParams['figure.subplot.wspace'] = 0.2
        
        fig = plt.figure(figsize=(12,12))
        ax = plt.subplot(111)
        im=ax.imshow(np.ma.masked_where(roi_plotMask!=2, roi_ros_bigPict).T,origin='lower',\
                  extent=(roi_grid_e.min(),roi_grid_e.max()+dx,roi_grid_n.min(),roi_grid_n.max()+dy) , interpolation='nearest')
        ax.set_axis_off()
        divider = make_axes_locatable(ax)
        cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
        cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal')
        cbar.set_label(r'ROS (m/s)',labelpad=10)

        fig.savefig(outDirRos+'ros_'+fireName+'.png')
        plt.close(fig)

        #plot ros arrow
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
        mpl.rcParams['figure.subplot.right'] = 1.
        mpl.rcParams['figure.subplot.top'] = 1.
        mpl.rcParams['figure.subplot.bottom'] = .1
        mpl.rcParams['figure.subplot.hspace'] = 0.1
        mpl.rcParams['figure.subplot.wspace'] = 0.2
        
        fig = plt.figure(figsize=(12,12))
        ax = plt.subplot(111)
        
        im=ax.imshow(np.ma.masked_where(roi_plotMask!=2, roi_ros_bigPict).T,origin='lower',\
                  extent=(roi_grid_e.min(),roi_grid_e.max()+dx,roi_grid_n.min(),roi_grid_n.max()+dy) , interpolation='nearest')
        ax.set_axis_off()
        divider = make_axes_locatable(ax)
        cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
        cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal')
        cbar.set_label(r'ROS (m/s)',labelpad=10)
        
        qu = ax.quiver(np.ma.masked_where(roi_plotMask!=2,roi_grid_e+.5*dx),np.ma.masked_where(roi_plotMask!=2,roi_grid_n+.5*dy),\
                       np.ma.masked_where(roi_plotMask!=2,roi_ros_bigPict*roi_normal_x_bigPict[:,:]),\
                       np.ma.masked_where(roi_plotMask!=2,roi_ros_bigPict*roi_normal_y_bigPict[:,:]),\
                       color='k',units='inches',scale=4,alpha=1.)
        ros_legend = 1.0
        qk = ax.quiverkey(qu, 0.1, 0.9, ros_legend, r'ROS={:3.2f} m/s'.format(ros_legend), labelpos='W',
                fontproperties={'weight': 'bold'})

        ax.set_axis_off()
        
        fig.savefig(outDirRos+'ros_directions'+fireName+'.png')
        plt.close(fig)

