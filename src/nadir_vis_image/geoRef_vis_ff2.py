from __future__ import print_function
from __future__ import division
from builtins import str
from builtins import map
from builtins import zip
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
#sys.path.append('./correlation-master/')
#import correlation
#from skimage.measure import structural_similarity as ssim_here
from matplotlib import cm
from osgeo import gdal,osr,ogr
import matplotlib.image as mpimg
from scipy import io,ndimage,stats,signal,optimize 
import math 
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.patches as patches

#homebrewed
sys.path.append('../')
import cornerFirePicker as cFP
import fireScene2D as fS2D
sys.path.append('../../ExtractRect/')
import extractRect
import timeShift

'''
coreg image 2 image
tested on kno14s4, it diverges when homography matrix are meltiplied.
may be we could add some optimization to correct for the divergence.
'''

#######################################
def get_field (exif,field) :
    for (k,v) in exif.items():
        #print TAGS.get(k)
        if TAGS.get(k) == field:
            return v
        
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

    index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
    search_params = dict(checks = 50)

    #Visible
    #-------
    if img_ref is not None:
        sift = cv2.xfeatures2d.SIFT_create()

        # find the keypoints and descriptors with SIFT
        kp1_vis, des1_vis = sift.detectAndCompute(img1,None)
        kp2_vis, des2_vis = sift.detectAndCompute(img_ref,None)

        bf_vis = cv2.BFMatcher()
        matches_vis  = bf_vis.knnMatch(des1_vis,des2_vis, k=2)
        matches_vis2 = bf_vis.knnMatch(des2_vis,des1_vis, k=2)

        # store all the good matches as per Lowe's ratio test.
        good_vis = []
        for m,n in matches_vis:
            if m.distance < 0.8*n.distance:
                good_vis.append(m)
        
        good_vis2 = []
        for m,n in matches_vis2:
            if m.distance < 0.8*n.distance:
                good_vis2.append(m)
    else:
        good_vis = []; kp1_vis=''; kp2_vis=''
        good_vis2 = []


    if mask_plume_img is not None: # filter out point selected in the plume
        print('mask_plume_img is now deprecated')
        print('stop here')
        pdb.set_trace()
        '''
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
    '''

    #IR
    #-------
    if img1_ir is not None:
        sift_ir = cv2.xfeatures2d.SIFT_create()

        # find the keypoints and descriptors with SIFT
        kp1_ir, des1_ir = sift_ir.detectAndCompute(img1_ir,None)
        kp2_ir, des2_ir = sift_ir.detectAndCompute(img_ir_ref,None)
        
        bf_ir = cv2.BFMatcher()
        matches_ir  = bf_ir.knnMatch(des1_ir,des2_ir, k=2)
        matches_ir2 = bf_ir.knnMatch(des2_ir,des1_ir, k=2)

        # store all the good matches as per Lowe's ratio test.
        good_ir = []
        for m,n in matches_ir:
            if m.distance < 0.8*n.distance:
                good_ir.append(m)
        
        good_ir2 = []
        for m,n in matches_ir2:
            if m.distance < 0.8*n.distance:
                good_ir2.append(m)

    else:
        good_ir = []; kp1_ir=''; kp2_ir=''
        good_ir2 = []


    #background image
    #-------
    if img_backgrd.max() != 0:
        sift_bck = cv2.xfeatures2d.SIFT_create()
            
        # find the keypoints and descriptors with SIFT
        kp1_bck, des1_bck = sift_bck.detectAndCompute(img1,None)
        kp2_bck, des2_bck = sift_bck.detectAndCompute(img_backgrd,None)
        
        bf_bck = cv2.BFMatcher()
        matches_bck  = bf_bck.knnMatch(des1_bck,des2_bck, k=2)
        matches_bck2 = bf_bck.knnMatch(des2_bck,des1_bck, k=2)
        
        # store all the good matches as per Lowe's ratio test.
        good_bck = []
        for m,n in matches_bck:
            if m.distance < 0.8*n.distance:
                good_bck.append(m)

        good_bck2 = []
        for m,n in matches_bck2:
            if m.distance < 0.8*n.distance:
                good_bck2.append(m)

        #if flag_merde: print '@4'

    else:
        good_bck = []; kp1_bck=''; kp2_bck=''
        good_bck2 = []


    good = good_vis + good_ir + good_bck
    kp1_all  = [kp1_vis]*len(good_vis) + [kp1_ir]*len(good_ir) + [kp1_bck]*len(good_bck)
    kp2_all  = [kp2_vis]*len(good_vis) + [kp2_ir]*len(good_ir) + [kp2_bck]*len(good_bck)


    good2 = good_vis2 + good_ir2 + good_bck2
    kp1_all2  = [kp1_vis]*len(good_vis2) + [kp1_ir]*len(good_ir2) + [kp1_bck]*len(good_bck2)
    kp2_all2  = [kp2_vis]*len(good_vis2) + [kp2_ir]*len(good_ir2) + [kp2_bck]*len(good_bck2)
    
    nbre_match_pt_1 = len(good)
    nbre_match_pt_2 = len(good2)

    if len(good)>MIN_MATCH_COUNT:
        #print '  nbre match Point = ', len(good)
        src_pts = np.float32([ kp1[m.queryIdx].pt for m,kp1 in zip(good,kp1_all) ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp2[m.trainIdx].pt for m,kp2 in zip(good,kp2_all) ]).reshape(-1,1,2)

        src_pts2 = np.float32([ kp2[m.queryIdx].pt for m,kp2 in zip(good2,kp2_all2) ]).reshape(-1,1,2)
        dst_pts2 = np.float32([ kp1[m.trainIdx].pt for m,kp1 in zip(good2,kp1_all2) ]).reshape(-1,1,2)

        #only keep matching point
        idx_to_keep = []
        pt_to_keep = []
        for ii, pt in enumerate(zip(src_pts[:,0,0],src_pts[:,0,1])):
        
            #remove duplicate
            if pt in pt_to_keep:
                continue

            pts2 = dst_pts2[:,0,:]
            dist1 = np.sqrt(np.sum( (pt-pts2)**2,axis=1))
            idx = np.where(dist1 <= 1)
            if len(idx[0]) > 0:
                idx_ = np.where(dist1 == dist1.min())[0]

                dist2 = np.sqrt(np.sum( (dst_pts[ii,0,:]-src_pts2[idx_,0,:])**2) )
                
                if dist2 <= 2:
                    idx_to_keep.append(ii)
                    pt_to_keep.append(pt)


        new_nbre_pt = len(idx_to_keep)
        src_pts_old = np.copy(src_pts)
        dst_pts_old = np.copy(dst_pts)

        if new_nbre_pt < MIN_MATCH_COUNT:
            #print '{:>5d}'.format(new_nbre_pt),
            return   [[-888.]] , src_pts_old, dst_pts_old, nbre_match_pt_1, nbre_match_pt_2

        src_pts     = np.zeros([new_nbre_pt,1,2])
        dst_pts     = np.zeros_like(src_pts)
      
        src_pts[:,0,:] = [ src_pts_old[ii,0,:] for ii in idx_to_keep ]
        dst_pts[:,0,:] = [ dst_pts_old[ii,0,:] for ii in idx_to_keep ]

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
        try:
            matchesMask = mask.ravel().tolist()
        except AttributeError:
            #print 'Homography matrix not found',
            #print '{:>5d}'.format(new_nbre_pt),
            return   [[-999.]], None, None , nbre_match_pt_1, nbre_match_pt_2

    
        #do the transformation from source to dst, remove the point that ends up to far from their pair and redo the wrap
        
        
        distance_pair = []
        for i_pt, (ii,jj) in enumerate(zip(src_pts[:,0,0],src_pts[:,0,1])):
            tmp = np.dot(M,np.array([ii,jj,1]))
            dst_test = [ old_div(tmp[0],tmp[2]), old_div(tmp[1],tmp[2]) ]

            dst_match = dst_pts[i_pt,0,0],dst_pts[i_pt,0,1]

            distance_pair.append( np.sqrt( (dst_test[0]-dst_match[0])**2 + (dst_test[1]-dst_match[1])**2  ) )

        idx_good_pair = np.where(np.array(distance_pair) < 3. )[0]
        new_nbre_pt2 = idx_good_pair.shape[0]

        if new_nbre_pt2 < MIN_MATCH_COUNT:
            #print '{:>5d}'.format(new_nbre_pt2),
            return   [[-888.]] , None, None, nbre_match_pt_1, nbre_match_pt_2
       
        src_pts_new     = np.zeros([new_nbre_pt2,1,2])
        dst_pts_new     = np.zeros_like(src_pts_new)
      
        src_pts_new[:,0,:] = [ src_pts[ii,0,:] for ii in  idx_good_pair]
        dst_pts_new[:,0,:] = [ dst_pts[ii,0,:] for ii in  idx_good_pair]

        M, mask = cv2.findHomography(src_pts_new, dst_pts_new, cv2.RANSAC,5.0)
        try:
            matchesMask = mask.ravel().tolist()
        except AttributeError:
            #print 'Homography matrix not found',
            #print '{:>5d}'.format(new_nbre_pt2),
            return   [[-999.]], None, None , nbre_match_pt_1, nbre_match_pt_2
       
        src_pts = np.copy(src_pts_new)
        dst_pts = np.copy(dst_pts_new)

    else:
        #print "Not enough matches are found - %d/%d" % (len(good),MIN_MATCH_COUNT),
        matchesMask = None
        #print '{:>5d}'.format(new_nbre_pt),
        return   [[-888.]] , None, None, nbre_match_pt_1, nbre_match_pt_2

    if False:
        img1_coreg = np.zeros(img1.shape)
        for i_band in range (3):
            img1_coreg[:,:,i_band] = cv2.warpPerspective(img1[:,:,i_band], M, (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
        plt.figure()
        ax = plt.subplot(121)
        ax.imshow(img_ref)
        ax = plt.subplot(122)
        ax.imshow(img1_coreg)
        plt.show()
    
    #print '{:>5d}'.format(new_nbre_pt2),
    return  M, src_pts, dst_pts, nbre_match_pt_1, nbre_match_pt_2


###################################################
def coreg_ir_vis(gcp_file):
    
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(gcp_file)

    dst_pts = np.array([data['col1'],data['col2']])
    src_pts = np.array([data['col3'],data['col4']]) 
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
        #idx = np.where( (np.abs(grid_e-pt[0])<dx/2) & (np.abs(grid_n-pt[1])<dy/2) )
        #dst_pts[:,i] = [idx[0],idx[1]]
        dst_pts[:,i] = [old_div((pt[0]-grid_e[0,0]),dx),old_div((pt[1]-grid_n[0,0]),dy)]

    #get homography matrix for georefernecing ref image
    src_pts_in = np.dstack((src_pts[0,:]-1,src_pts[1,:]-1))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
    #dst_pts_in = np.dstack((dst_pts[0,:],dst_pts[1,:]))
    dst_pts_in = np.dstack((dst_pts[1,:],dst_pts[0,:]))
    dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)

    M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)

    #h,w = img_ref.shape[:2]
    #pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
    #dst = cv2.perspectiveTransform(pts,M)

    img_geo = np.zeros([grid_e.shape[0],grid_e.shape[1],3])
    for i_band in range (3): 
        #img_geo[:,:,i_band] = cv2.warpPerspective(img_ref[:,:,i_band], M, (grid_e.shape[0],grid_e.shape[1]),flags=cv2.INTER_NEAREST,borderValue=0).T
        img_geo[:,:,i_band] = cv2.warpPerspective(img_ref[:,:,i_band], M, (grid_e.shape[0],grid_e.shape[1]),flags=cv2.INTER_NEAREST,borderValue=0)

    #plt.imshow(img_ref,interpolation='nearest')
    #plt.show()
    #plt.imshow(img_geo,interpolation='nearest')
    #plt.show()
    #pdb.set_trace()

    return M, img_geo
    

###################################
def geoRef_fromgcp(fireName,img_filename,img1,grid_e, grid_n,path_instrument,utm_pts,suffix_image_name,outDir): 
    
    #load gcp index 
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None

    if '_' in fireName:
        data = reader.read(path_instrument+'cfPixel_'+fireName.split('_')[1]+'_'+os.path.basename(img_filename).split('.')[0]+'.pts')
    else:
        data = reader.read(path_instrument+'cfPixel_'+fireName+'_'+os.path.basename(img_filename).split('.')[0]+'.pts')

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
            
    img_filename_id = int(os.path.basename(img_filename).split(suffix_image_name)[-1].split('.')[0]) 
    np.save(outDir+'Homo_im2im_{:06d}'.format(img_filename_id),[M_geoRef,None,None,None,None,None,None,None])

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
    mpl.rcParams['figure.subplot.right'] = 1.
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.2
    
    fig_size = 10
    while np.int(old_div(image.shape[0],fig_size)) != (old_div(1.*image.shape[0],fig_size)):
        fig_size+= 1

    fig = plt.figure(figsize=(fig_size,fig_size))
    ax = plt.subplot(111)
    ax.imshow(np.transpose(image,(1,0,2)),origin='lower')
    fig.savefig(filename,dpi=old_div(image.shape[0],fig_size))
    plt.close(fig)
    return 0


#####################################################
def load_image(filename, calibration_matrix=None, flag_numpy=True):
    image1 = cv2.imread(filename)
    image2 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    
    if flag_numpy:
        image2 = np.transpose(image2[::-1],(1,0,2))

    if calibration_matrix is not None:
        # undistort
        mtx, dist = calibration_matrix
        image3 = cv2.undistort(image2, mtx, dist, None, None)
    else:
        image3 = image2

    #clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    #image4 = clahe.apply(image3)

    return image3

#####################################################
def compute_Image_comparison_metrics(img1, img2, crop_bottom_sample=[0], threshold_plume_grayscale=100, flag_plot=False, inputImage=None):
   
    img1_ = cv2.cvtColor(np.uint8(img1), cv2.COLOR_BGR2GRAY)
    img2_ = cv2.cvtColor(np.uint8(img2), cv2.COLOR_BGR2GRAY)

    #compute mse
    idx_match = np.where( (img1_>0) & (img2_>0) )
  
    #get zone with valid pixel
    dummy = np.ones(img1_.shape)
    dummy[idx_match] = 0
    #scale_factor = 4
    #dummy = cv2.resize(dummy,(dummy.shape[0]/scale_factor,dummy.shape[1]/scale_factor),interpolation=0)
    #print ''
    #print dummy.shape
    #np.save('./merde',dummy)
    #plt.imshow(dummy);plt.show()
    #time_s = datetime.datetime.now() 
    rect_coord_zoom, angle, coord_out_rot = extractRect.findRotMaxRect(dummy, flag_opt=True, nbre_angle=4, flag_out='rotation', limit_image_size=50)
    #time_e = datetime.datetime.now() 
    #print (time_e - time_s).total_seconds()
     
    center_rot = ( old_div((dummy.shape[1]-1),2), old_div((dummy.shape[0]-1),2) )
    if max(center_rot)%2 == 0:
        center_rot = (center_rot[0]+1,center_rot[1]+1) 
    M_rot = cv2.getRotationMatrix2D(center_rot,angle,1)
    
    #rect_coord_ori_rot = extractRect.findRotMaxRect(dummy, flag_opt=True, flag_parallel =False,  nbre_angle=1)
    #rect_coord = []
    #for coord in rect_coord_zoom:
    #    rect_coord.append([scale_factor*coord[0],scale_factor*coord[1]])

    box = np.array(coord_out_rot)
    #_, thresh = cv2.threshold(dummy,1,255,cv2.THRESH_BINARY)
    #img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    #cnt = contours[0]
    #x,y,w,h = cv2.boundingRect(cnt)

    #rect = cv2.minAreaRect(cnt)
    #box = cv2.boxPoints(rect)
    #box = np.int0(box)
    j_min=int(max([np.array(box)[:,1].min(),0]))
    j_max=int(min([np.array(box)[:,1].max(),img1_.shape[1]-1]))
    i_min=int(max([np.array(box)[:,0].min(),0]))
    i_max=int(min([np.array(box)[:,0].max(),img1_.shape[0]-1]))
    
    img1_rot = cv2.warpAffine(img1_,M_rot,img1_.shape,flags=cv2.INTER_NEAREST,borderValue=0)
    img2_rot = cv2.warpAffine(img2_,M_rot,img2_.shape,flags=cv2.INTER_NEAREST,borderValue=0)
    
    # create a CLAHE object (Arguments are optional).
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img1_rot = clahe.apply(img1_rot[i_min:i_max,j_min:j_max])
    img2_rot = clahe.apply(img2_rot[i_min:i_max,j_min:j_max])
   
    #get different possible crop to remove possible apparition of my foot at the bottom of the images
    if flag_plot: 
        crop_bottom = [0]
    else:
        #crop_bottom = [0,60,120,180]
        crop_bottom = crop_bottom_sample  # MERDE

    imax_crop = [] 
    for crop_ in crop_bottom: 
        imax_crop_ = i_max - crop_
        if imax_crop_ - i_min > 100:
            imax_crop.append( imax_crop_ - i_min)
        else:
            imax_crop.append( None )
    

    #remove pixel contaminating with smoke
    diff = (np.array(img1_rot,dtype=np.float)-np.array(img2_rot,dtype=np.float))
    #idx_smoke = np.where(np.abs(diff)>20) # MERDE
    idx_smoke = np.where(np.abs(diff)>threshold_plume_grayscale)
    mask_smoke1 = np.zeros(diff.shape)
    mask_smoke1[idx_smoke] = 1
    
    #consider the plume only if cluster is large
    s = [[0,1,0], \
         [1,1,1], \
         [0,1,0]] # for diagonal
    label, num_cluster = ndimage.label(mask_smoke1, structure=s )
    mask_smoke = np.zeros(diff.shape)

    #print num_cluster
    #plt.imshow(mask_smoke1); plt.show()
    #pdb.set_trace()

    for i_cluster in range(num_cluster):
        idx = np.where(label == i_cluster+1)
        fraction_cluster = old_div(1.*len(idx[0]),(mask_smoke1.shape[0]*mask_smoke1.shape[1]))
        if  fraction_cluster > .03 : # we consider the plume 
            mask_smoke[idx] = 1


    #compute metric
    mse_ = []; ssim_ = []; corelation_ = []; coverage_ = []; smoke_coverage_ = []
    idx_mask_ref_image = np.where(img2_[:,:] > 0)
    for ii_crop, imax_crop_ in enumerate(imax_crop):
        
        if imax_crop_ is not None:
            
            img1_ssim_ = clahe.apply(img1_rot[:imax_crop_,:])
            img2_ssim_ = clahe.apply(img2_rot[:imax_crop_,:])

            if (ii_crop == 0) & (flag_plot) :
                img1_ssim = np.copy(img1_ssim_)
                img2_ssim = np.copy(img2_ssim_)

            mask_smoke_ = mask_smoke[:imax_crop_,:]
            idx_clean = np.where(mask_smoke_!=1)
            idx_smoky = np.where(mask_smoke_==1)

            #root mean square
            #mse_.append( np.round( mse_here(img1_ssim_, img2_ssim_) , 2) )
            mse_.append(-1)
            
            #compute structural similarity
            #ssim_.append(np.round( ssim_here( img1_ssim_,img2_ssim_,                            \
            #                   dynamic_range=img2_ssim_.max() - img2_ssim_.min() )   , 2 ) ) 
            ssim_.append(-1)

            #correlation
            corelation_.append(np.round( np.corrcoef(img1_ssim_[idx_clean],img2_ssim_[idx_clean])[0][1], 2) )
       
            #coverage
            coverage_.append( old_div(1.*len(idx_clean[0]),(len(idx_mask_ref_image[0]))) )


            smoke_coverage_.append( old_div(1.*len(idx_smoky[0]),(len(idx_mask_ref_image[0]))) )

            #plt.imshow(img1_ssim_,cmap=mpl.cm.Greys_r)
            #plt.imshow(np.ma.masked_where(mask_smoke!=1,diff),alpha=.2)
            #plt.show()
            #pdb.set_trace()
            

        else:
            mse_.append(0)
            ssim_.append(0)
            corelation_.append(0)
            coverage_.append(0)
            smoke_coverage_.append(0)


    if flag_plot:
        #print ''
        #print i_min,i_max
        #print j_min,j_max
        mpl.rcdefaults()
        fig = plt.figure(figsize=(14,8))
        ax=plt.subplot(131)
        ax.imshow(img1_ssim,cmap=cm.Greys)
        ax.set_title('new')

        ax=plt.subplot(132)
        ax.imshow(img2_ssim,cmap=cm.Greys)
        ax.set_title('ref')
        
        ax=plt.subplot(133)
        ax.imshow(np.abs(img2_ssim-img1_ssim),cmap=cm.Greys)
        ax.set_title('|ref-new|')
        plt.show()

        #if inputImage != None:
        #    img_in, img_ref, img_backgrd = inputImage
        #    np.save('./merde_fromReStart',[img_in, img_ref, img_backgrd])

        #pdb.set_trace()

    return np.array(mse_) , np.array(ssim_) , np.array(corelation_) , np.array(coverage_), np.array(smoke_coverage_)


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


###########################################################
def get_color_histogram(img):

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hist = cv2.calcHist([imgRGB], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist,hist,0,255,cv2.NORM_MINMAX)
    hist = hist.flatten()

    return hist


###########################################################
def check_color_histogram(img,hist_previous):

    hist_new = get_color_histogram(img)

    corr = cv2.compareHist(hist_previous, hist_new, cv2.HISTCMP_CORREL)
    #plt.bar(np.arange(hist_previous.shape[0]),hist_previous)
    #plt.bar(np.arange(hist_new.shape[0]),hist_new,color='r')
    #plt.show()
    if corr < .5: 
        flag_ok = False
    else:
        flag_ok = True

    return flag_ok, hist_new 


##################################################
def plot_match_gcp(img1,src_pts,img_ref,dst_pts,norme, similarity):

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
        ax.text(x,y,label,color='w')
    ax.set_title('ref; mse = {:6.3f}, ssim = {:6.3f} '.format(norme, similarity))
    plt.show()


##################################################
def load_geo_img(img_ref_filename, img_ref_filename_ir, img_bckgrd, flag_ir, suffix_image_name, M_corReg_ir_vis, outDir, calibration_matrix=None):
    
    img_ref_filename_id = int(os.path.basename(img_ref_filename).split(suffix_image_name)[-1].split('.')[0])
    try:
        M_last, _ , _ , _ , _ , _ , _ , _ =  np.load(outDir+'Homo_im2im_{:06d}.npy'.format(img_ref_filename_id))
    except ValueError:
        M_last, _ , _ , _             =  np.load(outDir+'Homo_im2im_{:06d}.npy'.format(img_ref_filename_id))

    img1  = load_image(img_ref_filename, calibration_matrix=calibration_matrix, flag_numpy=False)
    
    if flag_ir:
        img_ir = cv2.imread(img_ref_filename_ir)
        img1_ir = np.zeros_like(img1)
        for i_band in range(3):
            img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                     (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
    
    M = np.copy(M_last)
    img1_geo = np.zeros_like(img_bckgrd)
    if flag_ir: 
        img1_ir_geo = np.zeros_like(img_bckgrd)
    else:
        img1_ir_geo = None

    for i_band in range (3):
        img1_geo[:,:,i_band]                = cv2.warpPerspective(img1[:,:,i_band],    M, (img1_geo.shape[1],      img1_geo.shape[0]), borderValue=0, flags=cv2.INTER_NEAREST)
        if flag_ir: img1_ir_geo[:,:,i_band] = cv2.warpPerspective(img1_ir[:,:,i_band], M, (img1_ir_geo.shape[1],img1_ir_geo.shape[0]), borderValue=0, flags=cv2.INTER_NEAREST)

    return img1_geo, img1_ir_geo, M


###############################################################
def define_correlation_limit(nbre_missed_frame, \
                             imgs_filename_ref_arr, img1_filename_id, suffix_image_name):
    
    correlation_limit_bad = .75
    if nbre_missed_frame > 3:
        correlation_limit_bad = .60
   
    if len(imgs_filename_ref_arr) >= 1:
        id_last_ref = imgs_filename_ref_arr[-1]
        nbre_frame_past_since_last_ref = img1_filename_id - id_last_ref
    else:
        nbre_frame_past_since_last_ref = -1

    correlation_limit_good = .9
    cover_ratio_arr_limit = .6
    if  (nbre_frame_past_since_last_ref) >= 5:
        correlation_limit_good = .85
        cover_ratio_arr_limit  = .55
    if  (nbre_frame_past_since_last_ref) >= 10:
        correlation_limit_good = .80
        cover_ratio_arr_limit  = .55
    if  (nbre_frame_past_since_last_ref) >= 15:
        correlation_limit_good = .75
        cover_ratio_arr_limit  = .55
    if  (nbre_frame_past_since_last_ref) >= 20:
        correlation_limit_good = .7
        cover_ratio_arr_limit  = .50


    '''
    correlation_limit_bad = .75
    if nbre_missed_frame > 3: 
        correlation_limit_bad = .7
    if nbre_missed_frame > 5:
        correlation_limit_bad = .65
    if nbre_missed_frame > 10:
        correlation_limit_bad = .6



    correlation_limit_good =.9
    if img_ref_filename_possible_next == 'nothing':
        if len(imgs_filename_ref_arr) > 1:

            id_last_ref = int(os.path.basename(imgs_filename_ref_arr[-1]).split(suffix_image_name)[-1].split('.')[0])
            nbre_frame_past_since_last_ref = img1_filename_id - id_last_ref
            
            if  (nbre_frame_past_since_last_ref) > 10:
                correlation_limit_good = .9
                cover_ratio_arr_limit  = .45
            if  (nbre_frame_past_since_last_ref) > 15:
                correlation_limit_good = .85
                cover_ratio_arr_limit  = .45
            if  (nbre_frame_past_since_last_ref) > 20:
                correlation_limit_good = .80
                cover_ratio_arr_limit  = .45
            if  (nbre_frame_past_since_last_ref) > 25:
                correlation_limit_good = .75
                cover_ratio_arr_limit  = .45
            if  (nbre_frame_past_since_last_ref) > 30:
                correlation_limit_good = .75
                cover_ratio_arr_limit  = .40


        else: 
            nbre_frame_past_since_last_ref = -1
            
        nbre_frame_past_since_last_ref_possible = -1


    else:
        img_filename_id_last_ref_possible = int(os.path.basename(img_ref_filename_possible_next).split(suffix_image_name)[-1].split('.')[0])
        nbre_frame_past_since_last_ref_possible = (img1_filename_id - img_filename_id_last_ref_possible)
    
        if nbre_frame_past_since_last_ref_possible > 10.:
            correlation_limit_good = .9
            cover_ratio_arr_limit  = .45
        if nbre_frame_past_since_last_ref_possible > 20.:
            correlation_limit_good = .8
            cover_ratio_arr_limit  = .45
        if nbre_frame_past_since_last_ref_possible > 30.:
            correlation_limit_good = .75
            cover_ratio_arr_limit  = .40
        
        nbre_frame_past_since_last_ref = -1
    '''
    return cover_ratio_arr_limit, correlation_limit_bad, correlation_limit_good, nbre_frame_past_since_last_ref


####################################################
def warp_metrics_from_ref_image_star(arg):
    return warp_metrics_from_ref_image(*arg)


####################################################
def warp_metrics_from_ref_image(img_ref_filename_id,\
                                img1, img1_ir, img_backgrd,\
                                cover_ratio_arr_limit, calibration_matrix, flag_ir, suffix_image_name, M_corReg_ir_vis,\
                                outDir, path_vis, path_ir,\
                                crop_bottom_sample,threshold_plume_grayscale):
    
    dummy_homography  = -1*np.ones([3,3])
    dummy_img1_geo    = -1*np.ones(img_backgrd.shape)
    dummy_img1_ir_geo = -1*np.ones(img_backgrd.shape)
    
    #set image name
    img_ref_filename =  path_vis + suffix_image_name + '{:04d}.JPG'.format(img_ref_filename_id)
    if flag_ir: 
        img_ref_filename_ir = path_ir + 'ir-' + '{:04d}.JPG'.format(img_ref_filename_id)
    else:
        img_ref_filename_ir = None
    
    #-----------------------------
    #load image ref
    #-----------------------------
    img_ref, img_ir_ref, _  = load_geo_img(img_ref_filename,img_ref_filename_ir, img_backgrd, flag_ir, suffix_image_name,    \
                                                         M_corReg_ir_vis, outDir, calibration_matrix=calibration_matrix)


    #-----------------------------
    # compute Homography
    #-----------------------------
    homography, src_pts, dst_pts, nbre_matchingPt1, nbre_matchingPt2 = warpImage(img1, img_ref, img1_ir=img1_ir, img_ir_ref=img_ir_ref, img_backgrd=img_backgrd )


    #-----------------------------
    # test Homography Matrix
    #-----------------------------
    if (homography[0][0] == -999.): 
        return 'no homo  ' , -1,-1.,-1.,-1.,-1.,-1., dummy_homography, dummy_img1_geo, dummy_img1_ir_geo, -1., -1.
    if (homography[0][0] == -888.): 
        return 'nbre pt <' , -1,-1.,-1.,-1.,-1.,-1., dummy_homography, dummy_img1_geo, dummy_img1_ir_geo, -1., -1.


    #-----------------------------
    # warp images
    #-----------------------------
    img1_geo = np.zeros_like(img_ref)
    if flag_ir:img1_ir_geo = np.zeros_like(img_ir_ref)
    for i_band in range (3): 
        img1_geo[:,:,i_band]               = cv2.warpPerspective(img1[:,:,i_band],    homography, (img_ref.shape[1],img_ref.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
        if flag_ir:img1_ir_geo[:,:,i_band] = cv2.warpPerspective(img1_ir[:,:,i_band], homography, (img_ref.shape[1],img_ref.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
   
    if not flag_ir:
        img1_ir_geo = None

    #-----------------------------------
    # compute metrics
    #-----------------------------------
    norme_arr, similarity_arr, correlation_arr, cover_ratio_arr , smoke_coverage_arr  = compute_Image_comparison_metrics(img1_geo, img_ref, \
                                                                                                                         crop_bottom_sample       =crop_bottom_sample, \
                                                                                                                         threshold_plume_grayscale=threshold_plume_grayscale)
    

    idx_coverage_ok = np.where( cover_ratio_arr >= cover_ratio_arr_limit )
    if len(idx_coverage_ok[0]) > 0 : 
        idx_correlation_max = correlation_arr[idx_coverage_ok].argmax()
        idx = idx_coverage_ok[0][idx_correlation_max]
    else: 
        idx = cover_ratio_arr.argmax()

    norme       = norme_arr[idx]
    similarity  = similarity_arr[idx]
    correlation = correlation_arr[idx]
    cover_ratio = cover_ratio_arr[idx]
    smoke_coverage = smoke_coverage_arr[idx]

    return 'warped'  ,idx, norme, similarity, correlation, cover_ratio, smoke_coverage,homography, img1_geo, img1_ir_geo, nbre_matchingPt1, nbre_matchingPt2


##################################################
def georef_one_image(img1_filename, img1_filename_ir,\
                     img1_filename_id, img_ref_filename_id, \
                     img1, img1_ir, img_backgrd,\
                     nbre_missed_frame,\
                     imgs_filename_id_ref_arr,\
                     hist_previous,\
                     static_input, flag_mode = 'georef'):

    #flag_mode = 'georef' or 'backgrd'

    calibration_matrix, M_corReg_ir_vis,                 \
            suffix_image_name_vis, suffix_image_name_ir,fireName, \
            path_vis, path_ir,path_instrument,outDir,outDirImage,outDir_ir_Image,\
            flag_ir,  \
            nbre_missed_ref_frame_limit, nbre_frame_past_since_last_ref_limit,nbre_missed_frame_limit,\
            crop_bottom_sample, threshold_plume_grayscale \
            = static_input
    

    print(flag_mode + ' ', os.path.basename(img1_filename), img_ref_filename_id, end=' ')  
    sys.stdout.flush()

    #-----------------------------
    # load image
    #-----------------------------
    img1  = load_image(img1_filename, calibration_matrix=calibration_matrix, flag_numpy=False)
    if flag_ir: 
        #load sync ir image and map it on the vis
        #img_ir_gray = cv2.cvtColor(cv2.imread(path_ir+os.path.basename(img1_filename)), cv2.COLOR_BGR2GRAY)
        img_ir  = cv2.imread(path_ir+os.path.basename(img1_filename_ir))
        img1_ir = np.zeros_like(img1)
        for i_band in range(3):
            img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                             (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
    else:
        img1_ir = None
    

    #-----------------------------
    # check color
    #-----------------------------
    if flag_mode == 'backgrd':
        flag_color, hist = check_color_histogram(img1,hist_previous)
        if flag_color:
            hist_previous = hist
        else:
            print('skip, color issue')
            nbre_missed_frame += 1
            if nbre_missed_frame > nbre_missed_frame_limit:
                sys.exit()
            return 'bad color', None, None, img_backgrd,                                  \
                                None,                                               \
                                nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id

    #-----------------------------
    # if there is gcp available we use them to reset the image
    #-----------------------------
    if os.path.isfile(path_instrument+'cfPixel_'+fireName+'_'+os.path.basename(img1_filename).split('.')[0]+'.pts'):
   
        img1  = load_image(img1_filename, calibration_matrix=calibration_matrix, flag_numpy=False)
        if flag_ir: 
            #load sync ir image and map it on the vis
            #img_ir_gray = cv2.cvtColor(cv2.imread(path_ir+os.path.basename(img1_filename)), cv2.COLOR_BGR2GRAY)
            img_ir  = cv2.imread(path_ir+os.path.basename(img1_filename))
            img1_ir = np.zeros_like(img1)
            for i_band in range(3):
                img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                                 (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
        else:
            img1_ir = None


        M_last, img1_geo = geoRef_fromgcp(fireName,img1_filename,    img1,        grid_e, grid_n,path_instrument,utm_pts,suffix_image_name_vis,outDir)
        if flag_ir: img1_ir_geo = warp_ir(img1_filename, path_ir, M_corReg_ir_vis, M_last, img1_geo ) 
        

        #set as ref
        img_ref    = np.copy(np.uint8(img1_geo))
        if flag_ir: img_ir_ref = np.copy(np.uint8(img1_ir_geo))
        img_ref_filename_id = img1_filename_id
        
        print('reset from gcp') 
        nbre_missed_frame = 0

        plot_image(img1_geo, outDirImage+os.path.basename(img1_filename))
        if flag_ir: plot_image(img1_ir_geo, outDir_ir_Image+os.path.basename(img1_filename))
        
        
        i += 1
        #last_max_corr     = -999
        #last_max_corr_cov = -999
        return 'gcp found',  None, None, img_backgrd,                                  \
                            homography,                                               \
                            nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id

    #-----------------------------------
    # evalute metrics control threshold
    #-----------------------------------
    cover_ratio_arr_limit,                             \
        correlation_limit_bad, correlation_limit_good, \
        nbre_frame_past_since_last_ref =               \
                                                   define_correlation_limit(nbre_missed_frame,                              \
                                                                            imgs_filename_id_ref_arr, img1_filename_id, suffix_image_name_vis)
    
    #-----------------------------------
    # warp image and get metrics for selected ref image
    #-----------------------------------
    flag_warped, idx_crop,                                               \
            norme, similarity, correlation, cover_ratio, smoke_coverage, \
            homography, img1_geo, img1_ir_geo,                           \
            nbreMatchingPt_1, nbreMatchingPt_2                           \
                                                                      = warp_metrics_from_ref_image(img_ref_filename_id,                 \
                                                                                                    img1, img1_ir, img_backgrd,                            \
                                                                                                    cover_ratio_arr_limit,calibration_matrix,              \
                                                                                                    flag_ir, suffix_image_name_vis, M_corReg_ir_vis, outDir,path_vis,path_ir,\
                                                                                                    crop_bottom_sample,threshold_plume_grayscale)
    #last_max_corr_ = max([last_max_corr,correlation])
    #if last_max_corr_ == correlation:   
    #    last_max_corr     = last_max_corr_
    #    last_max_corr_cov = cover_ratio + smoke_coverage
   
    if flag_warped != 'warped':
        print('{:>5.2} | {:>4.2} | {:>4.2} ||  {:>6} | {:>6} || '.format('', '', '', '', ''), end=' ')
        print(flag_warped, ' || ', end=' ')
    else:
        print('{:>5.2f} | {:>4.2f} | {:>4.2f} || {:>6d} | {:>6d} || '.format(correlation, cover_ratio, smoke_coverage, int(nbreMatchingPt_1), int(nbreMatchingPt_2)), end=' ')
        print('{:>10d} || '.format(idx_crop), end=' ') 
    sys.stdout.flush()

    #plot_match_gcp(img1,src_pts,img_ref,dst_pts,norme, similarity)
    #compute_Image_comparison_metrics(img1_geo, img_ref ,flag_plot=True, inputImage=[img1,img_ref,img_backgrd])


    #-----------------------------------
    # if bad job
    #-----------------------------------
    flag_save_from_bad = False
    if ((correlation < .75) | (flag_warped != 'warped'))                                     \
        |                                                                                    \
        ( (  (correlation < correlation_limit_good)                                         |\
             (np.round(cover_ratio,2) + np.round(smoke_coverage,2) < cover_ratio_arr_limit)) \
          & (nbre_frame_past_since_last_ref >= nbre_frame_past_since_last_ref_limit) ):

        print(' bad', '  {:>4d}  {:>4d}  '.format(nbre_missed_frame,nbre_frame_past_since_last_ref))

        if len(imgs_filename_id_ref_arr) > 0:
            
            input_ref=[]; args = []
            for img_ref_filename_id_  in reversed(imgs_filename_id_ref_arr):
                #if img_ref_filename_ == img_ref_filename :
                #    continue
                input_ref.append(img_ref_filename_id_)
                args.append([img_ref_filename_id_,                    \
                             img1, img1_ir, img_backgrd,                         \
                             cover_ratio_arr_limit,calibration_matrix,           \
                             flag_ir, suffix_image_name_vis, M_corReg_ir_vis, outDir,path_vis,path_ir,\
                             crop_bottom_sample,threshold_plume_grayscale])
            
            #print '--', len(args), cover_ratio_arr_limit, correlation_limit_good
            flag_parallel = True
            #split args on bunch of i_bunch
            i_bunch = 2 * multiprocessing.cpu_count()
            ii_start = np.arange(0,len(args),i_bunch)
            ii___end = [min([ii_start[ii] + i_bunch,len(args)-1]) for ii in range(len(ii_start))]

            all_correlation = []; all_coverage = []; all_smoke_coverage = []; all_idx_args = []
            flag_image_ref_found = False
            
            
            for i_iteration, (is_,ie_) in enumerate(zip(ii_start,ii___end)):
                
                enum = args[is_:ie_]
                if is_ == ie_ : enum = args

                
                if flag_parallel: 
                    print('scanning saved ref images: {:5.2f}% \r'.format(np.round(old_div(100.*is_,ii___end[-1]),2)), end=' ')
            
                    # set up a pool to run the parallel processin_g
                    cpus = multiprocessing.cpu_count()
                    pool = multiprocessing.Pool(processes=cpus)
                   
                    # then the map method of pool actually does the parallelisation  
                    results = pool.map(warp_metrics_from_ref_image_star, enum)
                    pool.close()
                    pool.join()
                   
                else:     

                    results = []
                    for i_backward, arg in enumerate(enum):

                        print(os.path.basename(img1_filename), arg[0], end=' ') 
                        sys.stdout.flush()

                        result = warp_metrics_from_ref_image_star(arg)
                        results.append(result)
        
                        if result[0] != 'warped':
                            print('{:>5.2} | {:>4.2} | {:>4.2} || {:>4.2} | {:>4.2} || '.\
                                  format('','','','',''), end=' ')
                            print('{:>10d} || '.format(result[1]), result[0])
                        else:
                            print('{:>5.2f} | {:>4.2f} | {:>4.2f} || {:>4.2f} | {:>4.2f} || '.\
                                  format(result[4], result[5], result[6], result[10], result[11]), end=' ')
                            print('{:>10d} || '.format(result[1]))  
                        sys.stdout.flush()
              
                
                cover_ratio_tot    =  np.array([ results[ii][5]+results[ii][6] for ii in range(len(results))])
                smoke_coverage_tot =  np.array([ results[ii][6] for ii in range(len(results))])
                correlation_tot    =  np.array([ results[ii][4] for ii in range(len(results))])

                [all_correlation.append(   results[ii][4]        ) for ii in range(len(results))]
                [all_coverage.append(      cover_ratio_tot[ii]   ) for ii in range(len(results))]
                [all_smoke_coverage.append(smoke_coverage_tot[ii]) for ii in range(len(results))]
                [all_idx_args.append(      ii                    ) for ii in range(is_,ie_+1)]
               
                #all_correlation_arr        = np.array(all_correlation)
                #all_coverage_arr           = np.array(all_coverage)
                #all_smoke_coverage_arr     = np.array(all_smoke_coverage)
                #all_idx_args_arr           = np.array(all_idx_args)

                if nbre_frame_past_since_last_ref > nbre_frame_past_since_last_ref_limit: # need to find a new ref
                    idx_ok = np.where( (cover_ratio_tot >= cover_ratio_arr_limit) & (smoke_coverage_tot < .2)  & (correlation_tot > correlation_limit_good) )
                else:
                    idx_ok = np.where( (cover_ratio_tot >= .4)                    &                              (correlation_tot > correlation_limit_bad ) )
                
                if len(idx_ok[0]) > 0 : 

                    flag_image_ref_found = True

                    idx_correlation_max = np.array( [results[ii][4] for ii in range(len(results))])[idx_ok].argmax()
                    idx = idx_ok[0][idx_correlation_max]
                    
                    norme          = results[idx][2]
                    similarity     = results[idx][3] 
                    correlation    = results[idx][4]
                    cover_ratio    = results[idx][5] 
                    smoke_coverage = results[idx][6] 
                   
                    img_ref_filename_id = input_ref[is_+idx] 
                    try :
                        homography  = results[idx][7]
                    except ValueError: 
                        pdb.set_trace()
                    img1_geo    = results[idx][8]
                    img1_ir_geo = results[idx][9] 
                    idx_crop    = results[idx][1]
                    i_backward  = is_+idx

                    nbreMatchingPt_1 = int(results[idx][10])
                    nbreMatchingPt_2 = int(results[idx][11])

                    print(os.path.basename(img1_filename), img_ref_filename_id, end=' ') 
                    print('{:>5.2f} | {:>4.2f} | {:>4.2f} ||  {:>6d} | {:>6d} || '.format(correlation, cover_ratio, smoke_coverage,nbreMatchingPt_1,nbreMatchingPt_2), end=' ')
                    print('  {:>3d} | {:>3d} || '.format(i_backward, idx_crop ), end=' ') 
                    
                    flag_save_from_bad = True
                    
                    break
            
            all_coverage    = np.array(all_coverage)
            all_correlation = np.array(all_correlation)
            all_idx_args    = np.array(all_idx_args)
           
            if not flag_image_ref_found:
                idx_ok = np.where( (all_coverage >= .4) & (all_correlation >.6) )
                if len(idx_ok[0]) > 0 : 

                    flag_image_ref_found = True

                    idx = all_correlation[idx_ok].argmax()
                    flag_warped, idx_crop, norme, similarity, correlation, cover_ratio, smoke_coverage, homography, img1_geo, img1_ir_geo, nbreMatchingPt_1, nbreMatchingPt_2 = \
                                                                                                                                  warp_metrics_from_ref_image_star(args[idx_ok[0][idx]])
                    img_ref_filename_id = input_ref[idx_ok[0][idx]]

                    print(os.path.basename(img1_filename), img_ref_filename_id, end=' ') 
                    print('{:>5.2f} | {:>4.2f} | {:>4.2f} | {:>4.2f} | {:>4.2f} |low'.format(correlation, cover_ratio, smoke_coverage, nbreMatchingPt_1, nbreMatchingPt_2), end=' ')
                    print(' {:>3d} |{:>3d} || '.format(idx_ok[0][idx], idx_crop ), end=' ') 
                    
                    flag_save_from_bad = True
                
            if not flag_image_ref_found:
                np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[None,None,None,None, None,None,None, None ])
                                    
                img_ref_filename_id = imgs_filename_id_ref_arr[-1]
                nbre_missed_frame += 1
                if (flag_mode == 'georef') & (nbre_missed_frame > nbre_missed_frame_limit):
                    sys.exit()
                print('-- skipped') 
                return 'skiped', None, None, img_backgrd,                                   \
                                 homography,                                                \
                                 nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id
            
        else:
            np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[None,None,None,None, None,None,None, None ])
            
            img_ref_filename_id = imgs_filename_id_ref_arr[-1]
            i += 1
            #last_max_corr     = -999
            #last_max_corr_cov = -999
            nbre_missed_frame += 1
            if nbre_missed_frame > nbre_missed_frame_limit:
                sys.exit()
            print('-- skipped')
            return 'skipped',None, None, img_backgrd,                                   \
                                 homography,                                                \
                                 nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id

    #-----------------------------------
    # if good job
    #-----------------------------------
    print(' ok ', end=' ') 
    #i_backward = -1                    
    nbre_missed_frame = 0

    plot_image(img1_geo, outDirImage+os.path.basename(img1_filename))
    if flag_ir:plot_image(img1_ir_geo, outDir_ir_Image+os.path.basename(img1_filename))
   
    #last_max_corr     = -999
    #last_max_corr_cov = -999


    #-----------------------------------
    # update the ref image
    #-----------------------------------
    print('  {:>4d}  {:>4d}  '.format(nbre_missed_frame, nbre_frame_past_since_last_ref)) 
    flag_in_ref_images = False
    if flag_save_from_bad :
        print('--')
    #add imagein the list of possible ref image
    if (np.round(correlation,2) >= correlation_limit_good)                             &\
       (np.round(cover_ratio,2) + np.round(smoke_coverage,2) >= cover_ratio_arr_limit) &\
       (np.round(smoke_coverage,2)<.2) :
        if img1_filename_id not in imgs_filename_id_ref_arr:
            imgs_filename_id_ref_arr.append(img1_filename_id)
            flag_in_ref_images = True

    #set ref to the last one
    #if i>1:
    #    #reset image ref to the last one 
    #    i_backward -= 1
    #    img_ref_filename = imgs_filename_ref_arr[i_backward]
    #    #img_ref, img_ir_ref, img_ref_filename =  load_geo_img(imgs_filename_ref_arr[i_backward],img_backgrd,\
    #    #                                                      flag_ir,suffix_image_name_vis,M_corReg_ir_vis,outDir,calibration_matrix=calibration_matrix)
    #if i == 1:
    #    imgs_filename_ref_arr.append(img_ref_filename)
   

    #-----------------------------------
    # save info from this iteration
    #-----------------------------------
    np.save(outDir+'Homo_im2im_{:06d}'.format(img1_filename_id),[homography,                      \
                                                                 img_ref_filename_id,                                     \
                                                                 similarity, correlation, cover_ratio, smoke_coverage, \
                                                                 nbre_frame_past_since_last_ref, flag_in_ref_images    ])

    return 'georef', img1_geo, img1_ir_geo, img_backgrd,     \
                     homography,                             \
                     nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id

###################################################
#if __name__ == '__main__':
###################################################
def test(fireName, ignitionTime, endTime, inputConfig, grid_e, grid_n, plotMask, utm_pts, flag_keepinputGrid=True):   
    
    flag_create_bckgrd = inputConfig.params_2DFS['create_bckgrd'] #= True
    
    if  'do_georef_vis' in inputConfig.params_2DFS:
        flag_georef = inputConfig.params_2DFS['do_georef_vis']
    else:
        flag_georef = True
    flag_im2im_no_resume = inputConfig.params_2DFS['resume_visGeoref'] # False #start again from scratch
    
    flag_ros             = inputConfig.params_2DFS['do_ros']
    flag_load_frames     = False # False used npy array
    flag_map_arrivalTime = False

    root = inputConfig.params_2DFS['root']+ 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' # '/home/paugam/2014_SouthAfrica/Postproc/Shabeni1/'
    dir_vis_raw = inputConfig.params_2DFS['dir_vis'][:-1]+'_raw/' #'helicopter_gopro_raw/'
    dir_vis     = inputConfig.params_2DFS['dir_vis']              #'helicopter_gopro/'
    path_data   =  inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in']
   
    root_postproc = root + 'Postproc/' + inputConfig.params_2DFS['dir_postproc']+  '/'
    
    start_image_number = inputConfig.params_2DFS['first_image_id_fire']

    if inputConfig.params_2DFS['dir_ir'] is not None:
        dir_ir_raw  = inputConfig.params_2DFS['dir_ir'][:-1]+'_raw/'
        dir_ir      = inputConfig.params_2DFS['dir_ir']
    else: 
        dir_ir_raw  = None
        dir_ir      = None

    camera_type = inputConfig.params_2DFS['vis_camera_type'] #'gopro'
    if camera_type is not None:
        calibration_matrix = np.load('../data_static/CameraCalibration/calibration_'+camera_type+'.npy')
    else: 
        calibration_matrix = None

    if dir_ir_raw is not None:
        flag_ir = True
    else:
        flag_ir = False

    dir_homography = inputConfig.params_2DFS['dir_vis'][:-1] + '_homo/' #'helicopter_gopro_homo/'
    
    crop_bottom_sample = inputConfig.params_2DFS['crop_bottom_sample']
    threshold_plume_grayscale = inputConfig.params_2DFS['threshold_plume_grayscale']

    resize_ir_frame_ratio = 10  # 2m grid for the ros diagnostic
    dt_time_line          = 5
    time_threshold        = 5. # time threshold for arrival time estimation

    path_instrument = root + 'Instruments_Location/'
    path_vis        = root + dir_vis_raw
    if flag_ir:
        path_ir         = root + dir_ir_raw
    else:
        path_ir = None

    outDir          = root + dir_homography
    outDirImage     = root + dir_vis
    if flag_ir :
        outDir_ir_Image = root + dir_ir
    else:
        outDir_ir_Image = None
    
    if flag_ros: 
        outDirRos = root + 'ros/'
    else:
        outDirRos = None

    if (flag_georef) & (not flag_im2im_no_resume):
        if os.path.isdir(outDir)     : shutil.rmtree(outDir)
        if os.path.isdir(outDirImage): shutil.rmtree(outDirImage)
        if flag_ir :
            if os.path.isdir(outDir_ir_Image): shutil.rmtree(outDir_ir_Image)
    ensure_dir(outDir)
    ensure_dir(outDirImage)

    if flag_ir :
        ensure_dir(outDir_ir_Image)
    if outDirRos is not None: 
        ensure_dir(outDirRos)
  
    #link original image to dir_vis_raw
    if not os.path.isdir(path_vis):
        ensure_dir(path_vis)
        data_in = glob.glob(path_data+dir_vis+'*')
        for file_ in data_in:
            os.symlink(file_, path_vis+'/'+os.path.basename(file_))


    #get list of image to process and load ref image
    #-----------------------------------------------
    imgs_filename= np.array(sorted(glob.glob(path_vis+'*.png')))
    if flag_ir: imgs_filename_ir= np.array(sorted(glob.glob(path_ir+'*.png')))
    if len(imgs_filename) == 0:
        imgs_filename= np.array(sorted(glob.glob(path_vis+'*.JPG')))
        if flag_ir: imgs_filename_ir= np.array(sorted(glob.glob(path_ir+'*.JPG')))
    if len(imgs_filename) == 0:
        print('no image found in ', path_vis)
        pdb.set_trace()

    #get suffix_image_name
    # foro vis
    file_name_tmp = os.path.basename(imgs_filename[0])
    for i_cc, cc in enumerate(file_name_tmp):
        if cc.isdigit():
            break
    suffix_image_name_vis = file_name_tmp[:i_cc]
   
    if flag_ir :
        #for ir
        file_name_tmp = os.path.basename(imgs_filename_ir[0])
        for i_cc, cc in enumerate(file_name_tmp):
            if cc.isdigit():
                break
        suffix_image_name_ir = file_name_tmp[i_cc-2:i_cc]
    else:
        suffix_image_name_ir = None

    imgs_filename_id = []
    for img1_filename in imgs_filename:
        imgs_filename_id.append(int(os.path.basename(img1_filename).split(suffix_image_name_vis)[-1].split('.')[0]))
    imgs_filename_id = np.array(imgs_filename_id,dtype=np.int)
    
    imgs_filename_all    = np.copy(imgs_filename)
    if flag_ir: imgs_filename_ir_all    = np.copy(imgs_filename_ir)
    imgs_filename_id_all = np.copy(imgs_filename_id)

    if start_image_number is not None:
        idx = np.where(imgs_filename_id >= start_image_number )
        imgs_filename   = imgs_filename[idx]
        if flag_ir: imgs_filename_ir = imgs_filename_ir[idx]
        imgs_filename_id = imgs_filename_id[idx]


    #generate a higher resolution grid for the visible
    #-------------------
    if not flag_keepinputGrid:
        dx = grid_e[1,0]-grid_e[0,0]
        dy = grid_n[0,1]-grid_n[0,0]
        dxy_ir = np.sqrt(dx*dy)
        extent = grid_e[-1,0]-grid_e[0,0] + dxy_ir
        dxy, grid_e, grid_n = defineGrid(utm_pts[0,:].mean(),utm_pts[1,:].mean(),box_size=extent,res = .5*dxy_ir)
   
    #plt.imshow(grid_e); plt.show()
    #pdb.set_trace()

    img_ref_filename    = path_vis + inputConfig.params_2DFS['vis_image_ref'] #imgs_filename_all[0]
    img_ref_filename_id = int(os.path.basename(img_ref_filename).split(suffix_image_name_vis)[-1].split('.')[0])
    if flag_ir:
        img_ref_filename_ir = imgs_filename_ir_all[0]
    img_ref_raw = load_image(img_ref_filename, calibration_matrix=calibration_matrix, flag_numpy=False)
    nx_img_raw, ny_img_raw = img_ref_raw.shape[:2]
    
    #georeference first image
    #------------------------
    M_geoRef, img_ref = geoRef_fromgcp(fireName,img_ref_filename,img_ref_raw,grid_e, grid_n,path_instrument,utm_pts,suffix_image_name_vis,outDir)
    
    if (not flag_im2im_no_resume):
        plot_image(img_ref,outDirImage+os.path.basename(img_ref_filename))

    if flag_ir:
        #coregister ir and vis
        #------------------------
        gcp_file = path_data+'ir_vis.pts'
        M_corReg_ir_vis = coreg_ir_vis(gcp_file)
        
        #warp ref ir
        img_ir_ref = warp_ir(img_ref_filename_ir, path_ir, M_corReg_ir_vis, M_geoRef, img_ref ) 
    
        if (flag_georef) & (not flag_im2im_no_resume):
            plot_image(img_ir_ref,outDir_ir_Image+os.path.basename(img_ref_filename))

    else:
        img_ir_ref  = None
        M_corReg_ir_vis = None
    
    #plt.imshow(np.transpose(img_ref,(1,0,2)),origin='lower',interpolation='nearest')    
    #plt.contour(cv2.cvtColor(img_ir_ref, cv2.COLOR_BGR2GRAY),interpolation='nearest')
    #plt.show()
    #pdb.set_trace()

    #create bckground image
    ##############################
    if flag_create_bckgrd:
        # here the ir background is kept constant
        
        if os.path.isfile(root+'white_frame_mask_vis.npy'):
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
        else:
            mask_white_frame = None

        _, img1_ref = geoRef_fromgcp(fireName,img_ref_filename,load_image(img_ref_filename,calibration_matrix=calibration_matrix, flag_numpy=False),\
                                     grid_e, grid_n,path_instrument,utm_pts,suffix_image_name_vis,outDir)
        img_backgrd = None
        idx_ = np.arange(1,imgs_filename_all.shape[0],inputConfig.params_2DFS['increment_bckgrd_image']) # MERDE
        i_start = 0
    
        img1_filename_id_start = imgs_filename_id_all[idx_][0]
        hist_previous = get_color_histogram(load_image(imgs_filename_all[0], calibration_matrix=calibration_matrix, flag_numpy=False))

        nbre_missed_frame = 0
        nbre_missed_frame_limit = 10
        
        imgs_filename_id_ref_arr = []
        imgs_filename_id_ref_arr.append(img_ref_filename_id)
            
        img_backgrd = np.zeros([grid_e.shape[0],grid_e.shape[1],3],dtype=np.uint8)
        nbre_missed_ref_frame       = 0
        nbre_missed_ref_frame_limit = 50
        nbre_frame_past_since_last_ref_limit = 15

        for i, (img1_filename_id) in enumerate( imgs_filename_id_all[idx_] ) :
           
         
            #set image name
            img1_filename =  path_vis + suffix_image_name_vis + '{:04d}.JPG'.format(img1_filename_id)
            img1_filename_ir = None
            if flag_ir: img1_filename_ir = path_ir + 'ir-' + '{:04d}.JPG'.format(img1_filename_id)
            
            #-----------------------------
            # to resume from previous run
            #-----------------------------

            if (flag_im2im_no_resume) & (os.path.isfile(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id))): 
                
                M_last, img_ref_filename_id_,                                    \
                         similarity, correlation, cover_ratio, smoke_coverage,   \
                         nbre_frame_past_since_last_ref, flag_in_ref_images    = \
                                                                                 np.load(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id))
                
                if correlation is None:
                    print(os.path.basename(img1_filename), '      was skipped','\r', end=' ')
                    nbre_missed_frame += 1
                    flag_georef_one_image = 'skipped'

                else:
                    nbre_missed_frame = 0                    
                    img_ref_filename_id = img_ref_filename_id_
                    
                    #add id of img ref in history
                    if (flag_in_ref_images):
                        imgs_filename_id_ref_arr.append(img1_filename_id)
                    
                    print(os.path.basename(img1_filename), img_ref_filename_id, 'loaded', end=' ') 
                    print(nbre_missed_frame, nbre_frame_past_since_last_ref,'\r', end=' ')

                    if not (os.path.isfile(outDir+'Homo_im2im_{:06d}.npy'.format(imgs_filename_id[idx_[i+1]]))) :
                        print('')
                        print('{:>5d} frames are in the reference images'.format(len(imgs_filename_id_ref_arr)))
                    
                    img1_geo, img1_ir_geo, homography  = load_geo_img(img1_filename,img1_filename_ir, img_backgrd, flag_ir, suffix_image_name_vis,    \
                                                                      M_corReg_ir_vis, outDir, calibration_matrix=calibration_matrix)

                    flag_georef_one_image = 'georef'
                    sys.stdout.flush()

            else:

                #-----------------------------
                # load image
                #-----------------------------
                img1  = load_image(img1_filename, calibration_matrix=calibration_matrix, flag_numpy=False)
                if flag_ir: 
                    #load sync ir image and map it on the vis
                    #img_ir_gray = cv2.cvtColor(cv2.imread(path_ir+os.path.basename(img1_filename)), cv2.COLOR_BGR2GRAY)
                    img_ir  = cv2.imread(path_ir+os.path.basename(img1_filename_ir))
                    img1_ir = np.zeros_like(img1)
                    for i_band in range(3):
                        img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                                         (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
                else:
                    img1_ir = None
                
                static_input = [
                                calibration_matrix, M_corReg_ir_vis,         \
                                suffix_image_name_vis, suffix_image_name_ir,fireName, \
                                path_vis, path_ir,path_instrument,outDir,outDirImage,outDir_ir_Image,\
                                flag_ir,\
                                nbre_missed_ref_frame_limit, nbre_frame_past_since_last_ref_limit,nbre_missed_frame_limit, \
                                crop_bottom_sample, threshold_plume_grayscale
                               ]

                flag_georef_one_image,                                                \
                        img1_geo, img1_ir_geo, img_backgrd, homography,               \
                        nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id = \
                                                                                        georef_one_image(img1_filename, img1_filename_ir, \
                                                                                                         img1_filename_id, img_ref_filename_id, \
                                                                                                         img1, img1_ir, img_backgrd,\
                                                                                                         nbre_missed_frame,\
                                                                                                         imgs_filename_id_ref_arr,\
                                                                                                         hist_previous,\
                                                                                                         static_input, flag_mode = 'backgrd')
            if flag_georef_one_image != 'georef':
                continue

            #populate img_backgrd if fire will plume is not away from the camera
            #if (img1_filename_id-img1_filename_id_start) < 100: # MERDE
            if (img1_filename_id-img1_filename_id_start) < inputConfig.params_2DFS['diff_id_image_to_stop_bckgrd']:
                #put coutour of img1 to zero
                #get zone with valid pixel
                
                border = np.zeros([nx_img_raw, ny_img_raw])
                border[:,0]  = 2
                border[:,-1] = 2
                border[0,:]  = 2
                border[-1,:] = 2

                idx_ctr = np.where(border==2)
                ctr_geo = []
                for ii,jj in zip(idx_ctr[1],idx_ctr[0]):
                    tmp = np.dot(homography,np.array([ii,jj,1]))
                    ctr_geo.append([ old_div(tmp[0],tmp[2]), old_div(tmp[1],tmp[2]) ])

                window=10
                border_geo = np.zeros(img1_geo.shape[:2])
                ni, nj = border_geo.shape
                
                for idx in ctr_geo:
                    #if (idx[0] < 0) | (idx[0] > ni-1) : continue
                    #if (idx[1] < 0) | (idx[1] > ni-1) : continue
                    
                    for ii in np.arange(-window,window+1):
                        ii_ = np.int(np.round(idx[1]+ii))
                        if   ii_ < 0   : continue
                        if   ii_ > ni-1: continue
                        
                        for jj in np.arange(-window,window+1):
                            
                            jj_ = np.int(np.round(idx[0]+jj))
                            if   jj_ < 0   : continue
                            if   jj_ > nj-1: continue

                            border_geo[ii_,jj_] = 2  
                    
                idx_cnt = np.where(border_geo==2)# extended border
                
                image_geo_tmp = np.copy(img1_geo)
                for i_band in range(3):
                    for idx in zip(idx_cnt[0],idx_cnt[1]):
                        image_geo_tmp[idx[0],idx[1],i_band]=0
                idx_new = np.where((image_geo_tmp>0)&(img_backgrd==0))
                img_backgrd[idx_new] = image_geo_tmp[idx_new]
                #mpl.rcdefaults()
                #plt.imshow(border_geo,interpolation='nearest'); plt.show()
                #pdb.set_trace()
                #plt.imshow(image_geo_tmp,interpolation='nearest'); plt.show()

            else: 
                break

        #save backgrd image
        plot_image(img_backgrd,root+fireName+'vis_background.png')
        np.save(root+fireName+'vis_background',[img_backgrd[:,:,0],img_backgrd[:,:,1],img_backgrd[:,:,2],grid_e,grid_n])

    else:
        #img_backgrd = load_image(root+'vis_background.png')
        img_backgrd_tmp1,img_backgrd_tmp2,img_backgrd_tmp3, grid_e, grid_n = \
                                                             np.load(root+fireName+'vis_background.npy')
        img_backgrd = np.zeros([img_backgrd_tmp1.shape[0],img_backgrd_tmp1.shape[1],3],dtype=np.uint8)
        img_backgrd[:,:,0] =  img_backgrd_tmp1
        img_backgrd[:,:,1] =  img_backgrd_tmp2
        img_backgrd[:,:,2] =  img_backgrd_tmp3

    #plt.imshow(np.transpose(img_backgrd,(1,0,2)),origin='lower',interpolation='nearest'); plt.show()
    #pdb.set_trace()

    #loop over image and georef
    ##############################
    if flag_georef:

        print('#')
        print('# start georef iterations')
        print('#------------------------')
       
        img_ref_filename = imgs_filename_all[0]
        nbre_missed_frame = 0
        idx_ = np.arange(1,imgs_filename.shape[0],1)
        nbre_missed_frame_limit = 300

        flag_lock_change_ref = False
        imgs_filename_ref_arr = []
    
        nbre_missed_ref_frame       = 0
        nbre_missed_ref_frame_limit = 50
        nbre_frame_past_since_last_ref_limit = 15

        flag_never_here_before = True
        
        imgs_filename_id_ref_arr = []
        imgs_filename_id_ref_arr.append(img_ref_filename_id)
        hist_previous = None

        i = 0
        while i < len(idx_)-1:

            img1_filename_id = imgs_filename_id[idx_][i]
            img1_filename_id_p1 = -1
            if i!= len(idx_)-2: 
                img1_filename_id_p1 = imgs_filename_id[idx_][i+1]
            #set image name
            img1_filename =  path_vis + suffix_image_name_vis + '{:04d}.JPG'.format(img1_filename_id)
            img1_filename_ir = None
            if flag_ir: img1_filename_ir = path_ir + 'ir-' + '{:04d}.JPG'.format(img1_filename_id)
            
            #-----------------------------
            # to resume from previous run
            #-----------------------------

            if (flag_im2im_no_resume) & (os.path.isfile(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id))): 
                
                M_last, img_ref_filename_id_,                                      \
                         similarity, correlation, cover_ratio, smoke_coverage,   \
                         nbre_frame_past_since_last_ref, flag_in_ref_images    = \
                                                                                 np.load(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id))
                
                if correlation is None:
                    print(os.path.basename(img1_filename), '      was skipped','\r', end=' ')
                    nbre_missed_frame += 1
                    flag_georef_one_image = 'skipped'

                else:
                    nbre_missed_frame = 0                    
                    img_ref_filename_id = img_ref_filename_id_
                    
                    #add id of img ref in history
                    if (flag_in_ref_images):
                        imgs_filename_id_ref_arr.append(img1_filename_id)
                    
                    print(os.path.basename(img1_filename), img_ref_filename_id, 'loaded', end=' ') 
                    print(nbre_missed_frame, nbre_frame_past_since_last_ref,'\r', end=' ')

                    if not (os.path.isfile(outDir+'Homo_im2im_{:06d}.npy'.format(imgs_filename_id[idx_[i+1]]))) :
                        print('')
                        print('{:>5d} frames are in the reference images'.format(len(imgs_filename_id_ref_arr)))
                    
                    if (not os.path.isfile(outDir+'Homo_im2im_{:06d}.npy'.format(img1_filename_id_p1))):
                        img1_geo, img1_ir_geo, homography  = load_geo_img(img1_filename,img1_filename_ir, img_backgrd, flag_ir, suffix_image_name_vis,    \
                                                                          M_corReg_ir_vis, outDir, calibration_matrix=calibration_matrix)

                    flag_georef_one_image = 'georef'
                    sys.stdout.flush()

            else:

                #-----------------------------
                # load image
                #-----------------------------
                img1  = load_image(img1_filename, calibration_matrix=calibration_matrix, flag_numpy=False)
                if flag_ir: 
                    #load sync ir image and map it on the vis
                    #img_ir_gray = cv2.cvtColor(cv2.imread(path_ir+os.path.basename(img1_filename)), cv2.COLOR_BGR2GRAY)
                    img_ir  = cv2.imread(path_ir+os.path.basename(img1_filename_ir))
                    img1_ir = np.zeros_like(img1)
                    for i_band in range(3):
                        img1_ir[:,:,i_band] = cv2.warpPerspective(img_ir[:,:,i_band], M_corReg_ir_vis, \
                                                                         (img1.shape[1],img1.shape[0]),borderValue=0,flags=cv2.INTER_NEAREST)
                else:
                    img1_ir = None
                
                static_input = [
                                calibration_matrix, M_corReg_ir_vis,         \
                                suffix_image_name_vis, suffix_image_name_ir,fireName, \
                                path_vis, path_ir,path_instrument,outDir,outDirImage,outDir_ir_Image,\
                                flag_ir,\
                                nbre_missed_ref_frame_limit, nbre_frame_past_since_last_ref_limit,nbre_missed_frame_limit,\
                                crop_bottom_sample, threshold_plume_grayscale
                               ]

                flag_georef_one_image,                                                \
                        img1_geo, img1_ir_geo, img_backgrd, homography,               \
                        nbre_missed_frame, hist_previous, imgs_filename_id_ref_arr, img_ref_filename_id = \
                                                                                        georef_one_image(img1_filename, img1_filename_ir, \
                                                                                                         img1_filename_id, img_ref_filename_id, \
                                                                                                         img1, img1_ir, img_backgrd,\
                                                                                                         nbre_missed_frame,\
                                                                                                         imgs_filename_id_ref_arr,\
                                                                                                         hist_previous,\
                                                                                                         static_input, flag_mode = 'georef')

            i += 1


    #save time
    if not os.path.isfile(path_vis+'time_filename.txt'):
        
        #load time difference 
        if os.path.isfile(root_postproc + 'Time_pixel_correction/'+ fireName+'_mir2vis_time.npy'):
            delta_t_vis_mir = np.load(root_postproc + 'Time_pixel_correction/'+fireName+'_mir2vis_time.npy')[0]
        elif str(inputConfig.params_2DFS['vis_mir_timeShift']).replace('.','',1).isdigit():
            delta_t_vis_mir = time_shift
        else:
            delta_t_vis_lwir, delta_t_vis_mir = timeShift.get_time_shift_vis_lwir_mir(fireName,inputConfig)
       
        #load image and write time in time_filename file
        f = open(outDirImage+'time_filename.txt','w')
        image_to_get_time = sorted(glob.glob(outDirImage+'/*.JPG'))
        for imageName in  image_to_get_time:
            
            #get time frame
            img = Image.open(path_vis+os.path.basename(imageName))
            exif_data = img._getexif()
            img = None
            time_frame = datetime.datetime.strptime(get_field(exif_data,'DateTime'), "%Y:%m:%d %H:%M:%S")
            time_sinceIgni = (time_frame - ignitionTime).total_seconds() - delta_t_vis_mir

            f.write(os.path.basename(imageName) + "   {0:13.6f}\n".format(time_sinceIgni))
    
        f.close()

    if flag_ros: 
        print('georef vis stop here')
        print('check the config input file')
        sys.exit()

    return dir_vis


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
        #idx = np.where(arrivalTime>0)
        #plotMask = np.zeros_like(arrivalTime)
        #plotMask[idx] = 2
        #idx_plot = np.where(plotMask == 2)

        #data_cte = np.zeros(arrivalTime.shape,dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float)]))
        #data_cte = data_cte.view(np.recarray)
        #data_cte.grid_e = ndimage.zoom(grid_e, 1./resize_ir_frame_ratio, order=0)
        #data_cte.grid_n = ndimage.zoom(grid_n, 1./resize_ir_frame_ratio, order=0)
        #data_cte.plotMask = plotMask
        #dx,dy = data_cte.grid_e[1,1]-data_cte.grid_e[0,0], data_cte.grid_n[1,1]-data_cte.grid_n[0,0]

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

