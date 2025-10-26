from __future__ import print_function
from __future__ import division
from builtins import zip
from past.utils import old_div
import numpy as np 
import matplotlib.pyplot as plt
import glob 
import pickle
import datetime
import cv2
import asciitable
import os 
import sys
import pdb 

import test_opticalFlow as warpOptris
from test_opticalFlow import loadFrame
            

###########################################
def load_temp_img(filename): 
    _, _, temp = np.load(filename)
    temp = temp + 273.14
    img = warpOptris.convert_2_uint8(temp,trange=[300,temp.max()])
    
    return temp, img



###########################################
if __name__ == '__main__':
###########################################

    reload(warpOptris)
    plt.ion()

    root_postproc = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/'
    dir_out_lwir  = root_postproc + 'LWIR/'
    dir_out_lwir_npy2 = dir_out_lwir + '/denoised_data/npy/' 
    path_lwir_frame = 'FRAME/'
    dir_gps           = 'Instruments_Location/'
    cf_file           = 'R082610A/Point_ge'

    # params for ShiTomasi corner detection
    feature_params = dict( maxCorners = 500,
                           qualityLevel = 0.3,
                           minDistance = 7,
                           blockSize = 11 )

    # Parameters for lucas kanade optical flow
    lk_params = dict( winSize  = (31,31),
                      maxLevel = 3,
                      criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))



    #load gcp world
    gcps_world = warpOptris.load_loc_cornerFire(root_postproc,dir_gps,cf_file).T


   
    # list of vector points for the calibration
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.
    energy    = []

    #load first image
    lwir_imgs = sorted(glob.glob(dir_out_lwir_npy2+'*.npy'))
    temp_ref, img_ref = load_temp_img(lwir_imgs[0])
    nx,ny = img_ref.shape
    
    #load gcp cam for first img
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.splitter.process_line = None
    data = reader.read(dir_out_lwir+'gcp_ref00.pts')
    gcps_cam = np.zeros([4,2],dtype=np.float32)
    gcps_cam[:,1] = np.array(data['col1'][:]) 
    gcps_cam[:,0] = data['col2']              

    # Take first and esitmate K and D
    K_init, D_init = warpOptris.get_camera_intrinsec_distortion_matrix(img_ref.shape, [53.,40] )

    
    if not(os.path.isfile('./data_optris_Calib_skukuza6')):
        p0 = np.copy(gcps_cam.reshape(4,1,2)) - 50
        for filename in lwir_imgs[1:]:

            print(os.path.basename(filename), end=' ') 

            temp, img = load_temp_img(filename)

            p1,  st, err = cv2.calcOpticalFlowPyrLK(img_ref, img    , p0, None, **lk_params)
            p0r, st, err = cv2.calcOpticalFlowPyrLK(img    , img_ref, p1, None, **lk_params)
            d = np.sqrt( ((p0[:,0,:]-p0r[:,0,:])**2).sum(-1) )

            good = np.where( (d < .5)                          &\
                             (p1[:,0,0]>=0) & (p1[:,0,0]<=ny) &\
                             (p1[:,0,1]>=0) & (p1[:,0,1]<=nx), \
                             np.ones(d.shape,dtype=bool), np.zeros(d.shape,dtype=bool) )
            print(d.max(), end=' ') 
            
            #average temperature at each good point on both side
            sbox=3
            t1 = []
            idx_t1 = (np.array(np.round(p1[good,0,1],0),dtype=int),np.array(np.round(p1[good,0,0],0,),dtype=int))
            for i,j in zip(idx_t1[0],idx_t1[1]):
                i_l = max([0,i-sbox]); i_r = min([i+sbox,nx])
                j_l = max([0,j-sbox]); j_r = min([j+sbox,nx])
                t1.append(temp[i_l:i_r,j_l:j_r].max())

            t0 = []
            idx_t0 = (np.array(np.round(p0[good,0,1],0),dtype=int),np.array(np.round(p0[good,0,0],0,),dtype=int))
            for i,j in zip(idx_t0[0],idx_t0[1]):
                i_l = max([0,i-sbox]); i_r = min([i+sbox,nx])
                j_l = max([0,j-sbox]); j_r = min([j+sbox,nx])
                t0.append(temp_ref[i_l:i_r,j_l:j_r].max())

            t0 = np.array(t0)
            t1 = np.array(t1)

            modif_t = abs( old_div((t0-t1),t0) )
            idx_temp_diff = np.where( t1 < 330 )
            nbrept_badTemp2 = len(idx_temp_diff[0])
            good[idx_temp_diff] = False
            
            print(t1.min())

            nbrept_badLoc = len(np.where( good == False)[0])

            plt.clf()
            plt.imshow(temp.T,origin='lower',interpolation='nearest')
            plt.scatter(p1[:,0,1],p1[:,0,0],facecolors='none',s=100, edgecolors='w')
            plt.draw()
            plt.pause(1.)
            
            if nbrept_badLoc > 0: 
               pdb.set_trace()
               continue
                
            img_ref  = img
            temp_ref = temp  
            p0 = p1


            
        '''
        print 'loop over available frame: ...'
        lwir_frame_files = sorted(glob.glob(path_lwir_frame+'*.p'))
        for i_lwir, lwir_frame_file in enumerate(lwir_frame_files):

            if i_lwir ==0:
                continue

            frame = pickle.load(open('FRAME/frame{:04d}.p'.format(i_lwir), 'rb'))
           
            nx_lwir_, ny_lwir_ = frame.temp.shape
            
            energy.append(frame.energy)
            if frame.energy>.55:

                #apply homography
                coord_pts_in  = np.array(np.dstack([gcps_cam[:,0],gcps_cam[:,1]]),dtype= np.float32).reshape(-1,1,2)
                coord_pts_out = cv2.perspectiveTransform(coord_pts_in,np.linalg.inv(frame.H2Ref))
                coord_pts_out = coord_pts_out.reshape(-1,2) - 50
                
                #plt.imshow(frame.imgLowContrast.T,origin='lower',interpolation='nearest')
                #plt.scatter(coord_pts_out[:,1],coord_pts_out[:,0],c='w',s=100)
                #plt.show()

                objpoints.append(np.array(gcps_world,dtype=np.float32))
                imgpoints.append(coord_pts_out)
        '''
        pickle.dump( [objpoints,imgpoints], open( 'data_optris_Calib_skukuza6.p', "wb" ) )
        np.save('data_optris_Calib_skukuza6_Frame_energy',energy)
    
    else:
        objpoints,imgpoints = pickle.load(open('data_optris_Calib_skukuza6.p', 'rb'))


    print('{:4d} frames loaded'.format(len(imgpoints)))

    #calibration
    time_start = datetime.datetime.now()
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, frame.imgLowContrast.shape ,K_init, D_init, \
                                                       flags=(cv2.CALIB_USE_INTRINSIC_GUESS+\
                                                              cv2.CALIB_FIX_PRINCIPAL_POINT+\
                                                              cv2.CALIB_FIX_ASPECT_RATIO\
                                                              ))
    print('time elapsed = {:5.1f} min'.format(old_div((datetime.datetime.now()-time_start).total_seconds(),60)))
    np.save('Optris_10mm_cameraMatrix_DistortionCoeff',[mtx,dist])

    frame = pickle.load(open('FRAME/frame{:04d}.p'.format(0), 'rb'))
    #img = cv2.undistort(frame.imgLowContrast, mtx, dist)
    img = frame.imgLowContrast
    plt.imshow( img.T,origin='lower',cmap=mpl.cm.Greys_r, interpolation='nearest')
    plt.show()

    
