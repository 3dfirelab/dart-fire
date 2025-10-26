from __future__ import print_function
from __future__ import division
from builtins import range
from past.utils import old_div
import numpy as np 
import matplotlib.pyplot as plt
import glob 
import pickle
import datetime

from test_opticalFlow import *


###########################################
if __name__ == '__main__':
###########################################

    root_postproc = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/'
    dir_out_lwir  = root_postproc + 'LWIR/'
    dir_out_lwir_npy2 = dir_out_lwir + '/denoised_data/npy/' 
    path_lwir_frame = 'FRAME/'
    dir_gps           = 'Instruments_Location/'
    cf_file           = 'R082610A/Point_ge'


    #load gcp world
    gcps_world = load_loc_cornerFire(root_postproc,dir_gps,cf_file).T


    #load gcp cam
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.splitter.process_line = None
    data = reader.read(dir_out_lwir+'gcp_ref00.pts')
    gcps_cam = np.zeros([4,2],dtype=np.float32)
    gcps_cam[:,1] = np.array(data['col1'][:])
    gcps_cam[:,0] = data['col2']

   
    # list of vector points for the calibration
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.
    energy    = []

    # Take first and esitmate K and D
    i_ref = 0
    frame_ref00 = pickle.load(open('FRAME/frame{:04d}.p'.format(i_ref), 'rb'))
    K_init, D_init = get_camera_intrinsec_distortion_matrix(frame_ref00.imgLowContrast.shape, [53.,40] )

    frame_ref00 = pickle.load(open('FRAME/frame{:04d}.p'.format(0), 'rb'))

    if not(os.path.isfile('./data_optris_Calib_skukuza6.p')):
        print('loop over available frame: ...')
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

        pickle.dump( [objpoints,imgpoints], open( 'data_optris_Calib_skukuza6.p', "wb" ) )
        np.save('data_optris_Calib_skukuza6_Frame_energy',energy)
    
    else:
        objpoints,imgpoints = pickle.load(open('data_optris_Calib_skukuza6.p', 'rb'))


    print('{:4d} frames loaded'.format(len(imgpoints)))

    #calibration
    time_start = datetime.datetime.now()
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, frame_ref00.imgLowContrast.shape ,K_init, D_init, \
                                                       flags=(cv2.CALIB_USE_INTRINSIC_GUESS+\
                                                              #cv2.CALIB_FIX_PRINCIPAL_POINT+\
                                                              cv2.CALIB_FIX_ASPECT_RATIO#+\
                                                              #cv2.CALIB_ZERO_TANGENT_DIST\
                                                              ))
    print('time elapsed = {:5.1f} min'.format(old_div((datetime.datetime.now()-time_start).total_seconds(),60)))
    np.save('Optris_10mm_cameraMatrix_DistortionCoeff',[mtx,dist])

    frame = pickle.load(open('FRAME/frame{:04d}.p'.format(0), 'rb'))
    #img = cv2.undistort(frame.imgLowContrast, mtx, dist)
    img = frame.imgLowContrast
    plt.imshow( img.T,origin='lower',cmap=mpl.cm.Greys_r, interpolation='nearest')
    for pts in imgpoints:
        plt.scatter(pts[:,1],pts[:,0])
    plt.show()

    
    #estimate error
    tot_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = old_div(cv2.norm(imgpoints[i],imgpoints2[:,0,:], cv2.NORM_L2),len(imgpoints2))
        tot_error += error

    print("mean error: ", old_div(tot_error,len(objpoints)))




    #compute similar y/y' relationship as the guy from optris
    rvec = np.zeros([3,1])
    tvec = np.array([0,0,-1],dtype=np.float).reshape(3,1)
    objpoints_angle = np.arange(0,20,.4)
    objpoints       = np.zeros([len(objpoints_angle),3],dtype=np.float32)
    for i, angle in enumerate(objpoints_angle):
        objpoints[i,1] = np.tan(3.14/180*angle)

    imgpoints, _ = cv2.projectPoints(objpoints, rvec, tvec, mtx, dist)
    
    plt.plot(objpoints[:,1],191-imgpoints[:,0,1])
    plt.show()


