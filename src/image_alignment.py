#!/usr/bin/python

'''
    OpenCV Image Alignment  Example
    
    Copyright 2015 by Satya Mallick <spmallick@learnopencv.com>
    
'''
from __future__ import print_function

from builtins import range
import cv2
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import io, ndimage
import asciitable
import datetime 
import os
import sys
import glob 


def get_gradient(im) :
    # Calculate the x and y gradients using Sobel operator
    grad_x = cv2.Sobel(im,cv2.CV_64F,1,0,ksize=3)
    grad_y = cv2.Sobel(im,cv2.CV_64F,0,1,ksize=3)
    # Combine the two gradients
    grad = cv2.addWeighted(np.absolute(grad_x), 0.5, np.absolute(grad_y), 0.5, 0)
    return np.array(grad,dtype=np.float32)

def read_agema(filename):
    res = io.loadmat(filename)
    MIR_name = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]
    in_ = np.array(res[MIR_name+'_DateTime'][0],dtype=np.int) 
    in_[-1] = 1.e3 * in_[-1]
    mir_time = datetime.datetime(*in_)
    mir = res[MIR_name][::-1].T
    return mir_time, mir

if __name__ == '__main__':

    plt.ion()
   
    fig = plt.figure(figsize=(15,10))
    # Read 8-bit color image.
    # This is an image in which the three channels are
    # concatenated vertically.
    
    #im =  cv2.imread("/home/ronan/Src/learnopencv/ImageAlignment/images/emir.jpg", cv2.IMREAD_GRAYSCALE);
    
    #read mir
    ##########
    mir_file = '/mnt/data/2014_SouthAfrica/26th/calibaration_vis_IR/26nextMorning/test_set/NEW000159.MAT'
    mir_time, mir = read_agema(mir_file)
    
    #read lwir
    ##########
    lwir_file = '/mnt/data/2014_SouthAfrica/26th/calibaration_vis_IR/26nextMorning/test_set/Record_2014-08-27_06-36-02.csv'
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ';'
    reader.data.splitter.process_line = None
    reader.data.start_line = 0
    data = reader.read(lwir_file)
    nx = len(data)
    ny = len(data[0][:-1])
    out = np.zeros([ny,nx])
    for i in range(nx):
        out[:,i] = data[i][:-1]
    lwir = out.T[::-1].T
    date_str, time_str = os.path.basename(lwir_file).split('.')[0].split('_')[1:3] 
    lwir_time = datetime.datetime.strptime(date_str+'_'+time_str,"%Y-%m-%d_%H-%M-%S")


    # Find the width and height of the color image
    height = lwir.shape[1]
    width = lwir.shape[0]

    # Allocate space for aligned image
    ir_aligned = np.zeros((width,height,2))
    ir_aligned[:,:,0] =  lwir

    # Define motion model
    warp_mode = cv2.MOTION_HOMOGRAPHY

    lwir_gcps = [[115,166], [261,181], [305,187], [291,135], [133,98], [178,252]]
    mir_gcps  = [[25,119], [212,129], [266.5,138.5], [243,73], [43,34], [110,225]]
    src_pts = np.array((np.array(mir_gcps)[:,1],np.array(mir_gcps)[:,0])).T #; src_pts[:,1] =  mir.shape[1] - src_pts[:,1]
    dst_pts = np.array((np.array(lwir_gcps)[:,1],np.array(lwir_gcps)[:,0])).T #; src_pts[:,1] =  mir.shape[1] - src_pts[:,1]

    warp_matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
    warp_matrix = np.array(warp_matrix,dtype=np.float32)

    # Set the warp matrix to identity.
    #warp_matrix = np.eye(3, 3, dtype=np.float32)
   
    g_mir_raw = get_gradient(mir)
    idx = np.where(np.abs(g_mir_raw<1))
    g_mir = np.copy(g_mir_raw)
    g_mir_warp = cv2.warpPerspective(g_mir, warp_matrix, (height,width))
    

    ax = plt.subplot(131)
    g_lwir = get_gradient(lwir)
    ax.imshow(g_lwir.T,origin='lower',interpolation='nearest',vmin=0,vmax=3)
    ax.scatter(dst_pts[:,1],dst_pts[:,0],marker='o',s=20,facecolors='none',edgecolors='r')
    
    ax = plt.subplot(132)
    ax.imshow(g_mir.T,origin='lower',interpolation='nearest',vmin=0,vmax=3)
    ax.scatter(src_pts[:,1],src_pts[:,0],marker='o',s=20,facecolors='none',edgecolors='r')
    mir_time, mir = read_agema(mir_file)


    ax = plt.subplot(133)
    ax.imshow(np.ma.masked_where(g_lwir<1.5,g_lwir).T,origin='lower',interpolation='nearest',vmin=0,vmax=5,cmap=mpl.cm.OrRd_r)
    ax.imshow(np.ma.masked_where(g_mir_warp<1,g_mir_warp).T,origin='lower',interpolation='nearest',vmin=0,vmax=5,cmap=mpl.cm.Greys_r,alpha=.5)
    
    plt.draw()
    plt.pause(0.001)
    
    ''' 
    gray = 1 

    p00 = cv2.goodFeaturesToTrack(gray, mask = None, **feature_params)
    
    p1,  st, err = cv2.calcOpticalFlowPyrLK(frame.img     , frame_ref.img, p0, None, **lk_params)
    p0r, st, err = cv2.calcOpticalFlowPyrLK(frame_ref.img, frame.img     , p1, None, **lk_params)
    
    d = np.sqrt( ((p0[:,0,:]-p0r[:,0,:])**2).sum(-1) )

    good = np.where( (d < 1)                          )
    '''

    files_mir = sorted(glob.glob('/mnt/data/2014_SouthAfrica/26th/calibaration_vis_IR/26nextMorning/test_set/agema_series/*.MAT'))

    for file_mir in files_mir[1:]:
        
        mir_time, mir = read_agema(file_mir)
        g_mir_raw = get_gradient(mir)
        g_mir = np.copy(g_mir_raw)
        g_mir_warp = cv2.warpPerspective(g_mir, warp_matrix, (height,width))

        # Set the stopping criteria for the algorithm.
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5000,  1e-10)

        # Warp the blue and green channels to the red channel
        warp_matrix2_init = np.eye(3, 3, dtype=np.float32)
        (cc, warp_matrix2) = cv2.findTransformECC(g_lwir, g_mir_warp, warp_matrix2_init, warp_mode, criteria)
        
        # Use Perspective warp when the transformation is a Homography
        g_mir_warp2 = cv2.warpPerspective(g_mir_warp, warp_matrix2, (height,width), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        print(warp_matrix2)

        # Show final output
        ax = plt.subplot(121)
        ax.imshow(lwir.T,origin='lower',vmin=10,vmax=20)
        ax.imshow(np.ma.masked_where(g_mir_warp<1,g_mir_warp).T,origin='lower',cmap=mpl.cm.Greys_r)
        ax = plt.subplot(122)
        ax.imshow(lwir.T,origin='lower',vmin=10,vmax=20)
        ax.imshow(np.ma.masked_where(g_mir_warp2<1,g_mir_warp2).T,origin='lower',cmap=mpl.cm.Greys_r)

        plt.draw()
        plt.pause(0.001)
