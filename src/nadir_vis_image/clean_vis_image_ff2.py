import numpy as np
import cv2
import socket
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
from scipy import interpolate

#homebrewed
sys.path.append('../')
import cornerFirePicker as cFP
import fireScene2D as fS2D


####################################################
def remove_top(image_00,i_cut,flag_gray=False):
    #remove top
    if flag_gray:
        return cv2.cvtColor(image_00[i_cut:,:,:], cv2.COLOR_BGR2GRAY)
    else:
        return image_00[i_cut:,:,:]


####################################################
def get_white_frame_mask(image_00_,image_xx_):

    rr = 80
    dd = 30
    idx_mask = np.where( (np.sqrt((image_00_ - image_xx_ )**2) < dd ) & ( (image_00_<=rr) | (image_xx_>=255-rr) ) \
                                                                      & ( (image_xx_<=rr) | (image_00_>=255-rr) ) )
    mask  = np.zeros(image_00_.shape)
    mask[idx_mask] = 1

    return mask

#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)

####################################################
firename = 'ff2'

#root = '/home/paugam/Data/FF2/'
root = '/media/paugam/FIREDATA/FireFlux2/'
path_postproc = root + 'Postproc/'
path_vis     = path_postproc+'vis_from_video/'
path_vis_out = path_postproc+'vis_raw/'

ensure_dir(path_vis_out)

#strip to remove at the top is at i_cut pixel from the top
i_cut = 107
create_mask = True

vis_images = np.array(sorted(glob.glob(path_vis+'*.png')))

if create_mask:
    ''' 
    remove top image and create mask for the rectangular frame
    '''

    #mask of the rectangular frame
    image_ref_raw = cv2.imread(vis_images[0])
    image_ref = remove_top(image_ref_raw,i_cut,flag_gray=True)

    idx_image = np.arange(0,len(vis_images),500)
    for i_image, vis_image in enumerate(vis_images[idx_image]):
        image_xx_raw = cv2.imread(vis_image)
        image_xx = remove_top(image_xx_raw,i_cut,flag_gray=True)
        

        if i_image == 0:
            mask = get_white_frame_mask(image_ref,image_xx)
        else:
            mask_ = get_white_frame_mask(image_ref,image_xx)
            idx_mask = np.where((mask_==1) & (mask==1))
            mask = np.zeros(mask.shape)
            mask[idx_mask]=1

    #save mask
    np.save(path_postproc+'white_frame_mask',mask)

else:
    mask = np.load(path_postproc+'white_frame_mask.npy')


#extract contour of the border 
idx_mask = np.where(mask != 1)
dummy = np.zeros_like(mask)
dummy = np.array(dummy,dtype=np.uint8)
dummy[idx_mask] = 1 
_, thresh = cv2.threshold(dummy,0,2,cv2.THRESH_BINARY)
img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
cnt = contours[0].reshape(contours[0].shape[0],contours[0].shape[2])

#dummy2 = np.zeros_like(mask)
#dummy2 = np.array(dummy2,dtype=np.uint8)
#for idx in cnt:
#    dummy2[idx[1],idx[0]]=1
#plt.imshow(dummy2); plt.show()

x,y,w,h = cv2.boundingRect(contours[0])


'''
loop over image and interpolate the original white frame
'''
idx_mask = np.where(mask==1)
for ii, vis_image in enumerate(vis_images[:5000]):
    
    #open image
    image_xx_raw = cv2.imread(vis_image)   
   
    #crop   
    image_xx = remove_top(image_xx_raw,i_cut,flag_gray=False)
    #image_xx[idx_mask] = 0
    #plt.imshow(image_xx); plt.show()

    #_, thresh = cv2.threshold(image_xx,1,255,cv2.THRESH_BINARY)
    #img_, contours,hierarchy = cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    #cnt = contours[0]
    #x,y,w,h = cv2.boundingRect(cnt)
    image_xx = image_xx[y:y+h,x:x+w]
    
    #print x,y,w,h
    #plt.imshow(image_xx); plt.show()

    if ii == 0 : 
        #save mask for vis image
        mask_vis = np.uint8(mask[y:y+h,x:x+w])
        np.save(path_postproc+'white_frame_mask_vis',mask_vis)    

    ##inpaint
    #########
    image_xx_new = cv2.inpaint(image_xx,np.uint8(mask[y:y+h,x:x+w]),5,cv2.INPAINT_NS)

    ''' 
    #interpolation
    ##############
    #create the grid
    grid_x, grid_y = np.meshgrid(np.arange(image_xx.shape[0]),np.arange(image_xx.shape[1]))
    grid_x, grid_y = grid_x.T, grid_y.T
    #known point
    mask_ = np.copy(mask[y:y+h,x:x+w])
    idx = np.where(mask_!=1)
    coord_pts_in = np.vstack((grid_x[idx], grid_y[idx])).T
    data_in   = image_xx[idx]

    data = interpolate.griddata(coord_pts_in , data_in, (grid_x, grid_y), \
                                             fill_value=0, method='nearest')

    image_xx_new = np.uint8(data)
    '''
    #plt.imshow(image_xx_new)
    #plt.show()
    
    cv2.imwrite(path_vis_out + vis_image.split('/')[-1],image_xx_new)

