from __future__ import print_function
from __future__ import division

from builtins import zip
from builtins import map
from past.utils import old_div
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from skimage import data, feature
from skimage.filters import gaussian
from skimage.segmentation import active_contour
import glob 
import img_scale 
import sys
import cv2 
from scipy import ndimage

import fireScene2D as fS2D


#################################################
def convert_2_uint8(x,xmin,xmax):
    m = xmax-xmin
    p = xmin
    x_01 = img_scale.sqrt( old_div((x-p),m)  , scale_min=0, scale_max=1)
    return np.array(np.round(x_01*255,0),dtype=np.uint8)
  

# Test scipy version, since active contour is only possible
# with recent scipy version
import scipy
split_version = scipy.__version__.split('.')
if not(split_version[-1].isdigit()): # Remove dev string if present
        split_version.pop()
scipy_version = list(map(int, split_version))
new_scipy = scipy_version[0] > 0 or \
            (scipy_version[0] == 0 and scipy_version[1] >= 14)

dir_out_lwir_npy2 = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/LWIR/denoised_data/npy/'
filenames = sorted(glob.glob(dir_out_lwir_npy2+'*.npy'))
tmin_bg = 20
tmax_bg = 50
#plt.ion()
#plt.figure()
print('') 
mm = np.zeros([382, 288])
for ii, filename in  enumerate(filenames):
    print('\r {:5.2f}'.format(old_div(1.*ii,len(filenames))), end=' ') 
    sys.stdout.flush()
    time_date,time_igni,temp = np.load(filename)

    #levels = np.linspace(temp.min(),50,3)
    #temp2 = np.zeros_like(temp)
    #for i_level, level_min in enumerate(levels[:-1]):
    #    idx = np.where( (temp>=level_min) & (temp<levels[i_level+1]) )
    #    temp2[idx] = level_min

    #mask = np.where(temp_ref<tmin_bg+4,np.ones_like(temp_ref),np.zeros_like(temp_ref))
    #s = [[0,1,0], \
    #     [1,1,1], \
    #     [0,1,0]] # for diagonal
    #labeled_ff, num_cluster = ndimage.label(mask, structure=s )

    gray = convert_2_uint8(temp,20,50)#tmin_bg,tmax_bg)
    
    edges = feature.canny(gray, sigma=6)
    #edges_  = fS2D.downgrade_resolution_4nadir(edges[:-2,:], np.zeros([(edges.shape[0]-2)/4,edges.shape[1]/4]), flag_interpolation='max')
    #edges__ = ndimage.zoom(edges_, (4,4) , order=0)
    #edges[:-2,:] = edges__
    
    mask = np.where(edges,np.ones(edges.shape),np.zeros(edges.shape))
    idx = np.where(mask==1)
    mm[idx] += 1

    #plt.imshow(gray.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys)
    #plt.imshow(np.ma.masked_where(mask==0,mask).T,origin='lower',interpolation='nearest')
    #plt.imshow(edges_.T,origin='lower',interpolation='nearest')

    ##plt.show()
    #plt.draw()
    #plt.pause(0.001)

nx,ny = mm.shape
sbox = 5
idx = np.where(mm<2)
for ii,jj in zip(idx[0],idx[1]):
    ii_l = max([0,ii-sbox])
    ii_r = min([nx,ii+sbox])+1
    jj_l = max([0,jj-sbox])
    jj_r = min([ny,jj+sbox])+1

    if jj < 100: 
        continue
        
    if mm[ii_l:ii_r,jj_l:jj_r].max() == 1: 
        mm[ii,jj] = 0

plt.imshow(mm.T,origin='lower',interpolation='nearest',vmax=10)
plt.show()

#img = data.astronaut()
#img = rgb2gray(img)

#s = np.linspace(0, 2*np.pi, 400)
#x = 10 + 100*np.cos(s)
#y = 10 + 100*np.sin(s)
#init = np.array([x, y]).T

nx, ny = img.shape
xx = np.int(nx*.5)
yy = np.int(ny*.5)
y, x = np.meshgrid(np.arange(nx),np.arange(ny))
idx = np.where( (x<=xx) & (y<=yy) )
mask_init = np.zeros_like(img)
mask_init[idx] = 255

image, contours, hierarchy = cv2.findContours(mask_init,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
init = np.array(contours[0][:,0,:]-1,dtype=np.float64)


if not new_scipy:
    print('You are using an old version of scipy. '
          'Active contours is implemented for scipy versions '
          '0.14.0 and above.')

if new_scipy:
    snake = active_contour(gaussian(img, 3),
                           init, alpha=0.015, beta=10, gamma=0.001)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111)
    plt.gray()
    ax.imshow(img)
    ax.plot(init[:, 0], init[:, 1], '--r', lw=3)
    ax.plot(snake[:, 0], snake[:, 1], '-b', lw=3)
    ax.set_xticks([]), ax.set_yticks([])
    ax.axis([0, img.shape[1], img.shape[0], 0])


    plt.show()
