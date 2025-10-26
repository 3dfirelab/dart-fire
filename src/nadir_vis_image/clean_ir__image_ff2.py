from builtins import range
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

#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)


#####################################
firename = 'ff2'

#root = '/home/paugam/Data/FF2/'
root = '/media/paugam/FIREDATA/FireFlux2/'
path_postproc = root + 'Postproc/'
path_ir     = path_postproc+'ir_from_video/'
path_ir_out = path_postproc+'ir_raw/'

ensure_dir(path_ir_out)

#strip to remove at the top is at i_cut pixel from the top
i_cut_top = 119-1
i_cut_bottom = 447-1
j_cut_left = 39-1
j_cut_right = 652-1

ir_images = sorted(glob.glob(path_ir+'*.png'))

'''
loop over image and crop
'''
for ir_image in ir_images[:]:
    
    #open image
    image_xx_raw = cv2.imread(ir_image)   
    
    #crop   
    image_xx = np.zeros([i_cut_bottom-i_cut_top+1,j_cut_right-j_cut_left+1,3],dtype=np.uint8)
    for i_band in range(3):
        image_xx[:,:,i_band] = image_xx_raw[i_cut_top:i_cut_bottom+1,j_cut_left:j_cut_right+1,i_band]

    cv2.imwrite(path_ir_out + ir_image.split('/')[-1],image_xx)

