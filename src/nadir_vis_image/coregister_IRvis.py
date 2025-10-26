from __future__ import print_function
from builtins import range
import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
import asciitable
import sys
import glob
import pdb 
import os
import cv2
from scipy import io 
import datetime
from PIL import Image
from PIL.ExifTags import TAGS
#homeBrewed 
sys.path.append('../../firescene_4dart/src/')
import enviFile_utils

reload(enviFile_utils)

##################################################
def read_optris(filename):
    
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ';'
    reader.data.splitter.process_line = None
    reader.data.start_line = 0
    data = reader.read(filename)

    nx = len(data)
    ny = len(data[0][:-1])

    out = np.zeros([ny,nx])
    for i in range(nx):
        out[:,i] = data[i][:-1]
    return out

#######################################
def read_cgp(filename):
    f = open(filename,'r')
    lines = f.readlines()
    f.close()
    nbre_pt = len(lines)-5
    lwir_pt = np.zeros([nbre_pt,2])
    vis_pt = np.zeros([nbre_pt,2])
    for i in range(nbre_pt):
        lwir_pt[i,0],lwir_pt[i,1],vis_pt[i,0],vis_pt[i,1], = lines[i+5].split()
    
    return lwir_pt, vis_pt

#######################################
def get_field (exif,field) :
    for (k,v) in exif.items():
        #print TAGS.get(k)
        if TAGS.get(k) == field:
            return v


#######################################
#only working for skukuz6

#######################################
if __name__ == '__main__' :
#######################################

    root = '/home/paugam/2014_SouthAfrica/'
    fire_name = 'Skukuza6'
    time_calibration_dir =  '26th/calibaration_vis_IR/26burn1/'
    path_postproc    = root + 'Postproc/'

    out_dir = path_postproc + fire_name + '/Time_pixel_correction/'
    time_path_in = root + time_calibration_dir

    time_file_vis = time_path_in + 'GOPR2144.JPG'
    time_file_mir = time_path_in + 'NEW000228.MAT'
    time_file_lwir = time_path_in + 'Record_2014-08-26_10-53-44.csv'

    #get time difference
    ####################
    #gopro
    img = Image.open(time_file_vis)
    exif_data = img._getexif()
    img = None
    vis_time = datetime.datetime.strptime(get_field(exif_data,'DateTime'), "%Y:%m:%d %H:%M:%S")
    #optris
    lwir_time = datetime.datetime.strptime(os.path.basename(time_file_lwir).split('.')[0].split('d_')[1], "%Y-%m-%d_%H-%M-%S")
    #agema
    MIR_name = os.path.basename(time_file_mir).split('.')[0]
    res = io.loadmat(time_file_mir)
    in_ = np.array(res[MIR_name+'_DateTime'][0],dtype=np.int)
    in_[-1] = 1.e3*in_[-1]
    mir_time = datetime.datetime(*in_)


    delta_t_lwir = (vis_time - lwir_time).total_seconds() 
    delta_t_mir  = (vis_time - mir_time).total_seconds() 

    print('Vis  ', vis_time)
    print('lwir ', lwir_time, delta_t_lwir)
    print('mir  ',mir_time,   delta_t_mir)

    np.save(out_dir+'lwir2vis_time',[delta_t_lwir])
    np.save(out_dir+'mir2vis_time',[delta_t_mir])

    return delta_t_lwir, delta_t_mir

    '''
    #load image
    ##########
    #gopro
    im_vis =  cv2.imread(file_vis)
    img = Image.open(file_vis)
    exif_data = img._getexif()
    img = None
    vis_time = datetime.datetime.strptime(get_field(exif_data,'DateTime'), "%Y:%m:%d %H:%M:%S")
    #optris
    path_lwir = '/home/paugam/2014_SouthAfrica/26th/burn1/helicopter_optris/'
    filename = path_lwir + (vis_time - datetime.timedelta(0,delta_t_lwir)).strftime('Record_%Y-%m-%d_%H-%M-%S.csv')
    lwir = read_optris(filename)
    #agema
    print 'agema ', (vis_time - datetime.timedelta(0,delta_t_mir)).strftime('%Y-%m-%d_%H-%M-%S')
    file_mir = '/home/paugam/2014_SouthAfrica/26th/calibaration_vis_IR/26burn1_start/NEW00031152.MAT'
    MIR_name = os.path.basename(file_mir).split('.')[0]
    res = io.loadmat(file_mir)
    mir = res[MIR_name]

    #print filename
    #plt.imshow(im_vis)
    #plt.figure()
    #plt.imshow(lwir.T)
    #plt.figure()
    #plt.imshow(mir)
    #plt.show()

    #create envi file to find control point
    #######################################
    #enviFile_utils.write('./agema.img',mir.T)
    #enviFile_utils.write('./optris.img',lwir)
    #pdb.set_trace()

    # deal with Optris
    ##################
    #read cgp selected trhough envi
    #filename = './lwir_vis_4pts.pts'
    filename = './lwir_vis.pts'
    lwir_pt, vis_pt = read_cgp(filename)
    #get homography matrix for georefernecing ref image
    src_pts_in = np.dstack((lwir_pt[:,0]-1,lwir_pt[:,1]-1))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
    dst_pts_in = np.dstack((vis_pt[:,0]-1,vis_pt[:,1]-1))
    dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)
    M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)
    #save matrix
    np.save(out_dir+'homographyMatrix_GeoCorec_lwir2vis_time',[M,delta_t_lwir])
    #plot warp image
    mm = cv2.warpPerspective(lwir.T, M, (im_vis.shape[1],im_vis.shape[0]),borderValue=0)
    plt.imshow(im_vis)
    plt.contour(mm)

    #deal with agema
    #################
    #read cgp selected trhough envi
    #filename = './mir_vis_4pts.pts'
    filename = './mir_vis.pts'
    mir_pt, vis_pt = read_cgp(filename)
    #get homography matrix for georefernecing ref image
    src_pts_in = np.dstack((mir_pt[:,0]-1,mir_pt[:,1]-1))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
    dst_pts_in = np.dstack((vis_pt[:,0]-1,vis_pt[:,1]-1))
    dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)
    M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)
    #save matrix
    np.save(out_dir+'homographyMatrix_GeoCorec_mir2vis_time',[M,delta_t_mir])
    #plot warp image
    mm = cv2.warpPerspective(mir, M, (im_vis.shape[1],im_vis.shape[0]),borderValue=280)
    plt.figure()
    plt.imshow(im_vis)
    plt.contour(mm,levels=np.arange(300,500,10))
    plt.show()
    '''
