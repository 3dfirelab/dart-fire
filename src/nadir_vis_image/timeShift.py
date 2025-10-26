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
import importlib

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d) 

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
def get_time_shift_vis_lwir_mir(FireName,inputConfig):

    #root = '/home/paugam/2014_SouthAfrica/'
    #time_calibration_dir =  '26th/calibaration_vis_IR/26burn1/'
    #time_file_vis_  = time_path_in + 'GOPR2144.JPG'
    #time_file_mir_  = time_path_in + 'NEW000228.MAT'
    #time_file_lwir_ = time_path_in + 'Record_2014-08-26_10-53-44.csv'

    root                 = inputConfig.params_2DFS['root']
    time_calibration_dir = inputConfig.params_2DFS['dir_time_calibration']
    time_file_vis_       = inputConfig.params_2DFS['time_calibration_vis']
    time_file_mir_       = inputConfig.params_2DFS['time_calibration_mir']
    time_file_lwir_      = inputConfig.params_2DFS['time_calibration_lwir']

    path_postproc    = root + 'Postproc/'
    out_dir = path_postproc + inputConfig.params_2DFS['dir_postproc'] + '/Time_pixel_correction/'
    time_path_in = root + time_calibration_dir

    time_file_vis  = time_path_in + time_file_vis_
    time_file_mir  = time_path_in + time_file_mir_
    time_file_lwir = time_path_in + time_file_lwir_

    ensure_dir(out_dir)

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
    print('lwir ', datetime.datetime.strftime(lwir_time, "%Y-%m-%d_%H-%M-%S.%f"), delta_t_lwir)
    print('mir  ', datetime.datetime.strftime(mir_time, "%Y-%m-%d_%H-%M-%S.%f"),  delta_t_mir)

    np.save(out_dir+FireName+'_lwir2vis_time',[delta_t_lwir])
    np.save(out_dir+FireName+'_mir2vis_time',[delta_t_mir])

    return delta_t_lwir, delta_t_mir

#######################################
if __name__ == '__main__' :
#######################################
    FireName = 'knp14_skukuza6'
    inputConfig = importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/../input_config/input_params_'+FireName+'.py').load_module()

    delta_t_lwir, delta_t_mir = get_time_shift_vis_lwir_mir(FireName,inputConfig)

