from __future__ import print_function
from __future__ import division
from past.utils import old_div
import numpy as np
import cv2
import img_scale
import glob 
import matplotlib as mpl
#mpl.use('Agg')
import matplotlib.pyplot as plt 
import sys
from skimage import feature, measure
import fireScene2D as fS2D
import os 
import pdb 
from scipy import io
import transformation 
import multiprocessing
import pandas 
import shapefile
from osgeo import gdal,osr,ogr
import asciitable
import multiprocessing
import pickle
from test_opticalFlow import *
import mytools
import argparse 
import imp 
import socket
import os 
import datetime 




###########################################
def get_gradient(im) :
    # Calculate the x and y gradients using Sobel operator
    grad_x = cv2.Sobel(im,cv2.CV_64F,1,0,ksize=3)
    grad_y = cv2.Sobel(im,cv2.CV_64F,0,1,ksize=3)
    # Combine the two gradients
    grad = cv2.addWeighted(np.absolute(grad_x), 0.5, np.absolute(grad_y), 0.5, 0)
    return np.array(grad,dtype=np.float32)




###########################################
if __name__ == '__main__':
###########################################

    
    #set env
    ###################################
    parser = argparse.ArgumentParser(description='this is the driver of the FireScene generator algo.')
    parser.add_argument('-i','--input', help='Input simulation name',required=True)
    parser.add_argument('-p','--parallel', help='flag for multiprocessing',required=False)
    args = parser.parse_args()

    #define FireName
    if args.input.isdigit():
        if args.input == '1':
            FireName = 'test'
        elif args.input == '2':
            FireName = 'fireFlux' 
        elif args.input == '3':
            FireName = 'knp14_skukuza6' 
        else:
            print('number not defined')
            sys.exit()
    else:
        FireName = args.input

    #define flag_parallel
    if args.parallel is None:
        flag_parallel = True
    else: 
        if  args.parallel in ['true', 'TRUE' , 'True' , '1', 't', 'y', 'yes', 'yeah', 'yup', 'certainly', 'uh-huh']:
            flag_parallel = True
        else:
            flag_parallel = False


    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('')
    print('run georeferencing OPTRIS ')
    print('         for ', FireName)
    print('         flag_parallel:', flag_parallel)
    print('')
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    inputConfig = imp.load_source('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py')
    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'): 
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']

    if socket.gethostname() == 'ubu':
        inputConfig.params_2DFS['root'] = '/media/ronan/2BD009BC1FECD50C/2014_SouthAfrica/'
    
    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] 
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 


    path_mir     = root_postproc + 'MIR/'
    path_mir_mat = path_mir + 'MAT/'
    path_mir_npy = path_mir + 'npy/'
    path_lwir_frame = 'FRAME/'
   
    mytools.ensure_dir(path_mir_npy)
     



    #read ignition time and load MAT info
    ####################################
    file_ignition_time = root_data + 'ignition_time.dat'
    f = open(file_ignition_time,'r')
    lines = f.readlines()
    ignitionTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
    endTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")
    fire_durationTime = (endTime-ignitionTime).total_seconds()


    if not(os.path.isfile(path_mir_npy+'lookupTableMIR.npy')):
        print('convert MAT file to npy ...')
        #convert MAT file to npy format
        #----------
        mat_file_all = sorted(glob.glob(path_mir_mat+'*.MAT'))
        lookupTable_time_MIRname_ = []
        for ifile, file_ in  enumerate(mat_file_all):
            print('{:5.2f}\r'.format(old_div(100.*ifile,len(mat_file_all))), end=' ')
            sys.stdout.flush()
            res = io.loadmat(file_)
            MIR_name = list(res.keys())[np.array([len(string) for string in list(res.keys())]).argmin()]
            
            T_min = res[MIR_name].min()
            T_max = res[MIR_name].max()

            in_ = np.array(res[MIR_name+'_DateTime'][0],dtype=np.int) 
            in_[-1] = 1.e3 * in_[-1]
            img_time = (datetime.datetime(*in_)-ignitionTime).total_seconds()
        
            if (img_time > -5 ) & (img_time <= fire_durationTime + 10):
                np.save(path_mir_npy+MIR_name,[img_time,datetime.datetime(*in_),T_min,T_max,res[MIR_name][::-1].T])
                lookupTable_time_MIRname_.append([MIR_name,img_time])

        lookupTableMIR = np.array(len(lookupTable_time_MIRname_)*[('mm',-999.)],dtype=np.dtype([('name','S100'),('time',float)]))
        lookupTableMIR = lookupTableMIR.view(np.recarray)
        lookupTable_time_MIRname_ = np.array(lookupTable_time_MIRname_)
        lookupTableMIR.name = lookupTable_time_MIRname_[:,0]
        lookupTableMIR.time = lookupTable_time_MIRname_[:,1]
        np.save(path_mir_npy+'lookupTableMIR',np.array(lookupTableMIR))
        print('done    ')
    
    else:
        lookupTableMIR = np.load(path_mir_npy+'lookupTableMIR.npy')
        lookupTableMIR = lookupTableMIR.view(np.recarray)


    lwir_gcps = [[115,166], [261,181], [305,187], [291,135], [133,98], [178,252]]
    mir_gcps  = [[25,119], [212,129], [266.5,138.5], [243,73], [43,34], [110,225]]
    src_pts = np.array((np.array(mir_gcps)[:,1],np.array(mir_gcps)[:,0])).T #; src_pts[:,1] =  mir.shape[1] - src_pts[:,1]
    dst_pts = np.array((np.array(lwir_gcps)[:,1],np.array(lwir_gcps)[:,0])).T #; src_pts[:,1] =  mir.shape[1] - src_pts[:,1]

    warp_matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
    warp_matrix = np.array(warp_matrix,dtype=np.float32)

    #loop around warped LWIR
    ####################################
    lwir_frame_files = sorted(glob.glob(path_lwir_frame+'*.p'))
    for i_lwir, lwir_frame_file in enumerate(lwir_frame_files):


        if i_lwir < 300: continue


        frame = pickle.load(open('FRAME/frame{:04d}.p'.format(i_lwir), 'rb'))
        print('{:4d} loaded'.format(frame.id), end=' ') 
       
        nx_lwir_, ny_lwir_ = frame.temp.shape
        lwir = cv2.warpPerspective(frame.temp, frame.H2Ref, (ny_lwir_,nx_lwir_))
        lwir = lwir[50:-50,50:-50] + 274.13

        idx_mir = np.abs(lookupTableMIR.time-frame.time_igni).argmin()
        mir_info =  np.load(path_mir_npy+lookupTableMIR.name[idx_mir]+'.npy')
  
        nx_lwir, ny_lwir = lwir.shape
        mir_warp1 = cv2.warpPerspective(mir_info[4], warp_matrix, (ny_lwir,nx_lwir), borderValue=mir_info[4].min(),flags=cv2.INTER_NEAREST)
        
        idx = np.where(lwir<350)
        lwir[idx] = 350
        

        g_lwir = get_gradient(lwir)
        g_mir_warp1  = get_gradient(mir_warp1)

        warp_matrix2_init = np.eye(3, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10000,  1e-10)
        (cc, warp_matrix2) = cv2.findTransformECC(g_lwir, g_mir_warp1, warp_matrix2_init, cv2.MOTION_HOMOGRAPHY, criteria)
       
        mir_warp2 = cv2.warpPerspective(mir_warp1, warp_matrix2, (ny_lwir,nx_lwir), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,borderValue=mir_info[4].min())
        g_mir_warp2 = get_gradient(mir_warp2)

        ax = plt.subplot(131)
        ax.imshow(np.ma.masked_where(g_lwir<1,g_lwir).T,origin='lower',interpolation='nearest')
        #ax.imshow(np.ma.masked_where(g_lwir     <1,g_lwir     ).T,origin='lower',interpolation='nearest',cmap=mpl.cm.OrRd_r)
        ax = plt.subplot(132)
        ax.imshow(np.ma.masked_where(g_mir_warp1<8,g_mir_warp1).T,origin='lower',interpolation='nearest')
        #ax.imshow(np.ma.masked_where(g_mir_warp2<8,g_mir_warp2).T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r,alpha=.5)
        
        ax = plt.subplot(133)
        g_mir_warp2 = get_gradient(mir_warp2)
        ax.imshow(np.ma.masked_where(g_lwir     <1,g_lwir     ).T,origin='lower',interpolation='nearest',cmap=mpl.cm.OrRd_r)
        ax.imshow(np.ma.masked_where(g_mir_warp2<1,g_mir_warp2).T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r,alpha=.5)
        
        plt.show()
        
        sys.exit()




