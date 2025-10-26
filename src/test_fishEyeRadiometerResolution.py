
import numpy as np
import imp
import sys
import os
import pdb 
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
import argparse
import asciitable
import cv2
from scipy import interpolate, ndimage
import subprocess
import pandas
from PIL import Image, ImageDraw
import multiprocessing
from scipy import stats
import math 
from mpl_toolkits.axes_grid1 import make_axes_locatable
import glob 
import shutil 
import importlib 
import math 


#homebrewed
import dart_tools
import fireScene3D as fS3D
import fireScene2D as fS2D
import lambertianEqual

sys.path.append('../../ViewFactor/')
import viewFactor
importlib.reload(dart_tools)





if True:
    FireName = 'testRadiometer2_fromBackup2'
    time_ff  = None
    #nbreBand = 40
    #dlambda = 1.615
    #first_lambda = 0.4
    id_img = np.arange(1,4)

if False:
    FireName = 'fds_poolFire'
    time_ff  = 20
    nbreBand = 100
    dlambda = 0.14
    first_lambda = 1.
    id_img = np.arange(2,6)

try:
    inputConfig =importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 
except:
    inputConfig = None
    params_DART = {#dir
                  #'root_dart_simulation': '/mnt/CERTEC/discY/DART_user_data/simulations/',
                  #'rout_dart_tools':      '/home/paugam/DART579_1186/tools/linux/',
                  'root_dart_simulation': '/home/paugam/DART_user_data/simulations/',
                  'rout_dart_tools':      '/home/paugam/DART579_1186/tools/linux/',
                  }
    root_postproc = None

fig = plt.figure(figsize=(15,5))
    
#load bands
with open(params_DART['root_dart_simulation']+'/'+FireName+'/'+'output/simulation.properties.txt','r') as f:
    simuprops = f.readlines()
bandnum = []
bandmin = []
bandmax = []
for line in simuprops:
    if 'lambdaMin' in line:
        bandnum.append(int(line.split('.')[1].replace('band','')))
        bandmin.append(float(line.split(':')[1]))
    if len(bandnum)>0:
        if 'dart.band{:d}.lambdaMax'.format(bandnum[-1]) in line:
            bandmax.append(float(line.split(':')[1]))
bandnum = np.array(bandnum)
bandmin = np.array(bandmin)
bandmax = np.array(bandmax)

nbreBand = len(bandnum)

vz_arr = [90, 106.7, 121.0]
radDir_arr = [[1,0,0],[1,0,0.3],[1,0,0.6]]
for [i_cam_type,vz,radDir] in zip(id_img, vz_arr, radDir_arr):
    #i_cam_type = 2
    va = 270
    flag_image_type = 'insideScene'
    qr_lambda = []
    lambda_arr = []
    dlambda_arr= []
    for iband in range(nbreBand):
        '''
        radiance_bckgd = dart_tools.load_DART_output(inputConfig,root_postproc,FireName+'_bckgd',time_ff,\
                           sensor='ITERX',product='Radiance',band='BAND{:d}'.format(iband),\
                           i_cam=i_cam_type,                                               \
                           vz=vz,                                                          \
                           va=va,                                                          \
                           flag_image_type = flag_image_type                               )
        '''
        radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,\
                           sensor='ITERX',product='Radiance',band='BAND{:d}'.format(iband),\
                           i_cam=i_cam_type,                                               \
                           vz=vz,                                                          \
                           va=va,                                                          \
                           flag_image_type = flag_image_type                               )

        pixelmask = np.zeros(radiance.shape)
        dx = 1./radiance.shape[0]
        nx = radiance.shape[0] # image is a square
        imgPxCoord = np.dstack(np.meshgrid(np.arange(dx/2,nx),np.arange(dx/2,nx)))
        imgCtCoord = [imgPxCoord[int(nx/2),int(nx/2),0], imgPxCoord[int(nx/2),int(nx/2),1]]
        pixelmask = np.where( np.linalg.norm(imgPxCoord-imgCtCoord, axis=2)>int(nx/2), 0, 1)

        if iband==0: 
            mask = np.where( (radiance)!=0,1,0)
            #mask_bckgd = np.where( (radiance_bckgd)!=0,1,0)
            costheta = lambertianEqual.pixelViewAngleFromFisheye(nx)
        dlambda_arr.append((bandmax[iband]-bandmin[iband]))
        lambda_arr.append(bandmin[iband]+dlambda_arr[-1]/2)
       
        if iband==7:
            #plt.imshow( np.ma.masked_where(pixelmask==1,radiance).T, origin='lower'); plt.show()
            ax=plt.subplot(1,3,int(i_cam_type))
            divider = make_axes_locatable(ax)
            cbaxes = divider.append_axes("right", size="5%", pad=0.05)
            im = ax.imshow(radiance.T, origin='lower')
            cbar = fig.colorbar(im ,cax = cbaxes)
            if i_cam_type == 3: cbar.set_label('Brightness Temperature (K)',labelpad=10)


        qr_lambda.append( 1.e-3*(( (radiance[np.where(pixelmask==1)]*costheta[np.where(pixelmask==1)]).sum()) * 2*math.pi/(len(np.where(pixelmask==1)[0])) )) 
    
        #plt.imshow(np.ma.masked_where(pixelmask==0, radiance).T, origin='lower')#,vmax=0.01)
        #plt.show()
        #sys.exit()
    qr = (np.array(dlambda_arr)*np.array(qr_lambda)).sum()


    '''
    dlambda = 5.0
    for iband in np.arange(100,105):
        radiance = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,\
                           sensor='ITER1',product='Radiance',band='BAND{:d}'.format(iband),\
                           i_cam=i_cam_type,                                               \
                           vz=vz,                                                          \
                           va=va,                                                          \
                           flag_image_type = flag_image_type                               )
        if iband==100: 
            lambda_arr.append(15+dlambda/2)
            mask = np.where(radiance!=0,1,0)
        else: 
            lambda_arr.append(lambda_arr[-1]+dlambda)
            if ((np.where(radiance!=0,1,0)-mask)**2).sum() != 0: 
                pdb.set_trace()
        dlambda_arr.append(dlambda)
        qr_lambda.append(radiance[np.where(mask==1)].sum()/(len(np.where(mask==1)[0])))
    '''
    
    sigma = 5.67e-8
    T  = 500
    conff= viewFactor.computeViewFactorHotPlateRadiometer([4,4],[0,0,1],[4.9,0,0.45],radDir,nx=1001)
    qr_theory = sigma * (T**4) * conff * 1.e-3 

    print ('{:6d} {:.5f} | {:.4f} {:.5f} | {:}'.format(radiance.shape[0], qr , conff, qr_theory, ((qr-qr_theory)/qr_theory)*100) )
    sys.stdout.flush()

fig.savefig('imageHotPlateQr.png',dpi=200)
plt.close(fig)

#plt.plot(lambda_arr, qr_lambda, '-o')
#plt.show()

