from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
path_src = '/home/paugam/Src/'
import numpy as np
#import imp
import importlib
import sys
import os
import pdb 
import datetime
import matplotlib as mpl
#mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import argparse
import asciitable
import cv2
import operator
import math
import shutil 
import f90nml 
import pickle 
from scipy import ndimage 
import glob
import socket 


#import warnings
#warnings.filterwarnings("error") # this catch too many warning
np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning) # to stop at  VisibleDeprecationWarning
#np.warnings.filterwarnings('error', category=RuntimeWarning) # to stop at  RuntimeWarning like divide / 0

#homebrewed
import driver
import fireScene2D as fS2D
import fireScene3D as fS3D
sys.path.append('./windData/')
import read_sonicData as wind 
sys.path.append('./nadir_vis_image/')
import geoRef_vis  as visible
import geoRef_vis_ff2  as visible2

import create_fuel_map as fuel
import load_MesoNH_scene as mesoNH 
import load_FDS_scene as FDS
import cornerFireLocator as tracker
import rteModel
import dart_tools
import postprocessing_rt_output as pp

sys.path.append(path_src+'FireScene/data_static/')


##########################################
if __name__ == '__main__':
##########################################
    sys.settrace

    importlib.reload(tracker)
    importlib.reload(fS3D)
    importlib.reload(fS2D)
    importlib.reload(visible)
    importlib.reload(visible2)
    importlib.reload(fuel)
    importlib.reload(mesoNH)
    importlib.reload(FDS)
    importlib.reload(rteModel)
    importlib.reload(dart_tools)
    importlib.reload(pp)
    importlib.reload(driver)

    #FireName = 'test' 
    #FireName = 'fireFlux' 
    #FireName = 'knp14_skukuza6' 
    #FireName = 'rose_172' 
    
    parser = argparse.ArgumentParser(description='this is the driver of the FireScene generator algo.')
    parser.add_argument('-i','--input', help='Input simulation name',required=True)
    parser.add_argument('-s','--flag_restart', help='True = restart after last DART simulation completed',required=False)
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

    #define flag_restart
    if args.flag_restart is None:
        flag_restart = True
    else: 
        if  args.flag_restart in ['true', 'TRUE' , 'True' , '1', 't', 'y', 'yes', 'yeah', 'yup', 'certainly', 'uh-huh']:
            flag_restart = True
        else:
            flag_restart = False


    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('run sens for ', FireName)
    print('           flag_parallel:', flag_parallel)
    print('           flag_restart :', flag_restart)
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    print ('WARNING: ')
    print ('    * in vegT_FREm2_gaussian, clip on residence time (line 382 to avoide /0)')
    print ('    * in FireScene3D residence time x5 in "time_since_ff > 5*Rt_here" to avoid too many dead front')
    print ('')
    print ('')


    onlyFlags = ['onlyGas','onlyGrd','onlyVeg','onlySoot','lastCall']  # last call is all off

    for onlyFlag in onlyFlags:
        inputConfig =importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()
        if onlyFlag in inputConfig.params_model.keys():
            inputConfig.params_model[onlyFlag] = True
            print('##################')
            print('## '+onlyFlag+' ##')
            print('##################')
        driver.runFireScene(inputConfig,FireName,flag_parallel,flag_restart)

    
