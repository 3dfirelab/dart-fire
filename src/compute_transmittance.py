'''
to compute the transmittance from a given atmospheric profile using modtran
trans are computed for MIR and TIR of sensor using spectral response fct
BIRD and MODIS srf files are present.
'''
from __future__ import print_function
from __future__ import division

from builtins import range
from past.utils import old_div
import matplotlib as mpl
import socket

import datetime
import asciitable
import numpy as np
from numpy import *
from scipy import stats
import sys
import math
import glob
import os 
import shutil
from scipy import integrate
from PIL import Image
from matplotlib.widgets import Button
import matplotlib.pylab as plt
import pdb 
import ftplib
from osgeo import gdal,osr,ogr
import time as timeModule

#homebrewed
import ecmwf_tools 

##############################################################
def ECMWF_atm_tran(here, atm_profile_in,fire_name,viewAngle,    \
                   flag_atm='',sat='modis',                     \
                   srf_files=None,    \
                   start_band=None, width_band=None,\
                   run_modtran=True,MODTRAN_root='/home/paugam/.wine/drive_c/PcModWin5/bin/'):

    sat_type = sat.split('_')[0]
    if len(sat.split('_')) > 1 : 
        sat_name = sat.split('_')[1]
    else:
        sat_name = None

    MODTRAN_exe= here + 'run_MODtran.sh'
    #MODTRAN_root='/home/paugam/.wine/drive_c/PcModWin5/bin/'

    if run_modtran: 
        # read tape template
        f = open(MODTRAN_root+'ECMWF/tape5')
        tape5_template = f.readlines()
        f.close()

        for i in range(len(tape5_template)):
            tape5_template[i] = tape5_template[i].replace('\r','')

        # extract ...
        fix_str   = tape5_template[4][40:40+38]
        temp_str1 = tape5_template[5]
        temp_str2 = tape5_template[6]
        last_str  = tape5_template[-3:]
        tape5_init = list(tape5_template)
      
        if flag_atm == '' : 
            try :
                atm_profile_in.field
            except AttributeError:
                print('bad argument in ECMWF_atm_tran')
                print('flag_atm =', flag_atm)
                print('while atm_profile_in = ', atm_profile_in)
                pdb.set_trace()

            #from atmospheric profile
            alt      = (atm_profile_in.alt-atm_profile_in.alt[0]) * 1.e-3 # altitude in km AGL
            pressure = atm_profile_in.pressure * 1.e-2 # pressure in hPa
            temperature = atm_profile_in.Temperature      # temperature in K
            rh          = atm_profile_in.RH      # relative humidity

            n_atmprof = int(len(atm_profile_in))
            if n_atmprof < 60:
                
                for jj in range(n_atmprof):
                    temp_str= "{0:10.6f}{1:10.2e}{2:10.2e}{3:10.2e}".format(alt[jj],pressure[jj],temperature[jj],rh[jj])
                    tape5_template[jj*3+4]=temp_str+fix_str

            else:
                tape5_template=[''] * ( len(tape5_init) + 3*(n_atmprof-60) )
                tape5_template[0:len(tape5_init)-1] = tape5_init 
                tape5_template[3]= "{0:5d}".format(n_atmprof)+ tape5_template[3][5:5+72]
              
                for jj in range(n_atmprof):
                    temp_str= "{0:10.6f}{1:10.2e}{2:10.2e}{3:10.2e}".format(alt[jj],pressure[jj],temperature[jj],rh[jj])
                    tape5_template[jj*3+4]=temp_str+fix_str
                    tape5_template[jj*3+5]=temp_str1
                    tape5_template[jj*3+6]=temp_str2

        elif flag_atm == 'prescrib_atm':
            tape5_template = []
            tape5_template.append(tape5_init[0])
            tape5_template.append(tape5_init[1])
            tape5_template.append(tape5_init[2])
            tape5_template.append(tape5_init[-3])
            tape5_template.append(tape5_init[-2])
            tape5_template.append(tape5_init[-1])

            #modify the atm to the one set up in atm_profile_in
            if atm_profile_in == 'Mid-Latitude Summer':
                tape_5_atm =2 
            else:
                print('atm not defined')
                pdb.set_trace()
            tape5_template[0] = '{:s}{:1d}{:s}'.format(tape5_template[0][:4],tape_5_atm,tape5_template[0][5:])

        else:
            print('pb in def of the atm')
            pdb.set_trace()

        tape5_template[-3:]=last_str
        tape5_template[-3] = tape5_template[-3][:20]+"{0:10.6f}".format(180.-abs(viewAngle))+tape5_template[-3][30:]

        #dump tape5 file and save a copy
        outname_copy=MODTRAN_root+'ECMWF/'+fire_name + '.txt'
        f=open(outname_copy,'w')
        f.writelines(tape5_template)
        f.close()
        
        #copy tape5 file in modtran directory
        shutil.copy2(outname_copy,MODTRAN_root+'tape5')

        #execute Modtran
        os.chdir(MODTRAN_root)
        if os.path.isfile('tape7') : os.remove('tape7')
        import subprocess
        process = subprocess.Popen(MODTRAN_exe, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        process.wait()
        os.chdir(here)


    # read output
    #############
    #read tape 7 
    tape7_file = MODTRAN_root+'tape7'
    #get the index of the last line
    f = open(tape7_file,'r')
    lines = f.readlines()
    f.close()
    last_line_tape7 = -999
    for i_line,line in enumerate(lines): 
        if line.replace('\r','').replace('\n','') == ' -9999.':
            last_line_tape7 = i_line
    if last_line_tape7 < 0: 
        print('did not find the tag for the end of the tape7')
        print(tape7_file)
        pdb.set_trace()
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.splitter.process_line = None
    reader.data.start_line = 11
    reader.data.end_line = last_line_tape7
    data = reader.read(tape7_file)
    a1 = data['col1'][::-1]; a2= data['col2'][::-1]; a3= data['col3'][::-1]; a4= data['col4'][::-1]
    a5 = data['col5'][::-1]; a6= data['col6'][::-1]; a7= data['col7'][::-1]; a8= data['col8'][::-1]
     
    Wave_Leng_mod = np.array(10000./np.array(a1))
    MODtran_Trans = np.array(a2)
    #1E7 is used here to convert the unit in modtran (w*cm-2*st*cm-1) to mw*m-2*st*cm-1
    #MODtran_Rad   = np.array(np.array(a5)*10./(Wave_Leng_mod*Wave_Leng_mod))*1.e7


    # compute transmittance for channel 22,31
    if srf_files == None: 
        # if no srf files given we load default one.
        print('load srf files for', sat_type)
        if sat_type == 'modis' : 
            srf_file_band21 = here + '../data_static/spectralFunction/MODIS_'+sat_name+'_Band21_RSR.txt'
            srf_file_band22 = here + '../data_static/spectralFunction/MODIS_'+sat_name+'_Band22_RSR.txt'
            srf_file_band31 = here + '../data_static/spectralFunction/MODIS_'+sat_name+'_Band31_RSR.txt'
            srf_files = [srf_file_band21,srf_file_band22,srf_file_band31]
            band_name = ['21','22','31']
            start_band = [3.0,3.0,9.0]
            width_band = [1.5,1.5,3.0]
        elif sat_type == 'bird':
            srf_file_band22 = here + '../data_static/spectralFunction/BIRD_MIR.txt'
            srf_file_band31 = here + '../data_static/spectralFunction/BIRD_TIR.txt'
            srf_files = [srf_file_band22,srf_file_band31]
            band_name = ['MIR','TIR']
            start_band = [3.0,8.0]
            width_band = [1.5,2.0]
        else:
            print('bad def of sat argument in ECMWF_atm_tran.')
            pdb.set_trace()


    for i_band,srf_file in enumerate(srf_files):
  
        #read spectral response fct file 
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.splitter.process_line = None
        reader.data.start_line = 0
        data = reader.read(srf_file)
        if sat_type == 'modis' :
            band = np.array(data['col1']); channel= np.array(data['col2']); wave_leng= np.array(data['col3']); SRF= np.array(data['col4'])  
            if sat_name == 'AQUA' : wave_leng = wave_leng * 1.e-3
            index_2_keep = np.where(SRF > 0)
            if len(index_2_keep[0]) < len(SRF) :
                band = band[index_2_keep]; channel= channel[index_2_keep]; wave_leng= wave_leng[index_2_keep]; SRF=SRF[index_2_keep]
        elif  sat_type == 'bird':
            channel = np.array([1] * len(data)) ; wave_leng= np.array(data['col1']); SRF= np.array(data['col2'])
        else:
            pdb.set_trace()
    
        channel_value = list(set(channel))
        nbre_channel =  len(set(channel))

        if i_band == 0:
            trans = np.zeros([len(srf_files),nbre_channel]) - 99.9
        
        for i_channel,channel_val in enumerate(channel_value):
           
            #create a wavelength range to interpolate SRS and modtran result
            bin_wave = 0.01
            bin_nbre = int(old_div(width_band[i_band],bin_wave))
            wave_leng_base = np.arange(bin_nbre)*bin_wave + start_band[i_band]
            
            #interpolate the SRF
            index = np.where(np.array(channel) == channel_val)[0]
            wave_leng_ = wave_leng[index]  
            temp_      = SRF[index]
            SRF_base   =  np.interp(wave_leng_base, wave_leng_, temp_, left=0, right=0)

            #interpolate modtran trans
            New_MODtran_Trans = np.interp(wave_leng_base, Wave_Leng_mod, MODtran_Trans, left=0, right=0)
            #New_MODtran_Rad   = np.interp(wave_leng_, Wave_Leng_mod, MODtran_Rad  )

            modtran_transmittance = old_div(integrate.trapz(New_MODtran_Trans * SRF_base,wave_leng_base), integrate.trapz(SRF_base,wave_leng_base))
            trans[i_band,i_channel] = modtran_transmittance
   
    return trans, band_name

#################################################
if __name__ == "__main__":
#################################################

    sampling_factor  = 1.


    print('for modeled atmosphere')
    ########################
    atm_profile_in = 'Mid-Latitude Summer'
    here = os.getcwd()+'/'
    MODTRAN_root = '/home/paugam/.wine/drive_c/PcModWin5/bin/'
    view_angle = 0

    trans_bird, band_name  = ECMWF_atm_tran(here, atm_profile_in,'midLatSum',view_angle,flag_atm='prescrib_atm',\
                                            sat='bird',run_modtran=True,MODTRAN_root=MODTRAN_root)
    print(atm_profile_in, trans_bird.transpose())



    print('for specific atm profile')
    #########################

    fire_name = 'skukuza6'

    if fire_name == 'skukuza6':
        datetime_fire = [datetime.datetime(2014,8,26,11,0o7,33)]
        lon_fire = [31.448822496]
        lat_fire = [-25.09965372]
    
    if fire_name == 'skukuza4':
        datetime_fire = [datetime.datetime(2014,8,26,13,33,35)]
        lon_fire = [31.441350542]
        lat_fire = [-25.100860988]  
    
    if fire_name == 'shabeni3':
        datetime_fire = [datetime.datetime(2014,8,22,10,18,31)]
        lon_fire = [31.235542210]
        lat_fire = [-25.124886653]  

    if fire_name == 'shabeni1':
        datetime_fire = [datetime.datetime(2014,8,22,12,8,29)]
        lon_fire = [31.23792]
        lat_fire = [-25.11521]  

    view_angle_fire = [0.] #to correct later
    fireDir = '/home/paugam/Desktop/KNP14/'
    fireName = 'skukuza6'

    #test ecacces certificate
    ecmwf_tools.test_certificate()

    #send request to ecmwf server
    flag_run      = 0 
    ecmwf_tools.fetch_data(datetime_fire,flag_run,fireName,dir_ECMWF=fireDir)

    #upload ecmwf file locally
    flag_run      = 1 
    ecmwf_analysi_filename = ecmwf_tools.fetch_data(datetime_fire,flag_run,fireName,dir_ECMWF=fireDir)
  
    for i, filename in enumerate(ecmwf_analysi_filename): 
        #extract atm profile
        atm_prof = ecmwf_tools.extract_atmospheric_profile(filename,lon_fire[i],lat_fire[i],sampling_factor)

        #dump atmospheric profile
        ecmwf_tools.dumpAtmProfile(fireDir,fireName,lon_fire[i],lat_fire[i],datetime_fire[i].strftime('%Y-%m-%d'),datetime_fire[i].strftime('%H:%M:%S'),atm_prof)

        #run modtran
        trans_bird, band_name  = ECMWF_atm_tran(here, atm_prof,fireName,view_angle_fire[i],flag_atm='',\
                                            sat='bird',run_modtran=True,MODTRAN_root=MODTRAN_root)

        print(fireName , trans_bird.transpose())
