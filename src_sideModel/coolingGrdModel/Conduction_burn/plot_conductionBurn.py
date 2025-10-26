import numpy as np
import matplotlib as mpl 
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import asciitable
import sys
import os
import pdb 
import datetime
import scipy.optimize 
import math
import random
import matplotlib.cm as cm


#######################################################
def read_MIRdata(filename):
    reader = asciitable.NoHeader()
    reader.data.splitter.process_line = None
    reader.data.splitter.delimiter = ','
    reader.data.start_line = 0
    data = reader.read(filename)

    item = (0.,0.,0.,0.,0.,0.,0.,0.,0.)
    out = np.array([item]*len(data),dtype=np.dtype([('time',float),('tc1',float),('tc2',float),('tc3',float),\
                                                                   ('tc5',float),('tc7',float),('tc9',float),\
                                                                   ('tc10',float),('tc11',float)             ]))
    out = out.view(np.recarray)
    out.time = data['col1']
    out.tc1 = data['col2']
    out.tc2 = data['col3']
    out.tc3 = data['col4']
    out.tc5 = data['col5']
    out.tc7 = data['col6']
    out.tc9 = data['col7']
    out.tc10 = data['col8']
    out.tc11 = data['col9']

    return out


##################################################################
def convert_fileFormat2timeSinceIgnition(data,ignition_time,time_ref):
   
    nbre_line = len(data)
    nbre_tc =18

    time_i = np.zeros(nbre_line)
    tcs_i  = np.zeros([nbre_line,nbre_tc])

    for i in range(nbre_line):

        str_time_stamp = data['col1'][i]
        ymd = str_time_stamp.split(' ')[0]
        year,month,day     = ymd.split('-')
        hm = str_time_stamp.split(' ')[1]
        hour,minute = hm.split(':')
        second = 0
        millisecond = 0

        time_i[i] = (datetime.datetime(int(year),int(month),int(day),int(hour),int(minute),second,millisecond) - ignition_time ).total_seconds()
        for kk in range(nbre_tc): 
            tcs_i[i,kk] = data['col{0:d}'.format(kk+2)][i]    # K

    plt.plot(time_i, tcs_i[:,10])
    plt.plot(time_i, tcs_i[:,11])

    #add the second
    time_value, indices = np.unique(time_i, return_index=True)
    
    tcs_f = []
    time_f = []
    for time_value_ in time_value:
        index = np.where(time_i == time_value_)[0]
        if len(index) != 60:
            continue
        index = sorted(index)
        for ii, index_ in enumerate(index):
            time_f.append(time_i[index_] + 1.*ii)
            tcs_f.append(tcs_i[index_,:])
    
    tcs_ff = np.zeros([len(tcs_f),nbre_tc])
    for kk, item in enumerate(tcs_f):
        tcs_ff[kk,:] = tcs_f[kk]

    tcs_interp  = np.zeros([time_ref.shape[0],nbre_tc])
    
    for kk in range(nbre_tc):
        tcs_interp[:,kk] = np.interp(time_ref,time_f,tcs_ff[:,kk])

    plt.plot(time_ref, tcs_interp[:,10])
    plt.plot(time_ref, tcs_interp[:,11])

    return tcs_interp


##################################################################
def read_tc(filename,ignition_time,time_ref):

    '''
    read tc fuel bed
    '''
    
    #output array
    out = np.zeros(len(time_ref),dtype=([('time',float),             \
                                           ('tc1' ,float),('tc1_b' ,float),\
                                           ('tc2' ,float),('tc2_b' ,float),\
                                           ('tc3' ,float),('tc3_b' ,float),\
                                           ('tc5' ,float),('tc5_b' ,float),\
                                           ('tc7' ,float),('tc7_b' ,float),\
                                           ('tc9' ,float),('tc9_b' ,float),\
                                           ('tc10',float),('tc10_b',float),\
                                           ('tc11',float),('tc11_b',float) \
                                         ]))
    out = out.view(np.recarray)
    out.time = time_ref

    #read the two file
    reader = asciitable.NoHeader()
    reader.data.splitter.process_line = None
    reader.data.splitter.delimiter = ','
    reader.data.start_line = 1 
    data = reader.read(filename)
    tc= convert_fileFormat2timeSinceIgnition(data,ignition_time,time_ref)
    out.tc1   = tc[:,0]
    out.tc1_b = tc[:,1]
    out.tc2 = tc[:,2]
    out.tc2_b = tc[:,3]
    out.tc3 = tc[:,4]
    out.tc3_b = tc[:,5]
    out.tc5 = tc[:,8]
    out.tc5_b = tc[:,9]
    out.tc7 = tc[:,10]
    out.tc7_b = tc[:,11]
    out.tc9 = tc[:,12]
    out.tc9_b = tc[:,13]
    out.tc10 = tc[:,14]
    out.tc10_b = tc[:,15]
    out.tc11 = tc[:,16]
    out.tc11_b = tc[:,17]

    return out



######################################################################
if __name__ == "__main__":
######################################################################


        #read ignition time
        ###################
        year,month,day = 2013,7,24
        hour,minute,second = 12,21,20
        ignition_time = datetime.datetime(year,month,day,int(hour),int(minute),int(second))
        
        #read mir Data
        ################
        filename = 'Conduction_MWIR_K.csv'
        mirData = read_MIRdata(filename)

        #read tc fuel bed
        ################
        filename = 'Conduction_TC_K.csv'
        tcData = read_tc(filename,ignition_time,mirData.time)

        fig = plt.figure(figsize=(8,11))
        field_tc = ['tc1','tc2','tc3','tc5','tc7','tc9','tc10','tc11']
        for i_tc, field in enumerate(field_tc):
            
            ax = plt.subplot(8,1,i_tc+1)
            plt.plot(mirData.time, mirData[field],label='mir')
            plt.plot(tcData.time, tcData[field],label='tc_top')
            plt.plot(tcData.time, tcData[field+'_b'],label='tc_bottom')
            ax.set_ylim(200,1100)
            ax.text(700,800,field)
        
            if i_tc == 0:
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10})

        fig.savefig('Conduction_burn_temperature.png')
        plt.close(fig)

