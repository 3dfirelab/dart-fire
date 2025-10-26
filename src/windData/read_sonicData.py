from __future__ import print_function
from __future__ import division
from builtins import range
from past.utils import old_div
import numpy as np
import datetime
import asciitable
import math 
from windrose import WindroseAxes
import matplotlib
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import sys
import pdb

#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)
        
        
##################################################################
def convert_fileFormat2timeSinceIgnition(data,ignition_time,time_ref):
    
    nbre_line = len(data)
    time = np.zeros(nbre_line)
    u    = np.zeros(nbre_line)
    v    = np.zeros(nbre_line)
    for i in range(nbre_line):

        str_time_stamp = data['TIMESTAMP'][i]
        year,month,day     = str_time_stamp.split(' ')[0].split('-')
        hour,minute,second = str_time_stamp.split(' ')[1].split(':')

        time[i] = (datetime.datetime(int(year),int(month),int(day),int(hour),int(minute),int(second)) - ignition_time ).total_seconds()

        wind_speed = data['WS_ms'][i]                # m/s
        wind_dir   = data['WindDir'][i] * 3.14/180.    # Radian

        u[i] =      wind_speed * math.cos(wind_dir)
        v[i] = -1 * wind_speed * math.sin(wind_dir)    # north is point from the toward the plot
    
    u_interp = np.interp(time_ref,time,u)
    v_interp = np.interp(time_ref,time,v)

    return u_interp, v_interp


##################################################################
def read_2Dsonic(filename, varname, ignition_time, time_serie):

    '''
    read 2D wxt located upwind of the fire
    '''
    
    field_name = ['time']
    nbre_measure  = len(varname)
    for name_ in varname:
        field_name.append('u'+name_)
        field_name.append('v'+name_)

    #output array
    out = np.zeros(len(time_serie),dtype=([ (name_,float) for name_ in field_name ]))
    out = out.view(np.recarray)
    out.time = time_serie

    #define reader
    reader = asciitable.Basic()
    reader.header.splitter.delimiter = ','
    reader.header.splitter.process_line = None
    reader.header.start_line = 1
    reader.data.splitter.process_line = None
    reader.data.splitter.delimiter = ','
    reader.data.start_line = 4

    for ii in range(nbre_measure):
        #read file
        data_ = reader.read(filename[ii])
        u, v= convert_fileFormat2timeSinceIgnition(data_,ignition_time,time_serie)
        out['u'+varname[ii]] = u 
        out['v'+varname[ii]] = v

    return out 


######################################################################
def new_axes(fig,rect):
    #fig = plt.figure(figsize=(8, 8), dpi=80, facecolor='w', edgecolor='w')
    #rect = [0.1, 0.1, 0.8, 0.8]
    ax = WindroseAxes(fig, rect, axisbg='w')
    fig.add_axes(ax)
    return ax


######################################################################
def set_legend(ax):
    l = ax.legend(1)
    plt.setp(l.get_texts(), fontsize=8)


######################################################################
def transform2SpeedDirection(time_ref,mean_wind):
    wind_speed = np.zeros(time_ref.shape[0])
    wind_dir   = np.zeros(time_ref.shape[0])

    for i in range(time_ref.shape[0]):
        wind_speed[i] = math.sqrt( mean_wind[0][i]**2 + mean_wind[1][i]**2)  
        tmp = old_div([mean_wind[0][i],mean_wind[1][i]],wind_speed[i])
        if tmp[1] > 0 :
            if tmp[0] > 0:
                wind_dir[i] = math.acos(tmp[0])
            elif tmp[0] < 0:
                wind_dir[i] = 3.14-math.acos(-tmp[0])
            else:
                wind_dir[i] = 3.14/2 
        elif tmp[1] < 0 :
            if tmp[0] > 0:
                wind_dir[i] = 2 * 3.14 - math.acos(tmp[0])
            elif tmp[0] < 0:
                wind_dir[i] = 3.14 + math.acos(-tmp[0])
            else:
                wind_dir[i] = 3.14/2 
        else:
             if tmp[0] > 0:
                wind_dir[i] = 0
             elif tmp[0] < 0:
                 wind_dir[i] = 3.14
             else: 
                 pdb.set_trace() # should not be here

    wind_dir = wind_dir * 180 / 3.14
    
    return wind_speed, wind_dir


######################################################################
def plot_windData(fig,rect,wind_speed,wind_dir,time_ref,time):
    #windrose like a stacked histogram with normed (displayed in percent) results
    ax = new_axes(fig,rect)
    ax.bar(wind_dir, wind_speed, normed=True, opening=0.8, edgecolor=None)
    #set_legend(ax)

    i_time = np.abs(time_ref-time).argmin()

    #plot current wind
    my_cmap = cm.get_cmap('jet')
    norm = matplotlib.colors.Normalize(wind_speed.min(), wind_speed.max())
    color_arrow = my_cmap(norm(wind_speed[i_time]))

    d_ws = old_div((wind_speed.max() - wind_speed.min()), 10)

    ax.arrow(wind_dir[i_time]*3.14/180, 2, 0, 12.4, alpha = 1, width = 0.1,
                 edgecolor = 'black', facecolor = color_arrow, lw = 1, zorder = 5,
                 head_width=.2, head_length=2)

    return 0

######################################################################
if __name__ == "__main__":
######################################################################

    print('nothing here')
