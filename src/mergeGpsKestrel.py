'''
Merge the data from the gps and the kestrel
to get accurate helicopter altitude
'''
from __future__ import division

from builtins import zip
from builtins import range
from past.utils import old_div
import sys
import pdb 
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import asciitable
import datetime
import shapefile

#################################################
def read_gps(filename):
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ','
    reader.data.splitter.process_line = None
    reader.data.start_line = 0
    data = reader.read(filename)

    time_tmp = datetime.datetime(1970,1,1,0,0,0)
    item = (time_tmp,0.,0.,0.,0.)
    out = np.array([item]*len(data),dtype=np.dtype([('time',datetime.datetime),\
                                                    ('lat',float),('lon',float),\
                                                    ('alt_hae',float),('alt_msl',float)]))
    out = out.view(np.recarray)
    for i in range(len(data)):
        year    = int(data['col1'][i].split(' ')[0].split('/')[2]) + 2000
        month   = int(data['col1'][i].split(' ')[0].split('/')[1])
        day     = int(data['col1'][i].split(' ')[0].split('/')[0])
        hour    = int(data['col1'][i].split(' ')[1].split(':')[0]) + 1 # correct to get BST which was the ref time for KNP14 
        minute  = int(data['col1'][i].split(' ')[1].split(':')[1])
        second = int(data['col1'][i].split(' ')[1].split(':')[2].replace('pm',''))

        out.time[i] = datetime.datetime(year,month,day,hour,minute,second)
        out.lat[i]  = data['col2'][i]
        out.lon[i]  = data['col3'][i]
        out.alt_hae[i]  = data['col4'][i]
        out.alt_msl[i]  = data['col5'][i]

    return out 


#################################################
def read_shapeFile_gps(filename,record_name=None):

    ctr = shapefile.Reader(filename)
    fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
    idx_name = np.where(fields_name == 'Comment')[0] - 1

        
    for i, (record,shape) in enumerate(zip(ctr.records(),ctr.shapes())):
        if record_name is not None:
            if record_name == record[idx_name]:
                pts         = shape.points #will show you the points of the polygon
                alts        = shape.z
                timeStamps  = [datetime.datetime.fromtimestamp(second_since_epoch) for second_since_epoch in shape.m ]
                break
        else:
            pts        = shape.points #will show you the points of the polygon
            alts        = shape.z
            timeStamps  = [datetime.datetime.fromtimestamp(second_since_epoch) for second_since_epoch in shape.m ]
            break

    time_tmp = datetime.datetime(1970,1,1,0,0,0)
    item = (time_tmp,0.,0.,0.,0.)
    out = np.array([item]*len(pts),dtype=np.dtype([('time',datetime.datetime),\
                                                    ('lat',float),('lon',float),\
                                                    ('alt_hae',float),('alt_msl',float)]))
    out = out.view(np.recarray)
    for i in range(len(pts)):
        out.time[i] = timeStamps[i]
        out.lat[i]  = pts[i][0]
        out.lon[i]  = pts[i][1]
        out.alt_hae[i]  = -999
        out.alt_msl[i]  = alts[i]

    return out 



#################################################
def read_kestrel(filename):
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ','
    reader.data.splitter.process_line = None
    reader.data.start_line = 2
    data = reader.read(filename)

    time_tmp = datetime.datetime(1970,1,1,0,0,0)
    item = (time_tmp,0.)
    out = np.array([item]*len(data),dtype=np.dtype([('time',datetime.datetime),\
                                                    ('alt',float)]))
    out = out.view(np.recarray)
    for i in range(len(data)):
        year    = int(data['col1'][i].split('-')[0])
        month   = int(data['col1'][i].split('-')[1])
        day     = int(data['col1'][i].split('-')[2])
        hour    = int(data['col1'][i].split('-')[3].split(':')[0]) 
        minute  = int(data['col1'][i].split('-')[3].split(':')[1])
        second  = int(data['col1'][i].split('-')[3].split(':')[2])

        out.time[i] = datetime.datetime(year,month,day,hour,minute,second)
        out.alt[i]  = data['col15'][i]

    return out 


#################################################
if __name__ == "__main__":
#################################################

    ##Skukuza6
    #root        = '/home/paugam/2014_SouthAfrica/26th/burn1/'
    #gpsFile     = root + 'helicopter_gps/H082610A_burn1.pos'
    #kestrelFile = root + 'helicopter_kestrel/20140826A_BUNRN1.CSV'
    #outputFile = root + '../../Postproc/Skukuza6/Instruments_Location/helicopter_gps_corrected.txt' 
    
    ##Shabeni3
    root = '/home/paugam/2014_SouthAfrica/'
    path_postproc = root + 'Postproc/Shabeni3/'
    gpsFile      = path_postproc + 'Instruments_Location/helico/Line_gen'
    record_name = ''
    path_root   =  root + '22th/burn1/'
    kestrelFile = path_root + 'helicopter_kestrel/20140822_BURN1.CSV'
    outputFile =  path_postproc + 'Instruments_Location/helicopter_gps_corrected2.txt' 

    ##Shabeni1
    root = '/home/paugam/2014_SouthAfrica/'
    path_postproc = root + 'Postproc/Shabeni1/'
    gpsFile      = path_postproc + 'Instruments_Location/helico/Line_gen'
    record_name = ''
    path_root   =  root + '22th/burn2/'
    kestrelFile = path_root + 'helicopter_kestrel/20140822_BURN2.CSV'
    outputFile =  path_postproc + 'Instruments_Location/helicopter_gps_corrected.txt' 


    #read data
    #gpsData     = read_gps(gpsFile)
    gpsData     = read_shapeFile_gps(gpsFile)
    kestrelData = read_kestrel(kestrelFile)

    #read ignition time
    time_info = path_root + 'ignition_time.dat'
    f = open(time_info,'r')
    lines = f.readlines()
    f.close()
    year    = 2014
    month   = 8
    day     = int(path_root.split('/')[-3].split('t')[0])
    hour         = int(lines[0].split(':')[0]) 
    minute       = int(lines[0].split(':')[1])
    second       = int(lines[0].split(':')[2])
    ignitionTime = datetime.datetime(year,month,day,hour,minute,second)
    hour    = int(lines[1].split(':')[0]) 
    minute  = int(lines[1].split(':')[1])
    second  = int(lines[1].split(':')[2])
    endTime = datetime.datetime(year,month,day,hour,minute,second)


    #filter data around the time of the fire
    indices = np.where( (gpsData.time <= endTime) & (gpsData.time >= ignitionTime) )
    gpsData_original = np.copy(gpsData)
    gpsData_original = gpsData_original.view(np.recarray)
    gpsData = gpsData[indices]
    gpsData = gpsData.view(np.recarray)

    #merge data 
    time_tmp = datetime.datetime(1970,1,1,0,0,0)
    item = (time_tmp,0.,0.,0.,0.,0.,0.)
    out = np.array([item]*len(gpsData),dtype=np.dtype([('time',datetime.datetime),('timeS',float),\
                                                    ('lat',float),('lon',float),\
                                                    ('alt_hae',float),('alt_msl',float),('alt_kestrel',float)]))
    out = out.view(np.recarray)
    out.time[:]     = gpsData.time
    out.timeS[:]    = [(gpsData.time[i] - ignitionTime).total_seconds() for i in range(len(out))]

    out.lat[:]      = gpsData.lat
    out.lon[:]      = gpsData.lon
    out.alt_hae[:]  = gpsData.alt_hae
    out.alt_msl[:]  = gpsData.alt_msl
    
    for i in range(len(out)):
        index_above = np.where(kestrelData.time >= out.time[i])[0][0]
        index_below = np.where(kestrelData.time <= out.time[i])[0][-1]

        if index_above == index_below : 
            out.alt_kestrel[i] = kestrelData.alt[index_above]
            continue
        else:
            time_above = kestrelData.time[index_above]
            time_below = kestrelData.time[index_below]

            alt_above  = kestrelData.alt[index_above]
            alt_below  = kestrelData.alt[index_below]

            out.alt_kestrel[i] = old_div((alt_above - alt_below),(time_above-time_below).total_seconds()) * (out.time[i]-time_below).total_seconds() + alt_below

    #dump output file
    f = open(outputFile,'w')
    f.write('time                 time_S    lon              lat                 alt_hae (m)    alt_msl (m)      alt_kestrel (m)\n')
    for i in range(len(out)):
        line = "{0:04d}-{1:02d}-{2:02d}-{3:02d}:{4:02d}:{5:02d}  {6:06d}".format(out.time[i].year, out.time[i].month,  out.time[i].day,\
                                                                                 out.time[i].hour, out.time[i].minute, out.time[i].second, \
                                                                                 int(out.timeS[i])) \
             + "{0:16.9f}  {1:16.9f}  {2:13.3f}  {3:13.3f}  {4:13.1f}\n".\
                format(out.lat[i], out.lon[i], out.alt_hae[i], out.alt_msl[i], out.alt_kestrel[i])
        f.write(line)

    f.close()


