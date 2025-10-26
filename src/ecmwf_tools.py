from __future__ import print_function
from __future__ import division
from builtins import str
from builtins import range
from past.utils import old_div
import glob
import pdb
import os
import numpy as np
from numpy import *
import datetime
import time as Time
import sys
import asciitable
import socket 
import platform
import subprocess

######################################################################
def test_certificate():
    print('test ecaccess')
    print('#############')
    execFile = './test_ecaccess.sh'
    process = subprocess.Popen(execFile, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process.wait()
    out = process.stderr.readlines()
    if len(out) > 0 : 
        print(out) 
        print('ask for a new one')
        execFile = './ask_newCertificate.sh'
        process = subprocess.Popen(execFile)
        process.wait()
    else:
        return 0


######################################################################
def fetch_data(datetime_fire,                                 \
               flag_run,simul_name,                           \
               ectrans_name ='kcl_ftp',                       \
               dir_ECMWF    ='/mnt/MODIS_ECMWF_data/ECMWF/',  \
               dir_kclFtp   ='/mnt/ftp_kcl/volcano/ecmwf/'    ):

  
    #input info
    pc_name       = socket.gethostname()
    pc_archi      = platform.platform().split('-')[4]

    nc_filename_atmField_arr = [] 

    N_fire = len(datetime_fire)

    if flag_run == 0: 
        #config to send request
        flag_wait_ecmwf   = False           # True to upload from kcl FTP
        flag_write_request = True            #      and here False 
        flag_send_request = 0
        request_written = 0
    
    if flag_run == 1: 
        #config to upload the ecmwf file
        flag_wait_ecmwf   = True           # True to upload from kcl FTP
        flag_write_request = False            #      and here False 
        flag_send_request = 0
        request_written = 0


    #loop over fire
    file_in_ECMWF_queue = []
    request_id = 0    
    for i in range(N_fire):

        #load ECMWF files
        #################
        request_analysis = False
        request_tcwv     = False   # tcwv is kept to False
        
        year    = datetime_fire[i].year
        month   = datetime_fire[i].month
        day     = datetime_fire[i].day
        hour    = datetime_fire[i].hour
        minute  = datetime_fire[i].minute

        #get the closest time in ecmwf analysis output
        import time as Time
        t_ = datetime.datetime(int(year), int(month), int(day), int(hour), int(minute), 0, 0 )
        t_ref = datetime.datetime( int(year), int(month), int(day), 0, 0 , 0, 0 )
        d_t = (t_ - t_ref).total_seconds()
        d_t_ecmwf = round( old_div(d_t,(3600*6)) ) * (3600*6)
        t_ecmwf =  t_ref + datetime.timedelta(seconds=d_t_ecmwf)

        year_ecmwf   = t_ecmwf.year
        month_ecmwf  = t_ecmwf.month
        day_ecmwf    = t_ecmwf.day
        hour_ecmwf   = t_ecmwf.hour 
        minute_ecmwf = 0

        nc_filename_atmField= dir_ECMWF + 'Analysis/ecmwf_' +  "{0:04d}-{1:02d}-{2:02d}_{3:02d}:{4:02d}:{5:02d}.nc".\
                                      format(year_ecmwf,month_ecmwf,day_ecmwf,hour_ecmwf,minute_ecmwf,0)
        nc_filename_atmField_arr.append(nc_filename_atmField)

        res = glob.glob(nc_filename_atmField)
        if (len(res) != 1) & (os.path.basename(nc_filename_atmField) not in file_in_ECMWF_queue) :
            request_analysis = True
       
        if request_analysis : 
            request_written, flag_send_request = request_nc2ECMWF(request_id,request_analysis,request_tcwv,dir_kclFtp,dir_ECMWF,             \
                                                                      year_ecmwf,month_ecmwf,day_ecmwf,hour_ecmwf,                   \
                                                                      0, 0, 0,                               \
                                                                      file_in_ECMWF_queue,flag_wait_ecmwf,                           \
                                                                      flag_write_request,flag_send_request,request_written,flag_run, \
                                                                      pc_name,simul_name,ectrans_name,datetime_fire[i])            


            request_id += 1


    if (flag_run < 2) & (flag_send_request ==1 ):
        # send the final request 
        ##################
        print('send request to ECMWF final')
        import subprocess
        execFile = './send_request.sh'
        process = subprocess.Popen(execFile, stdout=subprocess.PIPE)
        process.wait()

    return nc_filename_atmField_arr

######################################################################
def md5(fileName, excludeLine="", includeLine=""):
    import hashlib
    """Compute md5 hash of the specified file"""
    m = hashlib.md5()
    try:
        fd = open(fileName,"rb")
    except IOError:
        print("Unable to open the file in readmode:", filename)
        return
    content = fd.readlines()
    fd.close()
    for eachLine in content:
        if excludeLine and eachLine.startswith(excludeLine):
            continue
        m.update(eachLine)
    m.update(includeLine)
    return m.hexdigest()


######################################################################
def request_nc2ECMWF(request_id,request_analysis,request_tcwv,dir_kclftp,dir_ECMWF,        \
                     year,month,day,hour,                                                  \
                     year_tcwv,month_tcwv,day_tcwv,                                        \
                     queue,wait_ecmwf,                                                     \
                     write_request_to_ecmwf,send_request_to_ecmwf,request_written,flag_run,\
                     computer_name,simul_name,ectrans_name,time_fire                                  ): 


    if write_request_to_ecmwf :
        #store history of the request
        if request_analysis:
            queue.append('ecmwf_'+"{0:04d}-{1:02d}-{2:02d}".format(year,month,day)+'_'+"{0:02d}:{1:02d}:{2:02d}".format(hour,0,0)+'.nc') 
        if request_tcwv:
            queue.append('ecmwf_tcwv_'+"{0:04d}-{1:02d}-{2:02d}".format(year_tcwv,month_tcwv,day_tcwv)+'.nc')

        # write the request
        ###################
        requestFile  = './mars_request.txt'

        # test to check how to append in the request file
            
        if send_request_to_ecmwf ==1 : 
            f2 = open(requestFile,'a')
            templateFile = './mars_request_template_x.txt'
            request_written += 1
            print('append request to ECMWF for ' + \
                    "{0:04d}-{1:02d}-{2:02d}_{3:02d}:{4:02d}:{5:02d}".format(year,month,day,hour,0,0), request_analysis,request_tcwv, request_written)

        if send_request_to_ecmwf ==0 : 
            f2 = open(requestFile,'w')
            templateFile = '../data_static/mars_request_template.txt'
            request_written += 1
            send_request_to_ecmwf = 1
            print('open request to ECMWF for ' + "{0:04d}-{1:02d}-{2:02d}_{3:02d}:{4:02d}:{5:02d}".format(year,month,day,hour,0,0), request_analysis,request_tcwv,request_written)

        f = open(templateFile,'r')

        for line in f.readlines():
            if line == 'run_analysis=\n':
                if request_analysis: 
                    f2.write(line.replace('\n','')+"true\n")
                else:
                    f2.write(line.replace('\n','')+"false\n")
            elif line == 'run_tcwv=\n':
                if request_tcwv: 
                    f2.write(line.replace('\n','')+"true\n")
                else:
                    f2.write(line.replace('\n','')+"false\n")
            elif line == 'ectrans_name=\n':
                f2.write(line.replace('\n','')+ectrans_name+"\n")
            elif line == 'mytime=\n':
                f2.write(line.replace('\n','')+"{0:02d}:{1:02d}:{2:02d}\n".format(hour,0,0))     
            elif line == 'mydate=\n':
                f2.write(line.replace('\n','')+"{0:04d}-{1:02d}-{2:02d}\n".format(year,month,day))
            elif line == 'mydate_tcwv=\n':
                f2.write(line.replace('\n','')+"{0:04d}-{1:02d}-{2:02d}\n".format(year_tcwv,month_tcwv,day_tcwv))            
            elif line == 'dirname=\n':
                f2.write(line.replace('\n','')+computer_name+'_'+simul_name+"_id_{0:06d}\n".format(request_id))
            elif line == 'step_tcwv=\n':
                if time_fire > datetime.datetime(2009,9,29,0,0,0):
                    f2.write(line.replace('\n','')+"0/3/6/9/12/15/18/21/24\n")
                else:
                    f2.write(line.replace('\n','')+"3/6/9/12/15/18/21/24\n")
            else:
                f2.write(line)
        f.close()
        f2.close()

    #if there is more than 100 request we send them to ecgate 
    if request_written == 51 : send_request_to_ecmwf = 2

    
    if send_request_to_ecmwf == 2:
        # send the request
        ##################
        print('send request to ECMWF')
        import subprocess
        execFile = './send_request.sh'
        process = subprocess.Popen(execFile, stdout=subprocess.PIPE)
        process.wait()
        send_request_to_ecmwf = 0
        request_written = 0

    if not wait_ecmwf:
        return request_written,send_request_to_ecmwf
    else:
        if flag_run != 1: 
            print('send request to ECMWF')
            import subprocess
            execFile = './send_request.sh'
            process = subprocess.Popen(execFile, stdout=subprocess.PIPE)
            process.wait()
            send_request_to_ecmwf = 0
            request_written = 0

    # wait the file to be send by ECWMF server
    ##########################################
    res = []
    import time

    a=0; b=0
    if request_analysis: a = 1
    if request_tcwv    : b = 1
    numberFileExpected = a+b
    
    nbre_File = 0
    time_control = datetime.datetime.now()
    while (nbre_File < numberFileExpected ): 
        time.sleep(5)
        res_ana = glob.glob(dir_kclftp+'ecmwf_'+"{0:04d}-{1:02d}-{2:02d}".format(year,month,day)+'_'+"{0:02d}:{1:02d}:{2:02d}".format(hour,0,0)+'.nc')
        res_tcwv = glob.glob(dir_kclftp+'ecmwf_tcwv_'+"{0:04d}-{1:02d}-{2:02d}".format(year_tcwv,month_tcwv,day_tcwv)+'.nc')
        nbre_File = len(res_ana) + len(res_tcwv) 
        time_elapse = float((datetime.datetime.now()-time_control).seconds)/3600. # in hours
        sys.stdout.write("\r wait for ECMWF ... ({0:2d} files expected)".format(numberFileExpected) + dir_kclftp+'ecmwf_'+"{0:04d}-{1:02d}-{2:02d}".format(year,month,day)+'_'+"{0:02d}:{1:02d}:{2:02d}".format(hour,0,0)+'.nc')
            
        if time_elapse > 12 :
            print('nbre file expected = ', numberFileExpected, '= ',a, b)
            print(dir_kclftp+'ecmwf_'+"{0:04d}-{1:02d}-{2:02d}".format(year,month,day)+'_'+"{0:02d}:{1:02d}:{2:02d}".format(hour,0,0)+'.nc') 
            print('Analysis ', res_ana)
            print(dir_kclftp+'ecmwf_tcwv_'+"{0:04d}-{1:02d}-{2:02d}".format(year_tcwv,month_tcwv,day_tcwv)+'.nc') 
            print('Tcwv     ', res_tcwv)
            pdb.set_trace()

    if request_analysis:
        md5file = glob.glob(dir_kclftp+'md5_'+"{0:04d}-{1:02d}-{2:02d}".format(year,month,day)+'_'+"{0:02d}:{1:02d}:{2:02d}".format(hour,0,0)+'.txt')[0]
        md5sum_ecmwf = open(md5file,'r').readline().split(' ')[0]
    
        ncfile = glob.glob(dir_kclftp+'ecmwf_'+"{0:04d}-{1:02d}-{2:02d}".format(year,month,day)+'_'+"{0:02d}:{1:02d}:{2:02d}".format(hour,0,0)+'.nc')[0]
        md5_kcl = ''
        time_control = datetime.datetime.now()    
        while(md5_kcl != md5sum_ecmwf):
            md5_kcl = md5(ncfile)
            time_elapse = float((datetime.datetime.now()-time_control).seconds)/3600. # in hours
            sys.stdout.write("\r wait for ECMWF upload...                       ")
            if time_elapse > 12 : 
                pdb.set_trace()
    sys.stdout.write("\r")

    if request_tcwv:
        md5filetcwv = glob.glob(dir_kclftp+'md5_tcwv_'+"{0:04d}-{1:02d}-{2:02d}".format(year_tcwv,month_tcwv,day_tcwv)+'.txt')[0]
        md5sum_tcwv = open(md5filetcwv,'r').readline().split(' ')[0]
    
        ncfiletcwv = glob.glob(dir_kclftp+'ecmwf_tcwv_'+"{0:04d}-{1:02d}-{2:02d}".format(year_tcwv,month_tcwv,day_tcwv)+'.nc')[0]
        md5_kcl = ''
        time_control = datetime.datetime.now()    
        while(md5_kcl != md5sum_tcwv):
            md5_kcl = md5(ncfiletcwv)
            time_elapse = float((datetime.datetime.now()-time_control).seconds)/3600. # in hours
            if time_elapse > 1 : 
                pdb.set_trace()

    # modve file to local server
    ############################
    import shutil
    if request_analysis: 
        shutil.move(ncfile    , dir_ECMWF+'Analysis/')
        os.remove(md5file)   
    if request_tcwv: 
        shutil.move(ncfiletcwv, dir_ECMWF+'Tcwv/'    )
        os.remove(md5filetcwv)   

    #done
    #####
    return request_written,send_request_to_ecmwf

######################################################################
def read_refLevel(table):
    import asciitable
    reader = asciitable.Basic()
    reader.header.splitter.delimiter = ' '
    reader.data.splitter.delimiter = ' '
    reader.header.splitter.process_line = None
    reader.data.splitter.process_line = None
    reader.data.start_line = 1

    data = reader.read(table)

    return data['A'], data['B']


######################################################################
def extract_atmospheric_profile(filename,lon,lat,sampling_factor):

    A_60glob,B_60glob   = read_refLevel('../data_static/referenceLevel_ecmwf_60.csv')  # use in fct extract_atmospheric_profile()
    A_91glob,B_91glob   = read_refLevel('../data_static/referenceLevel_ecmwf_90.csv')
    A_137glob,B_137glob = read_refLevel('../data_static/referenceLevel_ecmwf_137.csv')
 
    print(os.path.basename(filename))

    from netCDF4 import Dataset
    g = 9.81
    R = 287.058
    
    #Open the NetCDF file for reading.
    ncfile = Dataset(filename,'r')
  
    nclon  = ncfile.variables['longitude']
    nclat  = ncfile.variables['latitude']
    nctime = ncfile.variables['time']

    try :
        nclevel = ncfile.variables['level']
    except KeyError: 
        nclevel = ncfile.variables['levelist']

    ncpressure = ncfile.variables['lnsp']
       
    ncz        = ncfile.variables['z']

    ncT        = ncfile.variables['t']
    ncq        = ncfile.variables['q']
    ncu        = ncfile.variables['u']
    ncv        = ncfile.variables['v']
    
    # retrieve the data
    #1D var
    lons = nclon[:]
    lats = nclat[:]
    level         = nclevel[:]
    #2D var
    pressure_surf = np.exp(ncpressure[:][0,0,:,:])
    terrain       = old_div(ncz[:][0,0,:,:],g)
    #3D var
    Temperature   = ncT[:][0,:,:,:]
    Humidity      = ncq[:][0,:,:,:]
    vel_u         = ncu[:][0,:,:,:]
    vel_v         = ncv[:][0,:,:,:]
    # close file
    ncfile.close()

    # get the number pf level
    nprof = level.size

    # shift data so lons go from -180 to 180 instead of 0 to 360.
    from mpl_toolkits.basemap import shiftgrid
    for k in range(nprof): Temperature[k,:,:],tmp = shiftgrid(180.,Temperature[k,:,:],lons,start=False)
    for k in range(nprof): Humidity[k,:,:]   ,tmp = shiftgrid(180.,Humidity[k,:,:]   ,lons,start=False)
    for k in range(nprof): vel_u[k,:,:]      ,tmp = shiftgrid(180.,vel_u[k,:,:]      ,lons,start=False)
    for k in range(nprof): vel_v[k,:,:]      ,tmp = shiftgrid(180.,vel_v[k,:,:]      ,lons,start=False)
    pressure_surf,tmp = shiftgrid(180.,pressure_surf,lons,start=False)
    terrain      ,lons = shiftgrid(180.,terrain,lons,start=False)

    # get variable at the location of the cluster
    i_lon = np.round(( 180+ lon)*sampling_factor)
    i_lat = np.abs( np.round(lat-90)*sampling_factor)

    pressure_surf = pressure_surf[i_lat,i_lon]
    terrain       = terrain[i_lat,i_lon]
    Temperature   = Temperature[:,i_lat,i_lon]
    Humidity      = Humidity[:,i_lat,i_lon]
    vel_u         = vel_u[:,i_lat,i_lon]
    vel_v         = vel_v[:,i_lat,i_lon]

    # load reference level parameter
    if   nprof == 60 : 
        A = A_60glob 
        B = B_60glob
    elif nprof == 91 : 
        A = A_91glob 
        B = B_91glob
    elif nprof == 137 : 
        A = A_137glob 
        B = B_137glob
    else: 
        print('wrong number of line')
        pdb.set_trace()

    # compute pressure level
    pressure_mid = np.zeros(nprof+1)
    pressure     = np.zeros(nprof)
    for k in range(nprof+1):   pressure_mid[k] = A[k] + B[k]*pressure_surf
    for k in range(nprof): pressure[k]     = 0.5* ( pressure_mid[k] + pressure_mid[k+1] )

    # inverse order 
    pressure    = pressure[::-1]
    Temperature = Temperature[::-1]
    Humidity    = Humidity[::-1]
    vel_u       = vel_v[::-1]
    vel_v       = vel_v[::-1]

    T_all = np.zeros(nprof+1)
    T_all[0] = Temperature[0]
    T_all[1:nprof+2] = Temperature[:]

    z_all = np.zeros(nprof+1)
    z_all[0] = terrain

    alt = np.zeros(nprof)

    for kk in range(nprof) :
        
        integrale = 0.e0
        if kk > 0 :
            for iii in range(kk):
		        integrale = integrale + old_div(g,(R*T_all[iii])) * (z_all[iii+1]-z_all[iii])

        integrale_kk = old_div(g,(R*T_all[kk])) 
        
        alt[kk] = ( old_div((-1* np.log(old_div(pressure[kk],pressure_surf)) - integrale ), integrale_kk)  ) + z_all[kk]
        #if kk == 0: print alt[kk], z_all[kk], ( (-1* np.log(pressure[kk]/pressure_surf) - integrale ) / integrale_kk  )
            
        z_all[kk+1] = alt[kk]

    # compute relative humidity 
    rh = np.zeros(nprof)
    y_v = old_div(Humidity,(1-Humidity))             # vapor mixing ratio
    # pressure at saturation form sonntag http://cires.colorado.edu/~voemel/vp.html
    p_vsat =   np.exp(old_div(-6096.9385,Temperature) + 16.635794  - 2.711193e-2 * Temperature  + 1.673952e-5 * Temperature**2 + 2.433502 * np.log(Temperature) ) * 100 
    x_vsat = old_div(p_vsat,pressure)
    y_vsat = old_div(x_vsat,(x_vsat+(1-x_vsat)*28.85/18.01))
    rh = old_div(y_v,y_vsat) * 100

    # compute potential temperature
    theta = np.zeros(nprof)
    poo = 1.e5
    pi = (old_div(pressure,poo))**(8.314/29.07)
    theta = old_div(Temperature, pi)

    # dump atmospheric profile
    atm_profile = np.zeros(nprof+1, dtype=[('alt','float'),('pressure',float),('Temperature',float),('theta',float),('RH',float),('u',float),('v',float)])
    atm_profile['alt'][1:nprof+1]      = alt
    atm_profile['pressure'][1:nprof+1] = pressure
    atm_profile['Temperature'][1:nprof+1]        = Temperature
    atm_profile['theta'][1:nprof+1]    = theta
    atm_profile['RH'][1:nprof+1]       = rh
    atm_profile['u'][1:nprof+1]        = vel_u
    atm_profile['v'][1:nprof+1]        = vel_v
    # for the surface
    atm_profile['alt'][0]      = terrain
    atm_profile['pressure'][0] = pressure_surf
    atm_profile['Temperature'][0]        = Temperature[0]
    atm_profile['theta'][0]    = old_div(Temperature[0],(old_div(pressure_surf,poo))**(8.314/29.07))
    atm_profile['RH'][0]       = rh[0]
    atm_profile['u'][0]        = 0.0
    atm_profile['v'][0]        = 0.0

    from numpy import recarray
    atm_profile = atm_profile.view(recarray)
    
    return atm_profile       # +1 because we add the surafce in the atmospheric profile


#################################################
def dumpAtmProfile(fireDir,fireName,lon_ifire,lat_ifire,date,time,atm_prof): 
   
    N_atm_prof = len(atm_prof)    
    pres_surf = atm_prof.pressure[0]

    atmosFile = fireDir + 'atmospheric_profile_' + fireName + '.txt'
    line = []
    line.append('# atmopsheric profile from ECMWF Analysis on  '+date+'-'+time+'\n')
    line.append("# at long=  {0:8.3f}, lat=   {1:8.3f}\n".format(lon_ifire,lat_ifire))
    line.append('# surface pressure (Pa)     =  '    + str(pres_surf) + '\n')
    line.append('# terrain height from ECMWF = {0:13.6f} \n'.format(atm_prof.alt[0]))
    line.append('#\n')
    line.append('# altitude (ASL m)         pressue (Pa)           T (K)                theta(K)              RH (%)                u (m/s)              v (m/s) \n')
    for ii in range(1,N_atm_prof): 
        if (ii > 0) & (atm_prof.alt[ii] == 0): 
            break
        line.append( "{0:18.6f}   {1:18.6f}   {2:18.6f}   {3:18.6f}   {4:18.6f}   {5:18.6f}   {6:18.6f}\n".\
                                        format(atm_prof.alt[ii],atm_prof.pressure[ii],atm_prof.Temperature[ii], \
                                               atm_prof.theta[ii],atm_prof.RH[ii],atm_prof.u[ii],atm_prof.v[ii]) )


    f=open(atmosFile, 'w')                                        
    for kline in line: f.write(kline)
    f.close()
    return


#################################################
def read_atmosphericProfile(fileProf):

    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.splitter.process_line = None
    reader.data.start_line = 0
    data = reader.read(fileProf)

    alt = data['col1']
    pres = data['col2']
    Temp = data['col3']
    theta = data['col4']
    RH = data['col5']
    u = data['col6']
    v = data['col7']

    nmubLine = len(v)
    atm_prof =np.zeros(nmubLine+1, dtype= [('alt',float),('pressure',float),('Temperature',float),\
                                           ('RH',float),('theta',float),('u',float),('v',float)])
    atm_prof = atm_prof.view(np.recarray) 
    
    atm_prof.alt[1:nmubLine+1] = alt
    atm_prof.pressure[1:nmubLine+1] = pres
    atm_prof.Temperature[1:nmubLine+1] = Temp
    atm_prof.theta[1:nmubLine+1] = theta
    atm_prof.RH[1:nmubLine+1] = RH
    atm_prof.u[1:nmubLine+1] = u
    atm_prof.v[1:nmubLine+1] = v

    # read surface pressure
    f = open(fileProf,'r')
    for jj in range(3): line = f.readline()
    pres_surf = float(line.replace('\n','').split('=')[1])
    line = f.readline()
    topo = float(line.replace('\n','').split('=')[1])

    #bndF
    atm_prof.alt[0] = topo
    atm_prof.pressure[0] = pres_surf
    atm_prof.Temperature[0] = atm_prof.Temperature[1]
    atm_prof.theta[0] = atm_prof.theta[1]
    atm_prof.RH[0] = atm_prof.RH[1]
    atm_prof.u[0] = 0.e0
    atm_prof.v[0] = 0.e0
    
    return atm_prof


###################
if __name__ == '__main__':
###################

    '''
    example to retreive a Analysis file from ECMWF
    '''

    datetime_fire = [datetime.datetime(2000,12,31,15,10,00)]
    simul_name    = 'test'


    #test ecacces certificate
    test_certificate()

    #send request to ecmwf server
    flag_run      = 0 
    fetch_data(datetime_fire,flag_run,simul_name)

    #upload ecmwf file locally
    flag_run      = 1 
    fetch_data(datetime_fire,flag_run,simul_name)


