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
import scipy.special as sps


######################################################################
def planck_radiance(wavelength,BT):
    # input: wavelength is the wavelength in micron
    #        BT is the brightness Temperature
    # output: the Radiance in W/(m2.sr.um) 
    #
    #      Quantity      Sym.     Value          Unit         Relative
    #                                                      uncertainty (ppm)
    #    -------------------------------------------------------------------
    #     speed of light   c    299792458          m/s          exact
    #      in a vacuum
    #
    #        Planck        h    6.6260755(40)   1.0e-34Js       0.60
    #       constant
    #
    #       Boltzmann      k    1.380658(12)    1.0e-index      8.5
    #       constant

    c = 299792458.e0
    h = 6.6260755e-34 
    k = 1.380658e-23

    # constant
    c1 =  2*h*c*c  # [W.m2]
    c2 =  h*c/k    # [K.m]

    L = c1 / ( (wavelength[:]*1.e-6)**5 * ( np.exp(c2/(wavelength[:]*1.e-6*BT[:]) ) - 1 ) ) * 1.e-6

    return L


######################################################################
def planck_temperature(wavelength,radiance):
    # input: wavelength is the wavelength in micron
    #        Rad is the Radianace W/(m2.sr.um)
    # output: the Brightness Temperature
    #
    #      Quantity      Sym.     Value          Unit         Relative
    #                                                      uncertainty (ppm)
    #    -------------------------------------------------------------------
    #     speed of light   c    299792458          m/s          exact
    #      in a vacuum
    #
    #        Planck        h    6.6260755(40)   1.0e-34Js       0.60
    #       constant
    #
    #       Boltzmann      k    1.380658(12)    1.0e-23J/K      8.5
    #       constant
    
    c = 299792458.e0
    h = 6.6260755e-34 
    k = 1.380658e-23

    # constant
    c1 =  2*h*c*c  # [W.m2]
    c2 =  h*c/k    # [K.m]
    
    return c2 / ( wavelength[:]*1.e-6 * np.log( c1/( (wavelength[:]*1.e-6)**5 * radiance*1.e6 ) + 1 ) )


##################################################################
def convert_fileFormat2timeSinceIgnition(data,ignition_time,time_ref,ros):
    

    headers_all = np.array(list(data.viewkeys()))
    headers = []
    nbre_line = len(data)
    for header in headers_all:
        if 'FuelTemp' in header: 
            headers.append(header)
    nbre_tc = len(headers) 

    time = np.zeros(nbre_line)
    tcs  = np.zeros([nbre_line,nbre_tc])

    for i in range(nbre_line):

        str_time_stamp = data['TIMESTAMP'][i]
        year,month,day     = str_time_stamp.split(' ')[0].split('-')
        hour,minute,second = str_time_stamp.split(' ')[1].split(':')
        second_all = float(second)
        second = int(second_all)
        millisecond = int((second_all - second) * 1.e3)

        time[i] = ros * (datetime.datetime(int(year),int(month),int(day),int(hour),int(minute),second,millisecond) - ignition_time ).total_seconds()
        for kk in range(nbre_tc): 
            tcs[i,kk] = data[headers[kk]][i] + 273.    # K

    tcs_interp  = np.zeros([time_ref.shape[0],nbre_tc])
    
    for kk in range(nbre_tc):
        tcs_interp[:,kk] = np.interp(time_ref,time,tcs[:,kk])

    return tcs_interp


##################################################################
def read_tc(dir_input,burn_name,ignition_time,time_ref,ros):

    '''
    read tc fuel bed
    '''
    
    #output array
    out = np.zeros(len(time_ref),dtype=([('time',float),             \
                                           ('tc1' ,float),('tc2' ,float),\
                                           ('tc3' ,float),('tc4' ,float),\
                                           ('tc5' ,float),('tc6' ,float),\
                                           ('tc7' ,float),('tc8' ,float),\
                                           ('tc9' ,float),('tc10',float),\
                                           ('tc11',float),('tc12',float),\
                                           ('tc13',float),('tc14',float),('tc15',float)\
                                          ]))
    out = out.view(np.recarray)
    out.time = time_ref

    #read the two file
    reader = asciitable.Basic()
    reader.header.splitter.delimiter = ','
    reader.header.splitter.process_line = None
    reader.header.start_line = 1
    reader.data.splitter.process_line = None
    reader.data.splitter.delimiter = ','
    reader.data.start_line = 4   
    file_1 = dir_input + 'tc_fuel_{0:s}_1.dat'.format(burn_name) # 8 tc
    data_1 = reader.read(file_1)
    tc_1= convert_fileFormat2timeSinceIgnition(data_1,ignition_time,time_ref,ros)
    out.tc1 = tc_1[:,0]
    out.tc2 = tc_1[:,1]
    out.tc3 = tc_1[:,2]
    out.tc4 = tc_1[:,3]
    out.tc5 = tc_1[:,4]
    out.tc6 = tc_1[:,5]
    out.tc7 = tc_1[:,6]
    out.tc8 = tc_1[:,7]

    reader = asciitable.Basic()
    reader.header.splitter.delimiter = ','
    reader.header.splitter.process_line = None
    reader.header.start_line = 1
    reader.data.splitter.process_line = None
    reader.data.splitter.delimiter = ','
    reader.data.start_line = 4    
    file_2 = dir_input + 'tc_fuel_{0:s}_2.dat'.format(burn_name) # 6 tc
    data_2 = reader.read(file_2)
    tc_2 = convert_fileFormat2timeSinceIgnition(data_2,ignition_time,time_ref,ros)
    out.tc9  = tc_2[:,0]
    out.tc10 = tc_2[:,1]
    out.tc11 = tc_2[:,2]
    out.tc12 = tc_2[:,3]
    out.tc13 = tc_2[:,4]
    out.tc14 = tc_2[:,5]
    out.tc15 = tc_2[:,6]

    return out


######################################################################
def plotxyz(data):

    fig, ax = plt.subplots()
    ax.imshow(data, cmap=cm.jet, interpolation='nearest')

    numrows, numcols = data.shape
    def format_coord(x, y):
        col = int(x+0.5)
        row = int(y+0.5)
        if col>=0 and col<numcols and row>=0 and row<numrows:
            z = data[row,col]
            return 'x=%d, y=%d, z=%5.3f'%(x, y, z)
        else:
            return 'x=%d, y=%d'%(x, y)

    ax.format_coord = format_coord
    plt.show()


#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)


######################################################################
def vegT_cooling_law(x_2ff,T_ambient,ros,flag='distance'):
    '''
    see ../firescene_4dart/cooling_veg_law for the derivation
    '''
    x = np.arange(-200*ros,800*ros,ros)
    a = 11.545
    b =  1.654
    c =  0.095
    d =  0.835
    f =  6.451
    if flag == 'time': 
        f = 115.200
        if ros != 1:
            print 'bad def of ros, stop here....'
            pdb.set_trace()
    params = [a, b, c, d, f]

    def lamda_fct_here(x,params):
        y = np.zeros(x.shape)
        for i,x_ in enumerate(x):
            a, b, c, d, f = params
            e = T_ambient
            if x_ < f : 
                y[i] = e
            else:
                y[i] =  e + a/ros**b * (x_-f)**b * math.exp(-c/ros**d * (x_-f)**d)
        return y
    
    Temp = lamda_fct_here(x,params)

    return np.interp(x_2ff,x,Temp)

######################################################
def load_clean_fit_tc_mir(burn_name , ros= 1 , dir_out='./time/',flag_read_tc=True, flag_opt_cooling=True, flag_opt_noise=True):
        
    #flag_read_tc     = True
    #flag_opt_cooling = True
    #flag_opt_noise   = True  
    
    if burn_name == '172':
        weird_tc_2_remove = ['tc2','tc6','tc3','tc9','tc4','tc1','tc8','tc13']
    elif burn_name == '141':
        weird_tc_2_remove = []
    elif burn_name == '171':
        weird_tc_2_remove = ['tc4','tc2','tc11']
    elif burn_name == '173':
        weird_tc_2_remove = ['tc4','tc3','tc2','tc5','tc12']
    elif burn_name == '181':
        weird_tc_2_remove = ['tc12','tc6']
    elif burn_name == '182':
        weird_tc_2_remove = ['tc4','tc3','tc2']
    elif burn_name == '183':
        weird_tc_2_remove = ['tc5','tc2','tc10']
    elif burn_name == '184':
        weird_tc_2_remove = ['tc4','tc7']
    elif burn_name == '185':
        weird_tc_2_remove = ['tc4','tc7']
    #elif burn_name == '186':                             weird behaviour ahead of the ff
    #    weird_tc_2_remove = ['tc9','tc4','tc3','tc6']
    elif burn_name == '187':
        weird_tc_2_remove = ['tc14']
    elif burn_name == '188':
        weird_tc_2_remove = ['tc9','tc4','tc11']
    
    else: 
        print 'missing list of weird tc'
        pdb.set_trace()


    #ros       = .056
    #dir_out = './distance/'

    #deal with path
    #path_data     = '/home/paugam/2013_rose/'+burn_name[0:2]+'_june_2013/RUN'+burn_name[2]+'/'
    #path_postproc = '/home/paugam/2013_rose/Postproc/'+burn_name[0:2]+'_june_2013/RUN'+burn_name[2]+'/'
    path_data     = '/home/paugam/Src/firescene_4dart/cooling_veg_law/data/'
    path_postproc = '/home/paugam/Src/firescene_4dart/data_in/rose_mirCam/'
    
    ensure_dir(dir_out)



    ######################
    # read tc and MIR data   
    ######################

    if flag_read_tc:   # set true to load the data
        #read ignition time
        ###################
        file_ignition_time = path_data + 'ignition_time.dat'
        f = open(file_ignition_time,'r')
        lines = f.readlines()
        year,month,day = 2013,6,int(burn_name[0:2])
        hour,minute,second = lines[0].split(':')
        ignition_time = datetime.datetime(year,month,day,int(hour),int(minute),int(second))
        hour,minute,second = lines[1].split(':')
        end_time = datetime.datetime(year,month,day,int(hour),int(minute),int(second))
        duration_time = (end_time-ignition_time).total_seconds()

        #define ref time line
        ####################
        time_ref = np.arange(-20.*ros,(1000.+.5)*ros,.5*ros)

        #read tc fuel bed
        ################
        dir_tc_fuel = path_data + 'TC_Fuel/'
        tcFuel = read_tc(dir_tc_fuel,burn_name,ignition_time,time_ref,ros)
        
        # read corresponding MIR data  
        ############
        file_mir_data = path_postproc + 'Tower_MirCam/time_T_ThCple.dat'
        mir_data = np.zeros(len(time_ref),dtype=([('time',float),             \
                                           ('tc1' ,float),('tc2' ,float),\
                                           ('tc3' ,float),('tc4' ,float),\
                                           ('tc5' ,float),('tc6' ,float),\
                                           ('tc7' ,float),('tc8' ,float),\
                                           ('tc9' ,float),('tc10',float),\
                                           ('tc11',float),('tc12',float),\
                                           ('tc13',float),('tc14',float),('tc15',float)\
                                           ]))
        diff = np.array(mir_data)
        mir_data = mir_data.view(np.recarray)
        diff = diff.view(np.recarray)
        
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.start_line = 0
        reader.data.splitter.process_line = None
        data = reader.read(file_mir_data)
        
        mir_data.time = time_ref
        diff.time     = time_ref
        mir_data.tc1  = np.interp(time_ref,data['col1'],data['col2'])
        mir_data.tc2  = np.interp(time_ref,data['col1'],data['col3'])
        mir_data.tc3  = np.interp(time_ref,data['col1'],data['col4'])
        mir_data.tc4  = np.interp(time_ref,data['col1'],data['col5'])
        mir_data.tc5  = np.interp(time_ref,data['col1'],data['col6'])
        mir_data.tc6  = np.interp(time_ref,data['col1'],data['col7'])
        mir_data.tc7  = np.interp(time_ref,data['col1'],data['col8'])
        mir_data.tc8  = np.interp(time_ref,data['col1'],data['col9'])
        mir_data.tc9  = np.interp(time_ref,data['col1'],data['col10'])
        mir_data.tc10  = np.interp(time_ref,data['col1'],data['col11'])
        mir_data.tc11  = np.interp(time_ref,data['col1'],data['col12'])
        mir_data.tc12  = np.interp(time_ref,data['col1'],data['col13'])
        mir_data.tc13  = np.interp(time_ref,data['col1'],data['col14'])
        mir_data.tc14  = np.interp(time_ref,data['col1'],data['col15'])
        mir_data.tc15  = np.interp(time_ref,data['col1'],data['col16'])

        #do the substraction in radiance and transform back to BT to get emission from the board and other crap (ie ashes)
        for field in tcFuel.dtype.names:
                if field == 'time' : continue
                tmp = np.zeros(time_ref.shape)
                index = np.where(mir_data[field] > 475.874)
                waveLenght = np.zeros(len(index[0])) + 3.9

                #tmp[index] =planck_radiance(waveLenght,mir_data[field][index]) - planck_radiance(waveLenght,tcFuel[field][index])
                tmp[index] = (mir_data[field][index]**4 - tcFuel[field][index]**4)**(1./4)
                
                diff[field] = np.array(tmp)


        #clean the data
        ###############
        print 'bad field:'
        bad_field = []
        for field in tcFuel.dtype.names:
            if field == 'time' : continue
            if tcFuel[field].min() < 0 : 
                tcFuel[field] = -999
                diff[field] = -999
                print field
                bad_field.append(field)
            if tcFuel[field].max() > 1500 : 
                tcFuel[field] = -999
                diff[field] = -999
                print field
                bad_field.append(field)

            if np.isnan(tcFuel[field].min()):
                tcFuel[field] = -999
                diff[field] = -999
                print field
                bad_field.append(field)

        #plot
        #####
        if True:
            ax = plt.subplot()
            for field in tcFuel.dtype.names:
                if field == 'time' : continue
                ax.plot(diff.time,diff[field],label=field)
            legend = ax.legend(loc='right', shadow=False)
            plt.show()

        #remove weird tc
        field_ok = list(tcFuel.dtype.names)
        field_ok.remove('time')
        for field in bad_field:
            field_ok.remove(field)
        # plus
        for weird_tc_2_remove_ in weird_tc_2_remove:
            field_ok.remove(weird_tc_2_remove_)
        #field_ok.remove('tc2') # double pic
        #field_ok.remove('tc6') # double pic
        #field_ok.remove('tc3') # double pic
        #field_ok.remove('tc9') # double pic
        #field_ok.remove('tc4')  # max temp is at 300

        #replot
        ######
        if True:
            ax = plt.subplot()
            for field in field_ok:
                ax.plot(diff.time,diff[field],label=field)
            legend = ax.legend(loc='right', shadow=False)
            plt.show()

        #set all tc so that they pick at the same time and remove the pre fire front value
        #we aare just interested by the cooling trail
        ##############################################
        time_ref_centred = ros*np.arange(0.,600.,.5)
        nbre_line = time_ref_centred.shape[0]
        nbre_tc = len(field_ok)
        diff_centred = np.zeros([nbre_line,nbre_tc])

        time_peak = 150*ros
        for i_tc,field in enumerate(field_ok):
            index   = tcFuel[field].argmax()
            timeMax = tcFuel.time[index]
            time_shift = timeMax - time_peak

            diff_centred[:,i_tc] = np.interp(time_ref_centred,diff.time-time_shift,diff[field])
            #remove value form before the peak
            index = np.where(time_ref_centred < 163)
            diff_centred[index[0],i_tc] = -999
            #remove <0 value
            index = np.where(diff_centred[:,i_tc] < 0)
            diff_centred[index[0],i_tc] = -999
            #remove the tail of zeros
            index = np.where(diff_centred[:,i_tc] == 0)
            diff_centred[index[0],i_tc] = -999


        #replot
        ######
        my_cmap = cm.get_cmap('jet')
        norm = mpl.colors.Normalize(1,len(field_ok))
        ax = plt.subplot()
        for i_tc, field in enumerate(field_ok):
            ax.scatter(time_ref_centred,diff_centred[:,i_tc],label=field,color=my_cmap(norm(i_tc+1)))
        legend = ax.legend(loc='right', shadow=False)
        plt.show()


        #save data
        ##########
        x = []
        y = []
        for i_tc, field in enumerate(field_ok):
            for i_time in range(nbre_line):
                if diff_centred[i_time,i_tc] > -999 : 
                    x.append(time_ref_centred[i_time])
                    y.append(diff_centred[i_time,i_tc])

        data_x = np.array(x)
        data_y = np.array(y)
        
        #sorted_index = np.argsort(data_x)
        #data_x = [data_x[i] for i in sorted_index]
        #data_y = [data_y[i] for i in sorted_index]

        data = [data_x,data_y]

        np.save(dir_out + 'data2Fit_diff_'+burn_name,data)

        sys.exit()
    else: 
        data = np.load(dir_out + 'data2Fit_diff_'+burn_name+'.npy')
        data_x = np.array(data[0])
        data_y = np.array(data[1])


    ###############
    #start analysis
    ###############
    #fit a lambda function f(x) = a x**b exp(-c x**d)
    #################################################
    
    #fit fct
    def gammaDist_fct(x,params):
        a, b, c, d = params
        shape = d 
        scale = c
        x = x -b
        y = np.zeros(x.shape)
        index = np.where( x<= 0)
        y[index] = 0
        index = np.where( x> 0)
        y[index] = 10**a * (x[index]**(shape-1)*(np.exp(-x[index]/scale) /(sps.gamma(shape)*scale**shape)))
        return y
    
    #fit fct
    def gaussian_fct(x,params):
        y = np.zeros(x.shape)
        a, b, c, d = params
        
        index = np.where(x<d)
        y[index] = c*(x[index]-d)+b
        index = np.where(y<0)
        y[index] = 0
        
        index = np.where(x>=d)
        y[index] = b * np.exp(-(x[index]-d)**2/a)
        
        return y

    #fit fct
    def lamda_fct(x,params):
        y = np.zeros(x.shape)
        for i,x_ in enumerate(x):
            a, b, c, d, f = params
            e = ambientT
            if x_ < f :
                y[i] = e
            else:
                y[i] =  e + a * (x_-f)**b * math.exp(-10**-c * (x_-f)**d)
        return y

    def wrap_fct(x,params,model='lambda'):
        if model == 'lambda':
            return lamda_fct(x,params)
        elif model == 'gammaDist':
            return gammaDist_fct(x,params)
        else:
            print 'bad def of model = ', model
            pdb.set_trace()

    #residual
    def residual(params):
        y_model = wrap_fct(data_x,params)
            
        #model error
        error_model = data_y-y_model
      
        '''
        #integral error
        #for the model
        dx_new = (data_x.max()-data_x.min())/500
        x_new = np.arange(data_x.min(),data_x.max()+dx_new,dx_new)
        y_model2 = lamda_fct(x_new,params)
        int_model = y_model2.sum()*dx_new

        #for the data 
        dx_data = data_x[1] - data_x[0]  # not sorted, all tc are stored sequentially
        nbre_tc = len(np.where(data_x == data_x.max())[0])
        int_data = data_y.sum()*dx_data/nbre_tc
        
        #dx_new = (data_x.max()-data_x.min())/200
        #x_new = np.arange(data_x.min(),data_x.max()+dx_new,dx_new)
        #int_data = 0.
        #for i_new, x_ in enumerate(x_new[:-1]):
        #    index = np.where( (data_x>=x_) & (data_x < x_new[i_new+1]) ) 
        #    int_data  += data_y[index].max() * dx_new
        #
        erro_int = int_data - int_model
        '''
        residual = np.sum(error_model**2) #+ erro_int**2
        print '{0:6.3f} {1:6.3f} {2:6.3f} {3:6.3f} -- residual = {4:}'.\
                  format(params[0],params[1],params[2],params[3], residual )
        sys.stdout.flush()
    
        return residual
   
    if False:
        #res  = [20000., 650., 10000., 190.]
        res = [  20.,    1.2,    1.7,            1,        170.        ]
        #res  = [4.4, 160., 12., 4.2]
            
        #residual(res)
        ax = plt.subplot(111)
        x_plot = np.arange(data_x.min(),data_x.max(),ros)
        ax.plot(x_plot,wrap_fct(x_plot,res),c='r')
        ax.scatter(data_x,data_y)
       
        plt.figure()
        plt.plot(x_plot, vegT_cooling_law(x_plot,305.558,1,flag='time'))
        temp = vegT_cooling_law(x_plot,305.558,1,flag='time')
        wavelength = np.zeros(temp.shape) + 3.9
        radiance = planck_radiance(wavelength,temp)
        temp_corr = planck_temperature(wavelength,radiance + wrap_fct(x_plot,res))
        plt.plot(x_plot, temp_corr )
        
        plt.show()
        pdb.set_trace()

        plt.close('all')
        sys.exit()

    #ranges_param = [(2,5), (150,200),(2.,20),(2,6)]
    #ranges_param = [(10.,20.), (0.9,1.1), (2,3), (0.95,1.05),(100.,200.)]
    ranges_param  = [(4.,5.), (150.,200.), (10.,15.), (4.,5.)]
    ranges_param = [ ( 10.,30),    (0.5, 1.5),    (1.,2.) , (0.5,1.5), (160.,200.)]
    if flag_opt_cooling:
        #call brute force
        res = scipy.optimize.brute( residual, ranges_param, Ns = 10 , finish=None)
        print res
        ax = plt.subplot(111)
        x_plot = np.arange(data_x.min(),data_x.max(),ros)
        ax.plot(x_plot,wrap_fct(x_plot,res),c='r')
        ax.scatter(data_x,data_y)
        #dump cooling law
        #################
        #as an image
        fig = plt.figure()
        x_plot = np.arange(data_x.min(),data_x.max(),ros)
        ax = plt.subplot(111)
        ax.plot(x_plot,wrap_fct(x_plot,res),c='r')
        ax.scatter(data_x,data_y)
        ax.set_xlabel('t (s)')
        ax.set_ylabel('Temperature (K)')
        fig.savefig(dir_out + 'coolingKrap_'+burn_name+'.png')
        plt.close(fig)
        #and text file
        f = open(dir_out + 'param_coolingKrap_'+burn_name+'.txt','w')
        line = ' if x>f: y = a * (x_-f)**b * math.exp(-10**(-c) * (x_-f)**d)'
        f.write(line + '\n')
        coeff_name = ['a', 'b', 'c', 'd','f']
        for i, coeff in enumerate(res):
            line = '{0:} = {1:6.3f}\n'.format(coeff_name[i],coeff)
            f.write(line)
        f.close()
    else:
        f = open(dir_out + 'param_coolingKrap_'+burn_name+'.txt','r')
        lines = f.readlines()
        f.close()
        a = float(lines[1].split('=')[1].replace('\n',''))
        b = float(lines[2].split('=')[1].replace('\n','')) 
        c = float(lines[3].split('=')[1].replace('\n','')) 
        d = float(lines[4].split('=')[1].replace('\n','')) 
        f = float(lines[5].split('=')[1].replace('\n',''))         
        res = [a,b,c,d,f]


    #get Temperature noise along the cooling law.
    ####################################

    dt = 5 
    time = np.arange(data_x.min(),data_x.max()+dt,dt)
    error_mean = np.zeros(time.shape)
    error_stdev = np.zeros(time.shape)
    for i_time, time_ in enumerate(time[:-1]):
       
        index = np.where( (data_x >= time_) & (data_x < time_+dt) )[0]
        error = wrap_fct(data_x[index],res) - data_y[index]

        error_mean[i_time]  = error.mean()/wrap_fct(data_x[index],res).mean()
        error_stdev[i_time] = error.std() /wrap_fct(data_x[index],res).mean()
            
        if abs(error_mean[i_time]) > .8:
            error_mean[i_time]  = -999
            error_stdev[i_time] = -999

    #########################
    # plot modeled data
    #########################
    x_plot = np.arange(data_x.min(),data_x.max(),ros)
    '''
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 14.
    mpl.rcParams['xtick.labelsize'] = 12.
    mpl.rcParams['ytick.labelsize'] = 12.
    mpl.rcParams['figure.subplot.left'] = .11
    mpl.rcParams['figure.subplot.right'] = .98
    mpl.rcParams['figure.subplot.top'] = .86
    mpl.rcParams['figure.subplot.bottom'] = .1
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.1
    '''
    fig = plt.figure()
    ax = plt.subplot(111)
    ax.plot(x_plot,wrap_fct(x_plot,res),c='r')
    ax.scatter(data_x,data_y)
    bx = ax.twinx()
    index = np.where(error_mean != -999)
    bx.plot(time[index],error_stdev[index],c='k',label='error')
    bx.plot(time[index],error_mean[index],c='k',linestyle='--',label='std error')
    handles, labels = bx.get_legend_handles_labels()
    leg = bx.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10},fancybox=True,)
    leg.get_frame().set_alpha(0.5)
    bx.set_ylim(-1,1)
    ax.set_xlabel('t (s)')
    ax.set_ylabel('Radiance (W/m^2/str)')
    bx.set_ylabel('relative error & stdev')
    fig.savefig(dir_out + 'coolingKrapModel_'+burn_name+'.png')
    plt.close(fig)

    #also plot Time series of T when coupled with cooling Veg 
    fig = plt.figure()
    x_plot = np.arange(0,400,ros)

    ax = plt.subplot(111)
    ax.plot(x_plot, vegT_cooling_law(x_plot,305.558,1,flag='time'),color='r',label='vegetation')
    temp = vegT_cooling_law(x_plot,305.558,1,flag='time')
    temp_corr = (temp**4 + wrap_fct(x_plot,res)**4)**(1./4)
    ax.plot(x_plot, temp_corr,color='k',label='vegetation + Residua Material')
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False,prop={'size':10},fancybox=True,)
    leg.get_frame().set_alpha(0.5)
    ax.set_xlabel('t(s)')
    ax.set_ylabel('T(K)')
    fig.savefig(dir_out + 'Modelled_T_timeSeries_'+burn_name+'.png')
    plt.close(fig)
    
######################################################################
if __name__ == "__main__":
######################################################################

    #burn_name = ['141','171','172','173','181','182','183','184','185','187','188']
    burn_name = ['172']
    ros       = 1 
    dir_out = './time/'
    ambientT = 0
    
    for name in burn_name:
        load_clean_fit_tc_mir(name , ros= 1 , dir_out='./Delta_MIR_TC/',flag_read_tc=False, flag_opt_cooling=False, flag_opt_noise=True)


