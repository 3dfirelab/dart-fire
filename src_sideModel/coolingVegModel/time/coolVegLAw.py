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

######################################################
def load_clean_fit_tc(burn_name , ros= 1 , dir_out='./time/',flag_read_tc=True, flag_opt_cooling=True, flag_opt_noise=True):
        
    #flag_read_tc     = True
    #flag_opt_cooling = True
    #flag_opt_noise   = True  
    
    if burn_name == '172':
        weird_tc_2_remove = ['tc2','tc6','tc3','tc9','tc4']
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
    path_data = '/home/paugam/2013_rose/'+burn_name[0:2]+'_june_2013/RUN'+burn_name[2]+'/'
    ensure_dir(dir_out)



    ############
    # read data   
    ############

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

        #clean the data
        ###############
        print 'bad field:'
        bad_field = []
        for field in tcFuel.dtype.names:
            if field == 'time' : continue
            if tcFuel[field].min() < 0 : 
                tcFuel[field] = -999
                print field
                bad_field.append(field)
            if tcFuel[field].max() > 1500 : 
                tcFuel[field] = -999
                print field
                bad_field.append(field)

            if np.isnan(tcFuel[field].min()):
                tcFuel[field] = -999
                print field
                bad_field.append(field)

        #plot
        #####
        if True:
            ax = plt.subplot()
            for field in tcFuel.dtype.names:
                if field == 'time' : continue
                ax.plot(tcFuel.time,tcFuel[field],label=field)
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
                ax.plot(tcFuel.time,tcFuel[field],label=field)
            legend = ax.legend(loc='right', shadow=False)
            plt.show()

        #set all tc so that they pick at the same time
        ##############################################
        time_ref_centred = ros*np.arange(0.,600.,.5)
        nbre_line = time_ref_centred.shape[0]
        nbre_tc = len(field_ok)
        tcFuel_centred = np.zeros([nbre_line,nbre_tc])

        time_peak = 150*ros
        for i_tc,field in enumerate(field_ok):
            index   = tcFuel[field].argmax()
            timeMax = tcFuel.time[index]
            time_shift = timeMax - time_peak

            tcFuel_centred[:,i_tc] = np.interp(time_ref_centred,tcFuel.time-time_shift,tcFuel[field])

        #replot
        ######
        my_cmap = cm.get_cmap('jet')
        norm = mpl.colors.Normalize(1,len(field_ok))
        ax = plt.subplot()
        for i_tc, field in enumerate(field_ok):
            ax.scatter(time_ref_centred,tcFuel_centred[:,i_tc],label=field,color=my_cmap(norm(i_tc+1)))
        legend = ax.legend(loc='right', shadow=False)
        plt.show()


        #save data
        x = []
        y = []
        for i_tc, field in enumerate(field_ok):
            for i_time in range(nbre_line):
                x.append(time_ref_centred[i_time])
                y.append(tcFuel_centred[i_time,i_tc])

        data_x = np.array(x)
        data_y = np.array(y)
        
        #sorted_index = np.argsort(data_x)
        #data_x = [data_x[i] for i in sorted_index]
        #data_y = [data_y[i] for i in sorted_index]

        data = [data_x,data_y]

        np.save(dir_out + 'data2Fit_'+burn_name,data)

        sys.exit()
    else: 
        data = np.load(dir_out + 'data2Fit_'+burn_name+'.npy')
        data_x = np.array(data[0])
        data_y = np.array(data[1])

   
    ###############
    #start analysis
    ###############
    #fit a lambda function f(x) = a x**b exp(-c x**d)
    #################################################
    
    #fit fct
    def lamda_fct(x,params):
        y = np.zeros(x.shape)
        for i,x_ in enumerate(x):
            a, b, c, d, f = params
            e = ambientT
            if x_ < f : 
                y[i] = e
            else:
                y[i] =  e + a/ros**b * (x_-f)**b * math.exp(-c/ros**d * (x_-f)**d)
        return y

    #residual
    def residual(params):
        y_model = lamda_fct(data_x,params)
        if y_model.max() < 900:
            residual = 1.e12
        else:
            #model error
            error_model = data_y-y_model
            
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

            index_residual = np.where(data_x> params[-1])
            
            residual = np.sum(error_model[index_residual]**2) + erro_int**2

            print '{0:6.3f} {1:6.3f} {2:6.3f} {3:6.3f} {4:6.3f} -- residual = {5:} {6:} {7:}'.\
                  format(params[0],params[1],params[2],params[3],params[4], residual,np.sum(error_model[index_residual]**2),erro_int**2)
            sys.stdout.flush()
        
        return residual
    
    #set up param for the fit
    ranges_param = [(30.,100.), (1.,3.), (1.e-2,1.e0),(1.,3.),(ros*100.,ros*200.)]
    index = np.where(data_x<20*ros)
    ambientT = data_y[index].mean()
   
    if flag_opt_cooling:
        #call brute force
        res = scipy.optimize.brute( residual, ranges_param, Ns = 5)

        #dump cooling law
        #################
        #as an image
        fig = plt.figure()
        x_plot = np.arange(data_x.min(),data_x.max(),ros)
        ax = plt.subplot(111)
        ax.plot(x_plot,lamda_fct(x_plot,res),c='r')
        ax.scatter(data_x,data_y)
        if dir_out == './time/' : ax.set_xlabel('t (s)')
        if dir_out == './distance/' : ax.set_xlabel('x (m)')
        ax.set_ylabel('T (K)')
        fig.savefig(dir_out + 'coolingVeg_'+burn_name+'.png')
        plt.close(fig)
        #and text file
        f = open(dir_out + 'param_coolingVeg_'+burn_name+'.txt','w')
        line = 'y= e + a/ros**b * (x-f)**b * math.exp(-c/ros**d * (x-f)**d)'
        f.write(line + '\n')
        coeff_name = ['a', 'b', 'c', 'd', 'f']
        for i, coeff in enumerate(res):
            line = '{0:} = {1:6.3f}\n'.format(coeff_name[i],coeff)
            f.write(line)
        line = '{0:} = {1:6.3f}\n'.format('e',ambientT) # ambient T 
        f.write(line)
        line = '{0:} = {1:6.3f}\n'.format('ros',ros) # ambient T 
        f.write(line)
        f.close()
    else:
        f = open(dir_out + 'param_coolingVeg_'+burn_name+'.txt','r')
        lines = f.readlines()
        f.close()
        a = float(lines[1].split('=')[1].replace('\n',''))
        b = float(lines[2].split('=')[1].replace('\n','')) 
        c = float(lines[3].split('=')[1].replace('\n','')) 
        d = float(lines[4].split('=')[1].replace('\n','')) 
        f = float(lines[5].split('=')[1].replace('\n','')) 
        e = float(lines[6].split('=')[1].replace('\n','')) 
        res = [a,b,c,d,f]
        ambienT = e

    #get Temperature noise along the cooling law.
    ####################################

    dt = 10*ros 
    time = np.arange(data_x.min(),data_x.max()+dt,dt)
    error_mean = np.zeros(time.shape)
    error_stdev = np.zeros(time.shape)
    for i_time, time_ in enumerate(time[:-1]):
       
        index = np.where( (data_x >= time_) & (data_x < time_+dt) )[0]
        error = lamda_fct(data_x[index],res) - data_y[index]

        error_mean[i_time]  = error.mean()/lamda_fct(data_x[index],res).mean()
        error_stdev[i_time] = error.std() /lamda_fct(data_x[index],res).mean()

    #mean error is <~ 10%, so we are happy
    #remove point in the sted err which are induce by the sharp peack and fit a fct for the noise

    index = np.where(error_stdev < .20)
    time_noise = time[index]
    t_noise = error_stdev[index]

    #fit fct
    def gaussian_fct_noise(x,params):
        a, b, c, d = params
        y =  10**d + a * np.exp(-10**c /ros**2 * (x-b)**2)
        return y
    #residual
    def residual_noise(params):
        y_model = gaussian_fct_noise(data_xx,params)
        index = y_model.argmax()
        error = (data_yy-y_model)
        residual = np.sum(error**2) + 15*error[index]**2
        print '{0:6.3f} {1:6.3f} {2:7.5f} {3:7.5f} -- residual = {4:}  {5:}'.format(params[0],params[1],params[2],params[3], residual,error.max())
        sys.stdout.flush()
        return residual

    #set up param for the fit
    data_yy = t_noise
    data_xx = time_noise
    ranges_param = [(.14,.2), (150*ros,350*ros), (-3,1), (-5,-2)]

    if flag_opt_noise:
        #call brute force
        res_noise = scipy.optimize.brute( residual_noise, ranges_param, Ns = 10)
        
        #dump noise law
        #################
        #as an image
        fig = plt.figure()
        ax = plt.subplot(111)
        ax.scatter(time_noise,t_noise)
        x_plot = np.arange(time_noise.min(),time_noise.max(),ros)
        ax.plot(x_plot,gaussian_fct_noise(x_plot,res_noise))
        if dir_out == './time/' : ax.set_xlabel('t (s)')
        if dir_out == './distance/' : ax.set_xlabel('x (m)')
        ax.set_ylabel('noise T (-)')
        fig.savefig(dir_out + 'noiseTVeg_'+burn_name+'.png')
        plt.close(fig)
        #and text file
        f = open(dir_out + 'param_noiseTVeg_'+burn_name+'.txt','w')
        line = '10**d + a * np.exp(-10**c/ros**2 * (x-b)**2)'
        f.write(line + '\n')
        coeff_name = ['a', 'b', 'c', 'd']
        for i, coeff in enumerate(res_noise):
            line = '{0:} = {1:6.3f}\n'.format(coeff_name[i],coeff)
            f.write(line)
        line = '{0:} = {1:6.3f}\n'.format('ros',ros)
        f.write(line)
        f.close()
   
    else:
        f = open(dir_out + 'param_noiseTVeg_'+burn_name+'.txt','r')
        lines = f.readlines()
        f.close()
        a = float(lines[1].split('=')[1].replace('\n',''))
        b = float(lines[2].split('=')[1].replace('\n','')) 
        c = float(lines[3].split('=')[1].replace('\n','')) 
        d = float(lines[4].split('=')[1].replace('\n','')) 
        res_noise = [a,b,c,d]

    #########################
    # plot modeled data
    #########################
    
    x = np.arange(-200*ros,800*ros,.5*ros)
    data_model_x = []
    data_model_y = []

    nbre_tc = 8
    for i_tc in range(nbre_tc):
        for i_pt in range(x.shape[0]):
            x_ = np.array([x[i_pt]])
            Tc_ = lamda_fct(x_,res) *  ( 1+  gaussian_fct_noise(x_,res_noise) * (random.random()* 2 - 1) )
            data_model_x.append(x_)
            data_model_y.append(Tc_)

    fig = plt.figure()
    ax = plt.subplot()
    ax.scatter(data_model_x,data_model_y)
    ax.plot(x,lamda_fct(x,res),c='r')
    ax.set_title('modelled data')
    if dir_out == './time/' : ax.set_xlabel('t (s)')
    if dir_out == './distance/' : ax.set_xlabel('x (m)')
    ax.set_ylabel('T(K)')
    fig.savefig(dir_out + 'coolingVegModel_'+burn_name+'.png')
    plt.close(fig)


######################################################################
if __name__ == "__main__":
######################################################################

    #burn_name = ['141','171','172','173','181','182','183','184','185','187','188']
    burn_name = ['172']
    ros       = 1 
    dir_out = './time/'
    
    for name in burn_name:
        load_clean_fit_tc(name , ros= 1 , dir_out='./time/',flag_read_tc=True, flag_opt_cooling=True, flag_opt_noise=True)


