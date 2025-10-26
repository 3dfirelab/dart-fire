import numpy as np
import random 
import matplotlib.pyplot as plt
import math 
from scipy import stats

#############################################################
def load_fuel_consumption():

    '''
    data from josh reported in the ATBD
    '''
    nbre_Fire = 11 # for now
    item = ('name',0.,0.)
    out = np.array([item]*nbre_Fire,dtype=np.dtype([('name','S3'),('fc',float),('fc_err',float)]))
    out = out.view(np.recarray)
    
    name   = ['141','171','172','173','181','182','183','184','185','187','188']
    fc     = [0.767,0.518,1.111,1.143,0.799,1.155,1.248,0.817,0.770,0.582,1.270]
    fc_err = [0.049,0.031,0.018,.085,0.030,0.102,0.022,0.027,0.056,0.033,0.027]
    
    for i in range(nbre_Fire):
        out.name[i]   = name[i]
        out.fc[i]     = fc[i]
        out.fc_err[i] = fc_err[i]

    return out


#############################################################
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

def gaussian_fct_noise(x,params):
    a, b, c, d = params
    y =  10**d + a * np.exp(-10**c /ros**2 * (x-b)**2)
    return y


#############################################################
if __name__ == "__main__":
######################################################################

    burn_name = ['141','171','172','173','181','182','183','184','185','187','188']
    ros       = 1 
    dir_out = './time/'
    
    #load fuel data
    data_fuel = load_fuel_consumption()

    fre_m2 = [] # MJ/m2
    fc     = [] # fuel consumption kg/m2
    fc_err = [] # fuel consumption error kg/m2

    for i_fire, name in enumerate(burn_name):
        
        #load fit for cooling 
        f = open(dir_out + 'param_coolingVeg_'+name+'.txt','r')
        lines = f.readlines()
        f.close()
        a = float(lines[1].split('=')[1].replace('\n',''))
        b = float(lines[2].split('=')[1].replace('\n','')) 
        c = float(lines[3].split('=')[1].replace('\n','')) 
        d = float(lines[4].split('=')[1].replace('\n','')) 
        f = float(lines[5].split('=')[1].replace('\n','')) 
        e = float(lines[6].split('=')[1].replace('\n','')) 
        res = [a,b,c,d,f]
        ambientT = e

        # load fit for cooling noise
        f = open(dir_out + 'param_noiseTVeg_'+name+'.txt','r')
        lines = f.readlines()
        f.close()
        a = float(lines[1].split('=')[1].replace('\n',''))
        b = float(lines[2].split('=')[1].replace('\n','')) 
        c = float(lines[3].split('=')[1].replace('\n','')) 
        d = float(lines[4].split('=')[1].replace('\n','')) 
        res_noise = [a,b,c,d]

        #compute fre from model Temperature evolution
        time = np.arange(-200*ros,800*ros,.5*ros)
        sigma = 5.6e-8

        #compute fre for nbre_tc tc and get the mean
        nbre_tc = 1000
        fre_m2_all_tc = np.zeros(nbre_tc)
        for i in range(nbre_tc):
            Tc = lamda_fct(time,res) *  ( 1+  gaussian_fct_noise(time,res_noise) * (random.random()* 2 - 1) )
        
            frp = sigma * (Tc**4 - ambientT**4) * 1.e-6
            dt = time[1]-time[0]
            fre_m2_all_tc[i] = frp.sum() * dt
        
        fre_m2.append(fre_m2_all_tc.sum()/nbre_tc)

        #get fuel consumption
        index = np.where(data_fuel.name == name )
        fc.append(data_fuel.fc[index][0])
        fc_err.append(data_fuel.fc_err[index][0])
    fre_m2 = np.array(fre_m2)
    fc     = np.array(fc)
    
    #linear of the relationship fre_m2, fc
    slope, intercept, r_value, p_value, std_err = stats.linregress(fre_m2,fc)

    fig = plt.figure()
    ax = plt.subplot(111)
    ax.scatter(fre_m2,fc)
    x = np.arange(fre_m2.min(),fre_m2.max()+.5,.5)
    ax.plot(x,slope*x+intercept)
    ax.text(1.1,1.45,'y = {0:4.2f} x + {1:4.2} \n r2 = {2:4.2f}'.format(slope,intercept,r_value))
    for i, name in enumerate(burn_name):
        ax.text(fre_m2[i],fc[i],name)
    ax.set_xlabel('FRE (MJ/m2)')
    ax.set_ylabel('FC (kg/m2)')
    fig.savefig('./rose_tcFRE_vs_fc.png')
    plt.close(fig)



