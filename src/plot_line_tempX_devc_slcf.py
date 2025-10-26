import numpy as np 
import matplotlib.pyplot as plt
import pandas
import matplotlib.pyplot as plt
from scipy import interpolate



# input
################

inputFileDEVC = '/media/paugam/arpeich/FDS/Erez_Kerosene2/M2D175RF3_devc.csv'
inputDirSLCF  = '/media/paugam/arpeich/FDS/Erez_Kerosene2/Postproc/3DFire_spectr/' 


#DEVC
################
df = pandas.read_csv(inputFileDEVC, na_values=['**********'], header=[1], skiprows=0 )

keepkey = []
for key in list(df):
    if '0_4' in key: 
        if key.split('0_')[0] not in keepkey:
            keepkey.append(key.split('0_')[0])

devc_xs = np.arange(-1.95,2.0,.1)
devc_xs = np.append(devc_xs,[2.0])
devc_xs = np.append([-2.0],devc_xs)
n = devc_xs.shape[0]

nt = np.where((df['Time']>=10) & (df['Time']<=20))[0].shape[0]
item = ([0]*len(keepkey))
devc_los = np.zeros( [nt,n] ,dtype=np.dtype([(tmp,float) for tmp in keepkey]))
devc_los = devc_los.view(np.recarray)
devc_time = np.zeros(nt)

it=0
for ii, row in df.iterrows():
    if row['Time']<10: continue
     
    devc_time[it] = row['Time']

    for key in keepkey:
        for ix, x in enumerate(devc_xs):
            dfkey = '{:s}0_4.{:d}'.format(key,ix)
            if row[dfkey] != '**********':
                devc_los[key][it,ix] = row[dfkey]

    it+=1



#SLCF
################
try:
    slcf_xh2o, slcf_xco2, slcf_xco, slcf_temp, slcf_fv = np.load(inputDirSLCF+'lineData.npy')
    slcf_xs = np.load(inputDirSLCF+'lineXS.npy')
    slcf_time = np.load(inputDirSLCF+'lineTime.npy')
except: 
    print('run plot_line_tempX.py if file missing')



#plot
################

for idx_slcf, time_ in enumerate(slcf_time):

    fig = plt.figure(figsize=(15,6))
    idx_devc = np.abs(devc_time-time_).argmin()
    
    print(devc_time[idx_devc]-time_)

    ax = plt.subplot(231)
    temp = devc_los['T'] + 273.14
    ax.plot(devc_xs, temp[idx_devc])
    ax.plot(slcf_xs, slcf_temp[idx_slcf], c='b', linestyle=':')
    ax.set_ylabel('T(C)')
    ax.set_title('solid=devc, dashed=slcf')

    ax = plt.subplot(232)
    fv=devc_los.ST
    ax.plot(devc_xs, fv[idx_devc], c='r')
    ax.plot(slcf_xs, slcf_fv[idx_slcf], c='r', linestyle=':')
    ax.set_ylabel('fv')

    ax = plt.subplot(233)
    xh2o=devc_los.WV
    ax.plot(devc_xs, xh2o[idx_devc], c='k')
    ax.plot(slcf_xs, slcf_xh2o[idx_slcf], c='k', linestyle=':')
    ax.set_ylabel('xH2O')

    ax = plt.subplot(234)
    xco=devc_los.CM
    ax.plot(devc_xs, xco[idx_devc], c='g')
    ax.plot(slcf_xs, slcf_xco[idx_slcf], c='g', linestyle=':')
    ax.set_ylabel('xCO')

    ax = plt.subplot(235)
    xco2=devc_los.CD
    ax.plot(devc_xs, xco2[idx_devc], c='b')
    ax.plot(slcf_xs, slcf_xco2[idx_slcf], c='b', linestyle=':')
    ax.set_ylabel('xCO2')

    plt.savefig('./lineData_devcSlcf/time{:03d}.png'.format(int(time_)))
    plt.close(fig)
    #plt.show()
