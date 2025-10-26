import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas
import matplotlib.pyplot as plt
from scipy import interpolate, stats



#load devc data
################

filein = '/media/paugam/arpeich/FDS/Erez_Kerosene2/M2D175RF3_devc.csv'
#filein = '/media/paugam/arpeich/FDS/Erez_Kerosene2_oldFDS/M2D175RF3_devc.csv'
#filein = '/media/paugam/arpeich/FDS/Erez_Kerosene_Hadi/Erez_Kerosene_1_75m_RF_0_3_2stepSoot_devc.csv'

outdir ='/media/paugam/arpeich/FDS/Erez_Kerosene2/Postproc/3DFire_spectr_devc/' 

df = pandas.read_csv(filein, na_values=['**********'], header=[1], skiprows=0 )
#df = df.iloc[:2001]

keepkey = []
for key in list(df):
    if '0_4' in key: 
        if key.split('0_')[0] not in keepkey:
            keepkey.append(key.split('0_')[0])

xs = np.arange(-1.95,2.0,.1)
xs = np.append(xs,[2.0])
xs = np.append([-2.0],xs)
n = xs.shape[0]

nt = np.where((df['Time']>=10) & (df['Time']<=20))[0].shape[0]
item = ([0]*len(keepkey))
los = np.zeros( [nt,n] ,dtype=np.dtype([(tmp,float) for tmp in keepkey]))
los = los.view(np.recarray)
time = np.zeros(nt)

it=0
for ii, row in df.iterrows():
    if row['Time']<10: continue
     
    time[it] = row['Time']

    for key in keepkey:
        for ix, x in enumerate(xs):
            dfkey = '{:s}0_4.{:d}'.format(key,ix)
            if row[dfkey] != '**********':
                los[key][it,ix] = row[dfkey]

    it+=1

#set line with data extracted from bordar paper
################
df = pandas.read_csv('./KERO/Bordar_fv.csv', header=None) 
f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[-1]), bounds_error=False) 
fv_b = f(xs) 

df = pandas.read_csv('./KERO/Bordar_temp.csv', header=None) 
f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[-1]), bounds_error=False) 
temp_b = f(xs) 

df = pandas.read_csv('./KERO/Bordar_xCO.csv', header=None) 
f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[-1]), bounds_error=False) 
xCO_b = f(xs) 

df = pandas.read_csv('./KERO/Bordar_xCO2.csv', header=None) 
f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[-1]), bounds_error=False) 
xCO2_b = f(xs) 

df = pandas.read_csv('./KERO/Bordar_xH2O.csv', header=None) 
f = interpolate.interp1d(df[0],df[1], fill_value=(df[1].iloc[0], df[1].iloc[-1]), bounds_error=False) 
xH2O_b = f(xs) 


#plot
################
mpl.rcdefaults()
mpl.rcParams['font.size'] = 18.
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['axes.labelsize'] = 18.
mpl.rcParams['xtick.labelsize'] = 18.
mpl.rcParams['ytick.labelsize'] = 18.
mpl.rcParams['figure.subplot.left'] = .06
mpl.rcParams['figure.subplot.right'] = .995
mpl.rcParams['figure.subplot.top'] = .8
mpl.rcParams['figure.subplot.bottom'] = 0.07
mpl.rcParams['figure.subplot.hspace'] = 0.1
mpl.rcParams['figure.subplot.wspace'] = 0.38

fig = plt.figure(figsize=(22,5))

ax = plt.subplot(151)
temp = los['T']

'''
m1 = np.array([[xs]*temp.shape[0]][0]).flatten()
m2 = temp.flatten()

xmin = m1.min()
xmax = m1.max()
ymin = m2.min()
ymax = m2.max()

idx = np.where((m1>-.8)&(m1<.8))
m1 = m1[idx]
m2 = m2[idx]

X, Y = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]
positions = np.vstack([X.ravel(), Y.ravel()])
values = np.vstack([m1, m2])
kernel = stats.gaussian_kde(values)
Z = np.reshape(kernel(positions).T, X.shape)

ax.imshow(np.rot90(Z),  extent=[xmin, xmax, ymin, ymax], cmap=plt.cm.Greys)
ax.set_aspect((xmax-xmin)/(ymax-ymin))
'''
#for ii in range(temp.shape[0]):
#    ax.plot(xs, temp[ii], alpha=.002,c='b')

#ax.fill_between(xs, temp.mean(axis=0)-temp.std(axis=0), temp.mean(axis=0)+temp.std(axis=0), alpha=0.4)
ax.fill_between(xs, np.percentile(temp, 20, axis=0), np.percentile(temp, 80, axis=0), alpha=0.3, color='b')

ax.plot(xs, temp.mean(axis=0))
ax.plot(xs, temp_b, c='b', linestyle=':', linewidth=2)
ax.set_ylabel('T (C)')
ax.set_xlim(-1.1,1.1)
#ax.set_xlabel('x (m)')


ax = plt.subplot(152)
fv=los.ST
ax.plot(xs, fv.mean(axis=0), c='r')
ax.plot(xs, fv_b, c='r', linestyle=':', linewidth=2)
ax.set_ylabel('fv')
ax.set_xlim(-1.1,1.1)
#ax.set_xlabel('x (m)')
ax.fill_between(xs, np.percentile(fv, 20, axis=0), np.percentile(fv, 80, axis=0), alpha=0.3, color='r')
#try:
#    ax.fill_between(xs, fv.min(axis=0), fv.max(axis=0), color='r', alpha=0.4)
#except: 
#    pass

ax = plt.subplot(153)
xh2o_ref=los.WV
ax.plot(xs, xh2o_ref.mean(axis=0), c='k')
ax.plot(xs, xH2O_b, c='k', linestyle=':', linewidth=2)
ax.set_ylabel('xH2O')
ax.set_xlim(-1.1,1.1)
#ax.set_xlabel('x (m)')
ax.fill_between(xs, np.percentile(xh2o_ref, 20, axis=0), np.percentile(xh2o_ref, 80, axis=0), alpha=0.3, color='k')
#try: 
#    ax.fill_between(xs, xh2o_ref.min(axis=0), xh2o_ref.max(axis=0), color='k', alpha=0.4)
#except: 
#    pass

ax = plt.subplot(154)
xco_ref=los.CM
ax.plot(xs, xco_ref.mean(axis=0), c='g')
ax.plot(xs, xCO_b, c='g', linestyle=':', linewidth=2)
ax.set_ylabel('xCO')
ax.set_xlim(-1.1,1.1)
#ax.set_xlabel('x (m)')
ax.fill_between(xs, np.percentile(xco_ref, 20, axis=0), np.percentile(xco_ref, 80, axis=0), alpha=0.3, color='g')
#try:
#    ax.fill_between(xs, xco_ref.min(axis=0), xco_ref.max(axis=0), color='g', alpha=0.4)
#except: 
#    pass

ax = plt.subplot(155)
xco2_ref=los.CD
ax.plot(xs, xco2_ref.mean(axis=0), c='m')
ax.plot(xs, xCO2_b, c='m', linestyle=':', linewidth=2)
ax.set_ylabel('xCO2')
ax.set_xlabel('x (m)')
ax.fill_between(xs, np.percentile(xco2_ref, 20, axis=0), np.percentile(xco2_ref, 80, axis=0), alpha=0.3, color='m')
ax.set_xlim(-1.1,1.1)
#try:
#    ax.fill_between(xs, xco2_ref.min(axis=0), xco2_ref.max(axis=0), color='b', alpha=0.4)
#except: 
#    pass


fig.suptitle('profile along line of sight\nsolild:mean, filled:20-80 percentile, dashed=Bordbar et al (2020)',) 

fig.savefig(outdir+'lineData_devc.png')
plt.close(fig)
#plt.show()
