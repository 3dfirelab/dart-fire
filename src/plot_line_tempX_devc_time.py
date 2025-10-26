
import numpy as np 
import matplotlib.pyplot as plt
import pandas
import importlib 

from plot_line_rad import get_lineofSigth_radiance
import srte39


importlib.reload(srte39)

########################################
def load_devcdata(filein, iicut=None):
    #filein = '/media/paugam/arpeich/FDS/Erez_Kerosene_Hadi/Erez_Kerosene_1_75m_RF_0_3_2stepSoot_devc.csv'

    df = pandas.read_csv(filein, na_values=['**********'], header=[1], skiprows=0, )
    if iicut is not None:
        df = df.iloc[:iicut]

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

    #correct to time stamp
    time_c = np.copy(time)
    time_u = np.unique(time)
    for iu, time_u_ in enumerate(time_u):
        idx_ = np.where(time==time_u_)
        if iu < len(time_u)-1:
            incr = (time_u[iu+1]-time_u_)/len(idx_[0])
        #else keep the same incr for the last
        for ii in idx_[0]:
            time[ii]+= (ii-idx_[0][0])*incr
  
    los['T']+=273.14

    return xs, time, los
        

FireName = 'fds_poolFire_kero'
#pixelrad = ([47],[47])
pixelrad = ([2],[2])
wl, radiance_wl, wn, radiance_wn, rad, timerad = get_lineofSigth_radiance(FireName, pixelrad)

#select 3.9
idx = np.abs(wl[0]-3.9).argmin()
wn = wn[:,idx]
radiance_wn = radiance_wn[:,idx]

filein = '/media/paugam/arpeich/FDS/Erez_Kerosene_Hadi/Erez_Kerosene_1_75m_RF_0_3_2stepSoot_devc.csv'

srteIwn = []
for time_ in timerad:
    srteIwn.append(srte39.losHadi(time_, 'bordbar', file_in=filein)[1])
srteIwn = np.array(srteIwn)

xlos, tlos, los = load_devcdata(filein, iicut=2001)


#plot
fig=plt.figure(figsize=(9,9))
ax = plt.subplot(411)
ax.plot(timerad,radiance_wn, c='orange', label='dart')
ax.plot(timerad, np.array(radiance_wn.shape[0]*[radiance_wn.mean()]), c='orange', linestyle='--' )
ax.plot(timerad,srteIwn, c='green', label='srte39')
ax.plot(timerad, np.array(srteIwn.shape[0]*[srteIwn.mean()]), c='green', linestyle=':' )
ax.legend()
ax.set_ylabel('I [W/(m2 sr cm-1)]')

ax = plt.subplot(412)
ax.plot(tlos, los['T'][:,20],label='T center')
ax.plot(tlos, los['T'].max(axis=1), linestyle=':', label='T max', c='tab:blue')
ax.set_ylabel('T [K]')
[ax.axvline(x=time_, c='k', linestyle=':', alpha=.5) for time_ in timerad]
ax.legend()

ax = plt.subplot(413)
ax.plot(tlos, los['ST'][:,20],c='r')
ax.set_ylabel('fv')
[ax.axvline(x=time_, c='k', linestyle=':', alpha=.5) for time_ in timerad]

ax = plt.subplot(414)
ax.plot(tlos, los['CD'][:,20],label='CO2',c='b' )
ax.plot(tlos, los['CM'][:,20],label='CO', c='g')
ax.plot(tlos, los['WV'][:,20],label='H2O',c='k')
ax.legend()
ax.set_ylabel('x')
[ax.axvline(x=time_, c='k', linestyle=':', alpha=.5) for time_ in timerad]

#fig.savefig('hadi_dartSootGas.png')
#plt.close(fig)
plt.show()
