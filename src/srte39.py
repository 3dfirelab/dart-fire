import numpy as np
import pandas
from scipy import interpolate
import sys

sys.path.append('./tools/')
import spectralTools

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


#######################
def loadData(xs, time_in, filein):
    
    xlos, tlos, los = load_devcdata(filein, iicut=2001)
    ilost = np.abs(tlos-time_in).argmin()

    out = np.zeros(xs.shape[0], dtype=np.dtype([('Temp', float),('fv', float)]))
    out = out.view(np.recarray)

    f = interpolate.interp1d(xlos,los['T'][ilost], kind='nearest')
    out.Temp[:] = f(xs)[::-1]
    
    f = interpolate.interp1d(xlos,los.ST[ilost], kind='nearest')
    out.fv[:]   = f(xs)[::-1]

    return out
        
#######################
#def sigma_overfv_BH(wavelength): 
#        wavenumber = 1./(1.e-6*wavelength) #[m-1]
#        ns = 1.811  + 0.1263*np.log(wavelength) + 0.027*np.log(wavelength)**2   + 0.0417*np.log(wavelength)**3
#        ks = 0.5821 + 0.1213*np.log(wavelength) + 0.2309*np.log(wavelength)**2 - 0.01*np.log(wavelength)**3
#        alphanu = 36.*np.pi * ns * ks / ( (ns**2-ks**2+2)**2 + 4*np.pi * ns**2 *ks**2)
#        return alphanu * wavenumber
def sigma_overfv_BH(wavelength): 
    wavenumber = 1./(1.e-6*wavelength) #[m-1]
    #ns = 1.811  + 0.1263*np.log(wavelength) + 0.027*np.log(wavelength)**2   + 0.0417*np.log(wavelength)**3
    #ks = 0.5821 + 0.1213*np.log(wavelength) + 0.2309*np.log(wavelength)**2 - 0.01*np.log(wavelength)**3
    #alphanu = 36*math.pi * ns * ks / ( (ns**2-ks**2+2)**2 + 4*math.pi * ns**2 *ks**2)
    ns = 1.811  + 0.1263*np.log(wavelength) + 0.027 *np.log(wavelength)**2 + 0.0417*np.log(wavelength)**3
    ks = 0.5821 + 0.1213*np.log(wavelength) + 0.2309*np.log(wavelength)**2 + 0.01  *np.log(wavelength)**3
    #alphanu = 36*np.pi * ns * ks / ( (ns**2-ks**2+2)**2 + 4*np.pi * ns**2 *ks**2)
    alphanu = 36*np.pi * ns * ks / ( (ns**2-ks**2+2)**2 + 2 * ns**2 *ks**2)
    return alphanu * wavenumber


#######################
def losHadi(time, kappasoot = 'poitout', file_in='/media/paugam/arpeich/FDS/Erez_Kerosene_Hadi/Erez_Kerosene_1_75m_RF_0_3_2stepSoot_devc.csv'):
    
    nn = 400
    L = 4
    wl = 3.9e-6

    xs    = np.linspace(-L/2,L/2,nn)
    I     = np.zeros(nn)
    Ib    = np.zeros_like(I)
    kappa = np.zeros_like(I)

    out = loadData(xs, time, file_in)

    Ib    = spectralTools.planck_radiance(np.array(Ib.shape[0]*[3.9]),out.Temp) 
    if kappasoot == 'poitou': 
        sigma_overfv = 5.5 / wl
    if kappasoot == 'bordbar': 
        sigma_overfv = sigma_overfv_BH(wl*1.e6)

    kappa = sigma_overfv * out.fv 
    
    for ii in np.arange(xs.shape[0]-2,-1,-1):
        ds = np.abs(xs[ii]-xs[ii+1])
        if out.Temp[ii+1]>=300:
            I[ii] = I[ii+1] + ds * kappa[ii+1] * (Ib[ii+1]-I[ii+1])
        else: 
            I[ii] = I[ii+1]
    wn = 1.e4/(wl*1.e6)
    I_wn = I[0] * (wl*1.e6)**2 / 1.e4 
    
    return wn, I_wn

###########################
if __name__ == '__main__':
###########################

    print ( losHadi(19, 'poitou') )
    print ( losHadi(19, 'bordbar') )
        

