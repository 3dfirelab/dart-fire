import sys
import os
import glob
import numpy as np 
import matplotlib as mpl
#mpl.use('Agg')
import matplotlib.pyplot as plt
import importlib
import math 
import pdb
import pandas as pd 

import dart_tools
#import postprocessing_rt_output as pp

plt.switch_backend('Qt5Agg')


################################################
def get_lineofSigth_radiance(inputConfig, FireName, pixelrad, i_cam): 

    inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 
    dir_fireScene2d = inputConfig.params_model['output_dir'] + 'FromModels/'

    timeSeries = np.load(dir_fireScene2d+'timeSeries.npy')
    timeSeries = timeSeries.view(np.recarray)

    _ , bandspecs = dart_tools.spectral_bands_definition(inputConfig.params_DART['spectralbandConfigName'])
    suffix = ''
   
       
    DARTimageflag = '{:s}_'.format(inputConfig.params_DART['dart_config_bands']) \
                    if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''
    
    #select time
    if inputConfig.params_3DFS['time_analysis'][0] != 'all':
        idx_time = []
        dt = timeSeries.time[1]-timeSeries.time[0]
        for time_ in inputConfig.params_3DFS['time_analysis']: 
            idx_ = np.where(np.abs(timeSeries.time-time_)<dt/2) 
            if len(idx_[0])==1: 
                idx_time.append(idx_[0][0])
    else: 
        idx_time = np.where(timeSeries.time > 0 )

    radiance_wl = []
    wl = []
    radiance_wn = []
    wn = []
    radiance_all = []
    time_out = []

    for time_ff in timeSeries.time[idx_time]:
        
        run_name_original = '{:s}t_{:03d}_{:02d}_s'.format(DARTimageflag,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=int)[::-1]) + suffix
        run_name          = run_name_original.replace('{:s}t_'.format(DARTimageflag),FireName+'_')
  
        if os.path.isfile(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy'):
        
            #if time_ff >13.5 : continue
            time_out.append(time_ff)

            radiance_wl.append([])
            radiance_wn.append([])
            wl.append([])
            wn.append([])
            radiance_all.append([])
            
            cameraInfo = np.load(root_postproc + '/DART_maket/simulations/'+run_name_original+'/cameraInfo.npy')
            cameraInfo = cameraInfo.view(np.recarray)
       
            for idx_band in bandspecs.number: 
                #load radiance ortho
                flag_image_type = cameraInfo.type[i_cam] if ('insideScene' not in cameraInfo.type[i_cam]) else 'insideScene'
                va = cameraInfo.phi[i_cam] if ('insideScene' not in flag_image_type) else 180-cameraInfo.phi[i_cam]

                #try: 
                if True:
                    radiance_ = dart_tools.load_DART_output(inputConfig,root_postproc,FireName,time_ff,     \
                                                                       sensor='ITERX',product='Radiance',band='BAND{:d}'.format(bandspecs.number[idx_band]),\
                                                                       i_cam=i_cam+1,                              \
                                                                       vz=cameraInfo.theta[i_cam],        \
                                                                       va=va,          \
                                                                       flag_image_type = cameraInfo.type[i_cam])
                #except: 
                #    radiance_ = np.zeros_like(radiance_) # assume we are not on the first iteration


                wl[-1].append(bandspecs.meanLambda[idx_band])
                radiance_wl[-1].append(radiance_[pixelrad][0])

                wn[-1].append(1.e4/bandspecs.meanLambda[idx_band])
                radiance_wn[-1].append(radiance_[pixelrad][0] * bandspecs.meanLambda[idx_band]**2/ 1.e4 )

                radiance_all[-1].append(radiance_)


    wl = np.array(wl)
    radiance_wl = np.array(radiance_wl)
    wn = np.array(wn)
    radiance_wn = np.array(radiance_wn)

    return wl, radiance_wl, wn, radiance_wn, np.array(radiance_all), np.array(time_out)
    


###########################################
def load_plot_all_spectra(inputConfig, FireName):
    
    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'): 
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']
    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] 
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 

    DARTimageflag = '_{:s}'.format(inputConfig.params_DART['dart_config_bands']) if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''
    dir_out  = root_postproc + 'DART_image{:s}/Spectra/'.format(DARTimageflag)
    dart_tools.ensure_dir(dir_out)

    databasename = inputConfig.params_DART['OPdataBase'] #'fluid_Gas_4D_Erez_L010cm'

    wl = []; radiance_wl = []; wn = []; radiance_wn = []; xcamloc = []
    for icam in range(len(inputConfig.params_DART['image_info_type'])):

        dir_outcam = dir_out + 'camera{:03d}/'.format(icam)
        dart_tools.ensure_dir(dir_outcam)

        xcamloc_ = np.round(inputConfig.params_3DFS['Lx']//2 - inputConfig.params_DART['image_info_loc_x'][icam], 2)
        xcamloc.append(xcamloc_)
        camname = inputConfig.params_DART['image_info_conf_file'][icam][0] # assume one cam per type for spectra
       
        wl_, radiance_wl_, wn_, radiance_wn_ = np.load('{:s}/wlnradianceln_{:s}_{:s}.npy'.format(dir_outcam, FireName,databasename))
        wl.append(wl_)
        radiance_wl.append(radiance_wl_)
        wn.append(wn_)
        radiance_wn.append(radiance_wn_)

    #plot LWIR and MIR
    wl_lwir = np.array([7,13])
    wl_mir  = np.array([3.85,3.95])
    wn_lwir = np.sort(1.e4/wl_lwir)
    wn_mir  = np.sort(1.e4/wl_mir)

    #plot spectra
    mpl.rcdefaults()
    mpl.rcParams['font.size'] = 14.
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 13.
    mpl.rcParams['xtick.labelsize'] = 13.
    mpl.rcParams['ytick.labelsize'] = 13.
    mpl.rcParams['figure.subplot.left'] = .13
    mpl.rcParams['figure.subplot.right'] = .96
    mpl.rcParams['figure.subplot.top'] = .89
    mpl.rcParams['figure.subplot.bottom'] = 0.12
    mpl.rcParams['figure.subplot.hspace'] = 0.2
    mpl.rcParams['figure.subplot.wspace'] = 0.4

    fig = plt.figure(figsize=(10,7))
    gs=mpl.gridspec.GridSpec(8,1)
    
    dirin_absportion = '/home/paugam/DART_user_data/MySrc/CreateOpticalPropDataBase_new/AbsorptionLine_L1cm/Gas/'
    ax = fig.add_subplot(gs[0,:])
    df300 = pd.read_csv(dirin_absportion+'gt0300k_x0000000000x0000000000x10000000000.txt',delimiter='\t',header=None, skiprows=1) # co
    df1000 = pd.read_csv(dirin_absportion+'gt1000k_x0000000000x0000000000x10000000000.txt',delimiter='\t',header=None, skiprows=1) # co
    ax.plot(df300[1],df300[2], label='T=300K')
    ax.plot(df1000[1],df1000[2], label='T=1000K', linestyle='--')
    ax.legend(fontsize="12", bbox_to_anchor=(0.85, 0.95))
    ax.axvspan(wn_lwir[0], wn_lwir[1], alpha=0.2, color='k')
    ax.axvspan(wn_mir[0], wn_mir[1], alpha=0.2, color='k')
    ax.set_xlim(0,8000)    
    ax.set_xticklabels([])
    ax.text(0.98,0.5,'CO', rotation=90, ha='center', va='center', transform=ax.transAxes)
    
    bx = ax.twiny()
    bx.plot(df300[1],df300[2])
    bx.plot(df1000[1],df1000[2]) 
    ticks=np.array([1.5,2,3,4,5,7,10])
    bx.set_xticks((1.e4/ticks))
    bx.set_xticklabels(['{:.1f}'.format(x) for x in ticks])
    bx.set_xlim(0,8000)    
    bx.set_xlabel(r'wavelength ($\mu$m)')



    ax = fig.add_subplot(gs[1,:])
    df300 = pd.read_csv(dirin_absportion+'gt0300k_x0000000000x10000000000x0000000000.txt',delimiter='\t',header=None, skiprows=1) # co2
    df1000 = pd.read_csv(dirin_absportion+'gt1000k_x0000000000x10000000000x0000000000.txt',delimiter='\t',header=None, skiprows=1) # co2
    ax.plot(df300[1],df300[2])
    ax.plot(df1000[1],df1000[2], linestyle='--')
    ax.axvspan(wn_lwir[0], wn_lwir[1], alpha=0.2, color='k')
    ax.axvspan(wn_mir[0], wn_mir[1], alpha=0.2, color='k')
    ax.set_xlim(0,8000)    
    ax.set_xticklabels([])
    ax.text(0.98,0.5,r'CO$_2$', rotation=90, ha='center', va='center', transform=ax.transAxes)
    ax.xaxis.set_ticks_position('both')  # Set ticks to appear on both top and bottom
    ax.tick_params(axis='x', which='both', direction='out')  # Ensure ticks are shown outwards
    ax.text(-.09,0.5,r'absorption coefficient (m$^{-1}$)', rotation=90, ha='center', va='center', transform=ax.transAxes, )

    ax = fig.add_subplot(gs[2,:])
    df1000 = pd.read_csv(dirin_absportion+'gt0300k_x10000000000x0000000000x0000000000.txt',delimiter='\t',header=None, skiprows=1) # h2o
    df300 = pd.read_csv(dirin_absportion+'gt0300k_x10000000000x0000000000x0000000000.txt',delimiter='\t',header=None, skiprows=1) # h2o
    ax.axvspan(wn_lwir[0], wn_lwir[1], alpha=0.2, color='k')
    ax.axvspan(wn_mir[0], wn_mir[1], alpha=0.2, color='k')
    ax.plot(df300[1],df300[2])
    ax.plot(df1000[1],df1000[2], linestyle='--')
    ax.set_xlim(0,8000)
    ax.set_xticklabels([])
    ax.text(0.98,0.5,r'H$_2$O', rotation=90, ha='center', va='center', transform=ax.transAxes)
    ax.xaxis.set_ticks_position('both')  # Set ticks to appear on both top and bottom
    ax.tick_params(axis='x', which='both', direction='out')  # Ensure ticks are shown outwards
    
    ax = fig.add_subplot(gs[3:,:])
    ax.plot([-1,-1],[-1,-1],c='r',label='x=0.5m Bordbar')
    ax.plot([-1,-1],[-1,-1],c='b',label='x=3.0m Bordbar')
    ax.plot([-1,-1],[-1,-1],c='k',label='x=23.m Bordbar')
    
    #ax.legend()
    ax.set_xlim(0,8000)
    ax.set_ylim(0,14)
    ax.set_ylabel(r'radiance (W/m$^2$/str/cm$^{-1})$')
    ax.set_xlabel(r'wave number (cm$^{-1}$)')
  
    x0,x1 = 0,8000 #ax.get_xlim()
    y0,y1 = 0, 13.05  #ax.get_ylim()
    imbckgrd = plt.imread("../data_static/HadiBordbarRes/jqsrtFig10Bot-12_85-8000.png")
    ax.imshow(imbckgrd, extent=[x0, x1, y0, y1], aspect='auto')
    ax.plot( wn[0][0], radiance_wn[0].mean(axis=0), color='tab:cyan', label='x={:3.1f}m DART'.format(xcamloc[0]), alpha=0.9, linewidth=1.5)#,linewidth=2, marker='+') 
    if len(wn)>1:
        ax.plot( wn[1][0], radiance_wn[1].mean(axis=0), color='tab:pink', label='x={:3.1f}m DART'.format(xcamloc[1]), alpha=0.9, linewidth=1.5)#, linewidth=2, marker='+') 
    
    handles1, labels1 = ax.get_legend_handles_labels()
    #handles2, labels2 = bx.get_legend_handles_labels()
    ax.legend()#handles1+handles2,labels1+labels2) 
   
    ax.axvspan(wn_lwir[0], wn_lwir[1], alpha=0.2, color='k')
    ax.axvspan(wn_mir[0], wn_mir[1], alpha=0.2, color='k')
    ax.text(wn_lwir[0]-150,12, 'LWIR', rotation=90, ha='left', va='bottom', size=11)
    ax.text(wn_mir[0]-150,12, 'MWIR', rotation=90, ha='left', va='bottom', size=11)
    
    ax.xaxis.set_ticks_position('both')  # Set ticks to appear on both top and bottom
    ax.tick_params(axis='x', which='both', direction='out')  # Ensure ticks are shown outwards

    fig.savefig(('wnradiancen_{:s}_{:s}.png'.format(FireName,databasename)))
    plt.close(fig)
    
    return 



#########################################
def plot_spectra(inputConfig, FireName):

    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'): 
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']
    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] 
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 

    DARTimageflag = '_{:s}'.format(inputConfig.params_DART['dart_config_bands']) if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''
    dir_out  = root_postproc + 'DART_image{:s}/Spectra/'.format(DARTimageflag)
    dart_tools.ensure_dir(dir_out)

    databasename = inputConfig.params_DART['OPdataBase'] #'fluid_Gas_4D_Erez_L010cm'
    #databasename = 'fluid_Gas_4D_small_05cm_L001cm'
    #databasename = 'fluid_Gas_4D_L010cm'
    
    #pixel rad index 
    #pixelrad = ([47],[47])
    #pixelrad = ([2],[2])

    for icam in range(len(inputConfig.params_DART['image_info_type'])):

        dir_outcam = dir_out + 'camera{:03d}/'.format(icam)
        dart_tools.ensure_dir(dir_outcam)

        xcamloc = np.round(inputConfig.params_3DFS['Lx']//2 - inputConfig.params_DART['image_info_loc_x'][icam], 2)

        camname = inputConfig.params_DART['image_info_conf_file'][icam][0] # assume one cam per type for spectra
        pixelrad = ([inputConfig.params_DART[camname]['nx']//2] , [inputConfig.params_DART[camname]['ny']//2] )
        
        wl, radiance_wl, wn, radiance_wn, rad, time_ = get_lineofSigth_radiance(inputConfig, FireName, pixelrad, icam)
        
        np.save('{:s}/wlnradianceln_{:s}_{:s}'.format(dir_outcam, FireName,databasename),[ wl, radiance_wl, wn, radiance_wn,])
        np.save('{:s}/radianceAll_{:s}_{:s}'.format(dir_outcam, FireName,databasename), [rad] )
    
        #plot spectra
        mpl.rcdefaults()
        mpl.rcParams['font.size'] = 14.
        mpl.rcParams['axes.linewidth'] = 2
        mpl.rcParams['axes.labelsize'] = 18.
        mpl.rcParams['xtick.labelsize'] = 18.
        mpl.rcParams['ytick.labelsize'] = 18.
        mpl.rcParams['figure.subplot.left'] = .13
        mpl.rcParams['figure.subplot.right'] = .95
        mpl.rcParams['figure.subplot.top'] = .89
        mpl.rcParams['figure.subplot.bottom'] = 0.15
        mpl.rcParams['figure.subplot.hspace'] = 0.1
        mpl.rcParams['figure.subplot.wspace'] = 0.3

        fig = plt.figure()
        ax = plt.subplot(111)
        ax.plot([-1,-1],[-1,-1],c='r',label='x=0.5m Bordbar')
        ax.plot([-1,-1],[-1,-1],c='b',label='x=3.0m Bordbar')
        ax.plot([-1,-1],[-1,-1],c='k',label='x=23.m Bordbar')
        
        ax = plt.subplot(111)
        #[ax.scatter( wn[it], radiance_wn[it], s=10, c='tab:blue', alpha=.5) for it in range(wn.shape[0])]
        #for ii in range(wn.shape[0]):
        #    ax.annotate('{:02d}'.format(1000+50*ii), ( wn[ii], radiance_wn[ii]) ) 

        #spectra_exp = np.array([[801.6352689617604, 3.0184218926318724],   
        #[892.8672836108035, 3.430502942485534],
        #[944.1852918508903, 3.8447406161910873],
        #[1001.205301006542, 4.227956085257899],
        #[1075.3313129088895, 4.6176888242068],
        #[1138.0533229801065, 4.994387023391523],
        #[1186.4971518969003, 5.335777162355965]])
                
        #ax.plot(spectra_exp[:,0], spectra_exp[:,1], c='0.2', label='jqsrt exp')
        
        #ax.legend()
        ax.set_xlim(0,8000)
        ax.set_ylim(0,14)
        ax.set_ylabel('W/m2/str/cm-1')
        ax.set_xlabel('cm-1')
      
        #x0,x1 = 0,7000 #ax.get_xlim()
        #y0,y1 = 0, 12  #ax.get_ylim()
        #imbckgrd = plt.imread("../data_static/HadiBordbarRes/jqsrtFig5Top-12-7000.png")
        x0,x1 = 0,8000 #ax.get_xlim()
        y0,y1 = 0, 13.05  #ax.get_ylim()
        imbckgrd = plt.imread("../data_static/HadiBordbarRes/jqsrtFig10Bot-12_85-8000.png")
        ax.imshow(imbckgrd, extent=[x0, x1, y0, y1], aspect='auto')
        ax.plot( wn[0], radiance_wn.mean(axis=0), color='darkorange', label='x={:3.1f}m DART'.format(xcamloc), alpha=0.6, linewidth=4) 
        #ax.scatter( wn[0], radiance_wn.mean(axis=0), s=50, marker='+', facecolor='darkorange',edgecolor='darkorange', label='x=0.5m DART', alpha=0.4) 
        
        handles1, labels1 = ax.get_legend_handles_labels()
        #handles2, labels2 = bx.get_legend_handles_labels()
        ax.legend()#handles1+handles2,labels1+labels2) 
       
        #plot LWIR and MIR
        wl_lwir = np.array([7,13])
        wl_mir  = np.array([3.85,3.95])
        
        wn_lwir = np.sort(1.e4/wl_lwir)
        wn_mir  = np.sort(1.e4/wl_mir)

        ax.axvspan(wn_lwir[0], wn_lwir[1], alpha=0.2, color='k')
        ax.axvspan(wn_mir[0], wn_mir[1], alpha=0.2, color='k')

        fig.savefig(('{:s}//wnradiancen_{:s}_{:s}.png'.format(dir_outcam, FireName,databasename)))
        plt.close(fig)

    return 

################################
if __name__ == '__main__':
################################


    #FireName = 'fdsExample_multiproc'
    #pixelrad = ([20],[6])
  
    #case='kero'
    #case='circLChi'
    #case='circ05'
    FireName = 'fds_poolFire_kero_spectr_devc'
    #FireName = 'fds_poolFire_kero_spectr'
    
    inputConfig =importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()
    inputConfig.params_3DFS['Lx'] = 6

    plot_spectra(inputConfig, FireName)
    load_plot_all_spectra(inputConfig, FireName)
    
    
    '''
    if case=='circ05': 
        pixelrad = ([200],[68])
        
        FireName = 'fds_poolFire_circ05'
        wl1, radiance_wl1, wn1, radiance_wn1, rad1, time_ = get_lineofSigth_radiance(FireName, pixelrad)
        
        np.save('wlnradianceln_{:s}_{:s}'.format(case,databasename),[ wl1, radiance_wl1, wn1, radiance_wn1,])
        np.save('radianceAll_{:s}_{:s}'.format(case,databasename), [rad1] )
        
        #plot spectra
        fig = plt.figure()
        ax = plt.subplot(111)
        for it in range(wn1.shape[0]):
            if it == 0:
                ax.scatter(wn1[it], radiance_wn1[it],c='b', label='0.5 cm')
            else:
                ax.scatter(wn1[it], radiance_wn1[it],c='b')

        ax.legend()
        ax.set_xlim(0,4000)
        ax.set_ylim(-1,12)
        ax.set_ylabel('W/m2/str/cm-1')
        ax.set_xlabel('cm-1')
        fig.savefig(('./wnradiancen_{:s}_{:s}.png'.format(case,databasename)))
        #plt.show()
        plt.close(fig)
    

    if case=='circLChi': 
        pixelrad = ([100],[56])
        
        FireName = 'fds_poolFire_circ'
        wl1, radiance_wl1, wn1, radiance_wn1, rad1, time_ = get_lineofSigth_radiance(FireName, pixelrad)
        FireName = 'fds_poolFire_circLChi'
        wl2, radiance_wl2, wn2, radiance_wn2, rad2, time_ = get_lineofSigth_radiance(FireName, pixelrad)
        
        np.save('wlnradianceln_{:s}_{:s}'.format(case,databasename),[ wl1, radiance_wl1, wn1, radiance_wn1,wl2, radiance_wl2, wn2, radiance_wn2])
        np.save('radianceAll_{:s}_{:s}'.format(case,databasename), [rad1, rad2] )

        #plot radiance


        #plot spectra
        fig = plt.figure()
        ax = plt.subplot(111)
        for it in range(wn1.shape[0]):
            if it == 0:
                ax.scatter(wn1[it], radiance_wn1[it],c='b',s=20, label='ref',zorder=1)
                ax.scatter(wn2[it], radiance_wn2[it],c='orange',s=10, label='chir=0.27',zorder=2)
            else:
                ax.scatter(wn1[it], radiance_wn1[it],c='b',s=20, )
                ax.scatter(wn2[it], radiance_wn2[it],c='orange',s=10,) 

        ax.legend()
        ax.set_xlim(0,4000)
        ax.set_ylim(-1,12)

        ax.set_ylabel('W/m2/str/cm-1')
        ax.set_xlabel('cm-1')

        #fig.savefig(('./wnradiancen_{:s}_{:s}.png'.format(case,databasename)))
        plt.show()
        #plt.close(fig)
    '''
