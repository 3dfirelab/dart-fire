from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
import numpy as np
import sys
import os
import glob
import pdb 
import matplotlib as mpl 
import matplotlib.pyplot as plt 
import math
import multiprocessing
from mpl_toolkits.axes_grid1 import make_axes_locatable
import pickle 
from netCDF4 import Dataset
import numpy.lib.recfunctions as rfn
import pandas
import scipy

#homebrewed
sys.path.append('../../process_FDS/')
sys.path.append('../../process_FDS/data_static/')
import processFDS
import processFDS_tools
import fireScene2D as fS2D

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)

#####################################################
def Y2X(Yco2, MMolco2,
        Yco,  MMolco,
        Yh2o, MMolh2o,
        MMolair):
    
    totMol = (Yh2o/MMolh2o+Yco2/MMolco2+Yco/MMolco+ (1-Yco2-Yco)/MMolair )  #h2o is not in the MMolair of dry air
    return np.where(totMol>0, Yco2/MMolco2 / totMol, 0 ), \
           np.where(totMol>0, Yco/MMolco   / totMol, 0 ), \
           np.where(totMol>0, Yh2o/MMolh2o / totMol, 0 )  #xco2,xco,xh2o 

#####################################################
def load_particle_intoScene(ngx ,ngy ,ngz, \
                            xg_l,yg_l,zg_b,\
                            xg_r,yg_r,zg_t):
    
    plotMask_3d = np.zeros([ngx,ngy,ngz],dtype=np.dtype([('id',int),('nbre',int),('temp_K',float),('mass_kg',float)])) 
    plotMask_3d = plotMask_3d.view(np.recarray)
    for i_part in range(processFDS.process_input_data.n_part):
        
        if i_part == 1 : break #MERDE because 2 part are in prt5 file to check
        
        part_info = processFDS.Process_Input_Data.qqparti()
        processFDS.Process_Input_Data.particule_info(i_part+1,part_info)
      
        ress = -1*int(np.format_float_scientific(abs(xg_l[0]-xg_r[0])).split('e')[1])

        mm = 0
        for ii in range(part_info.qqpa_part.shape[1]):
            mm+= 1
            #idx_c = np.abs(xg_l - part_info.qqpa_part[0,ii]).argmin() 
            #idy_c = np.abs(yg_l - part_info.qqpa_part[1,ii]).argmin() 
            #idz_c = np.abs(zg_b - part_info.qqpa_part[2,ii]).argmin() 
            idx_c = np.where( (xg_l <= np.round(part_info.qqpa_part[0,ii],ress)+10**(-1*(1+ress))) & (xg_r > np.round(part_info.qqpa_part[0,ii],ress)+10**(-1*(1+ress))) )[0]
            idy_c = np.where( (yg_l <= np.round(part_info.qqpa_part[1,ii],ress)+10**(-1*(1+ress))) & (yg_r > np.round(part_info.qqpa_part[1,ii],ress)+10**(-1*(1+ress))) )[0] 
            idz_c = np.where( (zg_b <= np.round(part_info.qqpa_part[2,ii],ress)+10**(-1*(1+ress))) & (zg_t > np.round(part_info.qqpa_part[2,ii],ress)+10**(-1*(1+ress))) )[0]
            #if (len(idx_c) != 1) | (len(idy_c) != 1) | (len(idz_c) != 1) : 
            #    pdb.set_trace()
            #idx_c = idx_c[0]
            #idy_c = idy_c[0]
            #idz_c = idz_c[0]

            if plotMask_3d.id[idx_c,idy_c,idz_c] != 0:
                plotMask_3d.nbre[idx_c,idy_c,idz_c]    += 1
                if plotMask_3d.id[idx_c,idy_c,idz_c]   != i_part + 1:
                    plotMask_3d.id[idx_c,idy_c,idz_c]   = 0
                plotMask_3d.temp_K[idx_c,idy_c,idz_c]  = 1./plotMask_3d.nbre[idx_c,idy_c,idz_c] *(part_info.qqpa_part[3,ii] + 273.15) +      \
                                                                  old_div((plotMask_3d.nbre[idx_c,idy_c,idz_c]-1),plotMask_3d.nbre[idx_c,idy_c,idz_c])\
                                                                                          * plotMask_3d.temp_K[idx_c,idy_c,idz_c]  # mean temperature K
                plotMask_3d.mass_kg[idx_c,idy_c,idz_c] += part_info.qqpa_part[4,ii]          # mass
            else:
                plotMask_3d.nbre[idx_c,idy_c,idz_c]    = 1
                plotMask_3d.id[idx_c,idy_c,idz_c]      = i_part + 1
                plotMask_3d.temp_K[idx_c,idy_c,idz_c]  = part_info.qqpa_part[3,ii] + 273.15  # temperature K
                plotMask_3d.mass_kg[idx_c,idy_c,idz_c] = part_info.qqpa_part[4,ii]           # mass
    
    return plotMask_3d


#####################################################
def extract_fireScene_from_FDS(inputConfig, Output_dir, flag_plot=False):

    from list_WFDS_variables import OUTPUT_QUANTITY as wfds_variables

    #test if data are here
    file_mesh = glob.glob(inputConfig.params_model['input_dir']+'*.xyz')
    if (len(file_mesh) == 0 ): # test if grid file is here
        print('missing data for test')
        print('stop here')
        sys.exit()

    #ensure dirs are available
    postproc_dir = inputConfig.params_model['output_dir']
    ensure_dir(postproc_dir)

    #input 
    if not os.path.isdir(postproc_dir+'inputFile/'):
        ensure_dir(postproc_dir+'inputFile/')
        data_in = glob.glob(inputConfig.params_model['input_dir']+'*')
        for file_ in data_in:
            try : 
                os.symlink(inputConfig.params_model['input_dir']+os.path.basename(file_),postproc_dir+'inputFile/'+os.path.basename(file_))
            except OSError:
                pdb.set_trace()
    #and output
    ensure_dir(postproc_dir+'outputFile/')
    ensure_dir(postproc_dir+'outputFile/FRP_fuelBed/')
    ensure_dir(postproc_dir+'outputFile/FRP_pict/')
    ensure_dir(postproc_dir+'outputFile/Netcdf/')

    #move to postproc dir
    path_here = os.getcwd() 
    os.chdir(postproc_dir)
    print('now in :', postproc_dir)


    # write init file from fds configuration file
    #----------------------------------------------
    processFDS_tools.write_inputFile('./', wfds_variables)

    # read Parameter of the simulation and init var
    #----------------------------------------------
    processFDS.Process_Input_Data.init()
    processFDS.Process_Input_Data.print_init() 

    #processFDS.global_var.flag_merde = True


    # load the time of sf file
    #-------------------------
    processFDS.Process_Input_Data.load_output_time()


    #  load the mass fuel log
    #------------------------
    processFDS.Process_Input_Data.load_mass_log() # load massFlog


    # open sf data file
    #------------------
    processFDS.Process_Input_Data.open_sf_file() # load LU_sf


    # open bndf file an
    #-------------------
    processFDS.Process_Input_Data.open_bndf_load_location() # load bndf_i1,bndf_i2,bndf_j1,bndf_j2,bndf_k1,bndf_k2, QQpatch, QQTg, LU_bf,npatch


    # open particle file
    #-------------------
    processFDS.Process_Input_Data.open_parti_allocate()


    # initialize rf device 
    #---------------------
    processFDS.Process_Input_Data.init_rf()


    # load all grids
    #---------------
    processFDS.Process_Input_Data.load_grids()


    # define the big Domain
    #----------------------
    processFDS.Process_Input_Data.create_domain()  # this will iniatlize xg,yg,zg, and allocate QQ, lambda, QQ_bndf with dimension ngx,ngy,ngz


    # remove the part of the fds domain use to balance the inflow 
    #----------------------
    processFDS.Process_Input_Data.remove_fds_domain_unbalanced_inflow()


    #init array
    #-----------------
    processFDS.Process_Input_Data.init_gridi_q()

    ngx = processFDS.process_input_data.ngx
    ngy = processFDS.process_input_data.ngy
    ngz = processFDS.process_input_data.ngz

    xg_c = .5*(processFDS.process_input_data.xg[:-1]+processFDS.process_input_data.xg[1:])
    yg_c = .5*(processFDS.process_input_data.yg[:-1]+processFDS.process_input_data.yg[1:])
    zg_c = .5*(processFDS.process_input_data.zg[:-1]+processFDS.process_input_data.zg[1:])
    
    xg_l = processFDS.process_input_data.xg[:-1]; xg_r = processFDS.process_input_data.xg[1:]
    yg_l = processFDS.process_input_data.yg[:-1]; yg_r = processFDS.process_input_data.yg[1:]
    zg_b = processFDS.process_input_data.zg[:-1]; zg_t = processFDS.process_input_data.zg[1:]
   
    Vcell = np.zeros([ngx,ngy,ngz])
    idx = np.where(Vcell == 0)
    for i,j,k in zip(idx[0],idx[1],idx[2]):
        Vcell[i,j,k] = (xg_r[i]-xg_l[i])*(yg_r[j]-yg_l[j])*(zg_t[k]-zg_b[k])
    
    #create array
    ff_flow_here = np.zeros([ngx,ngy],dtype=np.dtype([('ros',float),('normal_x',float),('normal_y',float),\
                                                              ('flameDepth',float),('fi',float),                  \
                                                              ('time',float),('xc',float),('yc',float)])) 
    ff_flow_here = ff_flow_here.view(np.recarray)
    ff_flow_here.yc, ff_flow_here.xc = np.meshgrid(yg_c,xg_c) 


    #time series, for now this is just to save time, as we canot estimate FRP and fire size from Model
    item = (0.,0.,0.)   
    nbre_time_iteration = len(np.where(processFDS.process_input_data.load_time_flag)[0])
    #if not processFDS.process_input_data.load_time_flag[0] : nbre_time_iteration += 1
    
    timeSeries = np.array([item]*(nbre_time_iteration),dtype=np.dtype([('time',float),('frp',float),('area',float)]))
    timeSeries = timeSeries.view(np.recarray)

    ncfuel = None
    if os.path.isfile(postproc_dir+'outputFile/Fuel/{:s}_fuels.nc'.format(inputConfig.params_2DFS['fire_name'])):
        ncfuel = Dataset(postproc_dir+'outputFile/Fuel/{:s}_fuels.nc'.format(inputConfig.params_2DFS['fire_name']))
    
    #save grid of the FDS scene
    grid_n, grid_e = np.meshgrid(yg_l, xg_l)
    np.savez(Output_dir +'FDSScene_mesh',grid_e=grid_e,grid_n=grid_n,zg_b=zg_b)
    dxy = grid_e[1,1]-grid_e[0,0] # assume homogeneous horizontal grid
    dz = zg_b[1] - zg_b[0]

    #load RTE corrective factor
    df_RTE_C_Factor = None
    file_RTE_C_Factor = glob.glob(postproc_dir+'../*devc.csv')[0]
    tmp = pandas.read_csv(file_RTE_C_Factor, header=1, sep=',')
    if 'C_RTE_Factor' in  tmp.keys(): 
        df_RTE_C_Factor = tmp
    
    #--------------
    #loop over time
    #--------------
    itime_saved = 0
    plotMask = None; arrivalTime = None
    mask_data = None 
    #pdb.set_trace()
    for itime in range(len(processFDS.process_input_data.timea)): # do not process last time step as we need i and i+1 iteration in the loop

        #print 'MERDE', itime, len(processFDS.process_input_data.timea)
        if ( not processFDS.process_input_data.load_time_flag[itime] ) : #& (plotMask is not None): 
            continue

        time_iteration = processFDS.process_input_data.timea[itime]

        flag_plt = 0

        if(processFDS.process_input_data.load_time_flag_plt[itime]) :
            flag_plt = 1
        print('load data at time = ', processFDS.process_input_data.timea[itime])

        # init array
        #----------
        processFDS.Process_Input_Data.init_qq()
        processFDS.Process_Input_Data.init_image()


        # load var and particule and interpolate
        #---------------------------------------
        processFDS.Process_Input_Data.load_qq_qqpa(itime+1)
        

        #extract plotMask if not define yet and define arrival time
        #----------------------------------------------------------
        plotMask_3d = load_particle_intoScene(ngx ,ngy ,ngz, \
                                              xg_l,yg_l,zg_b,\
                                              xg_r,yg_r,zg_t )

        if (plotMask is None):
            plotMask = np.array(plotMask_3d.id[:,:,0])
            idx_plotMask = np.where(plotMask!=0)
            plotMask[idx_plotMask] = 2

            #plt.imshow(np.ma.masked_where(plotMask!=2,plotMask_3d.id[:,:,0]).T,origin='lower',interpolation='nearest');plt.show()
            #pdb.set_trace()

            #init arrival time array
            arrivalTime = np.zeros_like(plotMask) - 999
        
        #interpolated
        if mask_data is None: 
            mask_data = np.where(processFDS.process_input_data.qq[:,:,:,3] != 0)
            #grid
            grid_x = .5*(processFDS.process_input_data.xg[1:]+processFDS.process_input_data.xg[:-1])
            grid_y = .5*(processFDS.process_input_data.yg[1:]+processFDS.process_input_data.yg[:-1])
            grid_z = .5*(processFDS.process_input_data.zg[1:]+processFDS.process_input_data.zg[:-1])
            
            points = np.column_stack((grid_x[mask_data[0]], grid_y[mask_data[1]], grid_z[mask_data[2]]))
            
            X, Y, Z = np.meshgrid(grid_x, grid_y, grid_z, indexing='ij')
        
        #print np.max(processFDS.process_input_data.qq[:,:,:,3])
        #print np.min(processFDS.process_input_data.qq[:,:,:,3])
        #pdb.set_trace()
        
        #interpolation in python
        for ivar in range(processFDS.process_input_data.nvar):
            print('interpolation 3d field:',end='')
            values = processFDS.process_input_data.qq[:,:,:,ivar][mask_data].flatten()
            print(f' {ivar}/{processFDS.process_input_data.nvar-1} ... ',end='\r')
            #mm = np.copy(processFDS.process_input_data.qq[:,:,:,ivar])
            processFDS.process_input_data.qq[:,:,:,ivar]= scipy.interpolate.griddata(points, values, (X, Y, Z), method='nearest')



        # load the radiative flux
        #-----------------------------
        processFDS.Process_Input_Data.load_rf(itime+1)


        # compute lambda2
        #-----------------------------
        #processFDS.Process_Input_Data.compute_lambda2()
        #there is a division by 0 at line 71 of tqlrat.f90. 


        # extrapolate T
        #-------------------
        processFDS.Process_Input_Data.extrapolate_temperature()


        # convert T to Kelvin
        #-------------------
        processFDS.Process_Input_Data.conv_temperature2kelvin()
        

        # load varaible name 
        #-------------------
        with open('variablesName.txt','r') as f:
            lines = f.readlines()
        vara_local = []
        [vara_local.append( line.split('--')[0].strip() ) for line in lines[1:]]
        vara_local = np.array(vara_local)

        if processFDS.global_var.flag_merde & processFDS.process_input_data.load_time_flag[itime]: 
            #print min max of var
            #--------------------
            for ivar in range(processFDS.process_input_data.nvar):
                #print('  '+''.join(processFDS.process_input_data.vara[:,ivar]))
                print('  '+vara_local[ivar])
                var_ = np.copy(processFDS.process_input_data.qq[:,:,:,ivar])
                print('    max = {:2.6e} at {:03d} {:03d} {:03d}'.format(var_.max(), *np.unravel_index(var_.argmax(), var_.shape)))
                print('    min = {:2.6e} at {:03d} {:03d} {:03d}'.format(var_.min(), *np.unravel_index(var_.argmin(), var_.shape)))


        #save time in python variable
        #-----------------------
        timeSeries.time[itime_saved] = time_iteration

        #extract firescene2D & atmScene from FDS
        #-----------------------
        #        like variable and save them. the idea would be to run the firescene3d 
        #        and compare result from the flame model to direct flame modeling of FDS
        #for now FireScene2D & atm_scene are not properly defined 
        FireScene2D = np.array(np.zeros(plotMask.shape),dtype=([('front',float),('normal_x',float),('normal_y',float),       \
                                                            ('ros',float),('fi',float),('plotMask',float),('frp',float), \
                                                            ('temp',float),('residenceTime',float),('flameDepth',float)]))
        FireScene2D = FireScene2D.view(np.recarray)

        ivar = np.where(vara_local=='TEMPERATURE')[0][0]
        idx = np.where( (processFDS.process_input_data.qq[:,:,:,ivar][:,:,1] > inputConfig.params_2DFS['T_arrivalTime']) & (arrivalTime == -999) & (plotMask==2))
        FireScene2D.front[idx] = 1
        #here need to compute ROS, normal_x, normal_y, fi, frp, residenceTime, flameDepth
        FireScene2D.plotMask   = plotMask
        ivar = np.where(vara_local=='TEMPERATURE')[0][0]
        FireScene2D.temp       = processFDS.process_input_data.qq[:,:,:,ivar][:,:,1]

        np.savez(Output_dir +'fireScene_' + inputConfig.params_2DFS['fire_name']                                                       \
                           + '_t_{:04d}_{:02d}.npz'.format( *np.array(math.modf(round(time_iteration,2))*np.array([100,1]),dtype=int)[::-1] ),\
                           time=time_iteration,fs2d=FireScene2D                                                                                )
        atmScene    = None
        np.savez(Output_dir +'atmScene_' + inputConfig.params_2DFS['fire_name']                                                        \
                           + '_t_{:04d}_{:02d}.npz'.format( *np.array(math.modf(round(time_iteration,2))*np.array([100,1]),dtype=int)[::-1]), \
                           time=time_iteration,atm=atmScene                                                                                   )

        #save fds model scene in npy format for use in DART. Use same format as firescene3d output
        #-----------------------
        Firescene = np.zeros([ngx,ngy,ngz],dtype=np.dtype( [ ('Temp',float) ,\
                                                             ('xCO2',float)  ,\
                                                             ('xCO',float)   ,\
                                                             ('hrrpuv',float),\
                                                             ('soot',float) ,\
                                                             ('xH2O',float),\
                                                             ('flag',int),   \
                                                             ('Temp_veg',float),\
                                                             ('Temp_grd',float),\
                                                             ('fv',float),\
                                                             ('kappa_veg',float),\
                                                             ('flag_veg',int),\
                                                             ('flag_aerosol',int),\
                                                             ('aerosol',float),\
                                                             ('fv_aerosol',float)] ) )
        Firescene = Firescene.view(np.recarray)
        #Firescene_fields = ['Temp','xCO2','xCO','fv','xH2O'] # field that need to be interpolated in the flame
        

        #gas
        R = 287. #J kg-1 K-1
        MMolh2o = 2*1 + 16     # g/mol
        MMolco2 = 12 + 2*16    # g/mol
        MMolco  = 12 + 16      # g/mol
        MMolair   = 28.96      # g/mol


        ivar = np.where(vara_local=='TEMPERATURE')[0][0]
        Firescene.Temp = processFDS.process_input_data.qq[:,:,:,ivar]
        
        ivar = np.where(vara_local=='HRRPUV')[0][0]
        Firescene.hrrpuv = processFDS.process_input_data.qq[:,:,:,ivar]
       
        if df_RTE_C_Factor is not None:
            #apply temperature correction from combustion source as in FDS RTE
            #ivar = np.where(vara_local=='INTEGRATED INTENSITY')[0][0]
            #RIntensity = processFDS.process_input_data.qq[:,:,:,ivar]
            
            #ivar = np.where(vara_local=='ABSORPTION COEFFICIENT')[0][0]
            #Kappa = processFDS.process_input_data.qq[:,:,:,ivar]
            chi_r = inputConfig.params_3DFS['Chi_r']
            #sigmaB = 5.67e-8 #W/m2/K4
            #dV = dxy**2*dz 
            
            idx_ = np.where(Firescene.hrrpuv>10./chi_r)
            if len(idx_[0])>0:
                #test_ = ((chi_r * HRRPUV[idx] + Kappa[idx]*RIntensity[idx]) * dV ).sum() / ( 1.e-3* 4* Kappa[idx] * sigmaB * Firescene.Temp[idx]**4 * dV).sum()
                #C_ = max( [ 1, test_ ] )
                #C  = min( [ 100, C_  ] )
                
                idxt_ = np.abs(np.array(df_RTE_C_Factor['Time']) - time_iteration).argmin()
                C = float( df_RTE_C_Factor['C_RTE_Factor'].loc[idxt_])
                #C = 3.354
                print ('   global corrective radiation ')
                print ('                     source term = {:.4f}'.format(C**(1./4)))
                tmp_ = np.copy(Firescene.Temp[idx_])
                Firescene.Temp[idx_] = (C**(1./4))*Firescene.Temp[idx_]
                print ('                     max temp correction = {:.2f}'.format( (Firescene.Temp[idx_]-tmp_).max() ))
                tmp_ = None
       
                #mask_ = np.zeros_like(Firescene.Temp)
                #mask_[idx_] = 1
                #plt.switch_backend('Qt5Agg')
                #plt.imshow(mask_[:,100,:].T, origin='lower')
                #plt.show()

        ivar = np.where(vara_local=='DENSITY')[0][0]
        density        =  processFDS.process_input_data.qq[:,:,:,ivar]
        ivar = np.where(vara_local=='PRESSURE')[0][0]
        pressure       = density * R * Firescene.Temp + processFDS.process_input_data.qq[:,:,:,ivar]  # MERDE check how to get ref pressure in FDS
       
        try: 
            ivar = np.where(vara_local=='VOLUME FRACTION CARBON DIOXIDE')[0][0]
            Firescene.xCO2  = processFDS.process_input_data.qq[:,:,:,ivar] 
            ivar = np.where(vara_local=='VOLUME FRACTION CARBON MONOXIDE')[0][0]
            Firescene.xCO   = processFDS.process_input_data.qq[:,:,:,ivar] 
            ivar = np.where(vara_local=='VOLUME FRACTION WATER VAPOR')[0][0]
            Firescene.xH2O  =  processFDS.process_input_data.qq[:,:,:,ivar] 
       
        except: 
            try: 
                ivar = np.where(vara_local=='MASS FRACTION CARBON DIOXIDE')[0][0]
                YCO2  = processFDS.process_input_data.qq[:,:,:,ivar] * density
                
            except IndexError:
                try:
                    ivar = np.where(vara_local=='carbon dioxide mass fraction')[0][0]
                    YCO2  = processFDS.process_input_data.qq[:,:,:,ivar] * density
                except:
                    print(' no CO2 found in the FDS output file')
                    Firescene.CO2  = 0. 
                
            try: 
                ivar = np.where(vara_local=='MASS FRACTION CARBON MONOXIDE')[0][0]
                YCO   = processFDS.process_input_data.qq[:,:,:,ivar] * density
            except IndexError:
                try:
                    ivar = np.where(vara_local=='carbon monoxide mass fraction')[0][0]
                    YCO   = processFDS.process_input_data.qq[:,:,:,ivar] * density
                except:
                    print(' no CO found in the FDS output file')
                    YCO   = 0.
                
            try: 
                ivar = np.where(vara_local=='MASS FRACTION WATER VAPOR')[0][0]
                YH2O  =  processFDS.process_input_data.qq[:,:,:,ivar] * density
            except IndexError:
                try:
                    ivar = np.where(vara_local=='WATER VAPOR')[0][0]
                    YH2O  =  processFDS.process_input_data.qq[:,:,:,ivar] * density
                except:
                    print(' no H2O found in the FDS output file')
                    YH2O= 0.
                
                #page 56 FDS technical reference version 5 rho_m = Y_m * air density
            
            #Firescene.CO2[:,:,0] = 0 # MERDE
            
            Firescene.xCO2, Firescene.xCO, Firescene.xH2O = Y2X(YCO2, MMolco2,
                                                                YCO,  MMolco,
                                                                YH2O, MMolh2o,
                                                                MMolair)
        
        print('xH2O min={:.2e}, max{:.2e}'.format(Firescene.xH2O.min(),Firescene.xH2O.max()))
        print('xCO2 min={:.2e}, max{:.2e}'.format(Firescene.xCO2.min(),Firescene.xCO2.max()))
        print('xCO  min={:.2e}, max{:.2e}'.format(Firescene.xCO.min(), Firescene.xCO.max()))
        
        if Firescene.xH2O.min() <0 : pdb.set_trace()

        #soot
        
        soot_density_threshold = 1.e-8 
        RHO_SOOT               = 1850.          # kg/m3
        try:
            ivar = np.where(vara_local=='DENSITY SOOT')[0][0]
        except:
            try: 
                ivar = np.where(vara_local=='soot density')[0][0]
            except:
                ivar = None
        if ivar is not None:
            idx = np.where(processFDS.process_input_data.qq[:,:,:,ivar] > soot_density_threshold)
            Firescene.flag[idx] = 1
            Firescene.soot      = processFDS.process_input_data.qq[:,:,:,ivar] # kg/m3
        
        try:
            ivar = np.where(vara_local=='AEROSOL VOLUME FRACTION SOOT')[0][0]
        except:
            try:
                ivar = np.where(vara_local=='SOOT VOLUME FRACTION')[0][0]
            except: 
                ivar = np.where(vara_local=='soot volume fraction')[0][0]

        Firescene.fv      = processFDS.process_input_data.qq[:,:,:,ivar] # mol/mol
        #Firescene.fv        = old_div(Firescene.soot,RHO_SOOT)

        #veg
        idx = np.where(plotMask_3d.id != 0 )
        Firescene.flag_veg[idx] = 1
        Firescene.Temp_veg      = plotMask_3d.temp_K
        Firescene.kappa_veg     = old_div(0.25 * inputConfig.params_veg['sv'][0] * (old_div(plotMask_3d.mass_kg,Vcell)), inputConfig.params_veg['D'][0])
        #aeorosol
        Firescene.flag_aerosol = 0
        Firescene.aerosol      = 0
        Firescene.fv_aerosol   = 0
        #ground temperature
        Firescene.Temp_grd[:,:,0] = processFDS.process_input_data.qq_bndf[:,:,0,0]
      
        '''
        if Firescene.Temp[:,:,1].max() > 100 : 
            plotMask_3d = load_particle_intoScene(ngx ,ngy ,ngz, \
                                                  xg_l,yg_l,zg_b,\
                                                  xg_r,yg_r,zg_t )

            #plt.imshow( (Firescene.Temp[:,:,0]-plotMask_3d.temp[:,:,0]).T,origin='lower',interpolation='nearest',extent=(xg_l.min(),xg_r.max(),yg_l.min(),yg_r.max()) )
            #plt.colorbar()
            #plt.imshow(np.ma.masked_where(plotMask_3d.temp[:,:,1]==0, plotMask_3d.temp[:,:,1]).T,origin='lower',interpolation='nearest',extent=(xg_l.min(),xg_r.max(),yg_l.min(),yg_r.max()) , cmap=mpl.cm.Greys,alpha=.5)
            #plt.show()
            #pdb.set_trace()

            ax.plot(yg_c,Firescene.Temp[20,:,0],c='k')
            ax.plot(yg_c,plotMask_3d.temp[20,:,0],c='r')
        '''

        #add fuel composition if available
        if ncfuel is not None: 
            ifuel = np.abs(ncfuel['time'] - time_iteration).argmin()
            Firescene_fuels = np.zeros([ngx,ngy,ngz],dtype=np.dtype( [('Surf2Vol',float),('Temp_veg2',float),                 \
                                                                      ('MassWater',float),                                    \
                                                                      ('MassDry',float),('MassChar',float),('MassAsh',float), \
                                                                      ('RhoBDry',float),('RhoBChar',float),('RhoBAsh',float)] ))
            Firescene_fuels = Firescene_fuels.view(np.recarray)
            Firescene_fuels.Temp_veg2 = np.swapaxes(ncfuel['Tsurf'][ifuel][:,:,:],0,2)
            Firescene_fuels.Surf2Vol = np.swapaxes(ncfuel['Surf2Vol'][:,:,:],0,2)
            Firescene_fuels.MassWater = np.swapaxes(ncfuel['MassWater'][ifuel][:,:,:],0,2)
            Firescene_fuels.MassDry = np.swapaxes(ncfuel['MassDry'][ifuel][:,:,:],0,2)
            Firescene_fuels.RhoBDry = np.swapaxes(ncfuel['VegBulkDensity'][:,:,:],0,2)
            Firescene_fuels.MassChar = np.swapaxes(ncfuel['MassChar'][ifuel][:,:,:],0,2)
            Firescene_fuels.RhoBChar = np.swapaxes(ncfuel['CharBulkDensity'][:,:,:],0,2)
            Firescene_fuels.MassAsh = np.swapaxes(ncfuel['MassAsh'][ifuel][:,:,:],0,2)
            Firescene_fuels.RhoBAsh = np.swapaxes(ncfuel['AshBulkDensity'][:,:,:],0,2)
            
            Firescene = rfn.append_fields(Firescene, 'Surf2Vol', Firescene_fuels.Surf2Vol.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'Temp_veg2', Firescene_fuels.Temp_veg2.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'MassDry', Firescene_fuels.MassDry.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'MassChar', Firescene_fuels.MassChar.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'RhoBDry', Firescene_fuels.RhoBDry.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'RhoBChar', Firescene_fuels.RhoBChar.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            
            Firescene = rfn.append_fields(Firescene, 'MassWater', Firescene_fuels.MassWater.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'MassAsh', Firescene_fuels.MassAsh.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'RhoBAsh', Firescene_fuels.RhoBAsh.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = Firescene.view(np.recarray) 
            #Firescene = rfn.merge_arrays((Firescene, Firescene_fuels),flatten=True).reshape(Firescene_fuels.shape)
            #Firescene = Firescene.view(np.recarray)
        else:
            Firescene_fuels = np.zeros([ngx,ngy,ngz],dtype=np.dtype( [ ('Surf2Vol',float),('Temp_veg2',float),\
                                                                      ('MassDry',float), ('MassChar',float),\
                                                                      ('RhoBDry',float), ('RhoBChar',float)] ) )
            Firescene_fuels = Firescene_fuels.view(np.recarray)
            
            Firescene_fuels.Temp_veg2   = Firescene.Temp_veg
            Firescene_fuels.MassDry     = plotMask_3d.mass_kg
            if Firescene_fuels.MassDry.max() > 0: 
                Firescene_fuels.RhoBDry     = inputConfig.params_model['veg_bulk_density'] 
                Firescene_fuels.Surf2Vol    = inputConfig.params_model['veg_surf_volume_ratio'] 
            Firescene_fuels.MassChar    = 0 
            Firescene_fuels.RhoBChar    = 0 
          
            Firescene = rfn.append_fields(Firescene, 'Surf2Vol', Firescene_fuels.Surf2Vol.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'Temp_veg2', Firescene_fuels.Temp_veg2.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'MassDry', Firescene_fuels.MassDry.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'MassChar', Firescene_fuels.MassChar.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'RhoBDry', Firescene_fuels.RhoBDry.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = rfn.append_fields(Firescene, 'RhoBChar', Firescene_fuels.RhoBChar.flatten(), dtypes=float,usemask=False).reshape(Firescene.shape)
            Firescene = Firescene.view(np.recarray) 
            #Firescene = rfn.merge_arrays((Firescene, Firescene_fuels),flatten=True).reshape(Firescene_fuels.shape)
            #Firescene = Firescene.view(np.recarray)

        #update arrival time
        idx = np.where( (Firescene.Temp[:,:,1] > inputConfig.params_2DFS['T_arrivalTime']) & (arrivalTime == -999) & (plotMask==2))
        arrivalTime[idx] = time_iteration
   

        #save fds scene
        #----------------
        np.save(Output_dir +'FDSScene_' + inputConfig.params_2DFS['fire_name']                                                                  \
                           + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_iteration,2))*np.array([100,1]),dtype=int)[::-1]), \
                           Firescene                                                                                                             )
        np.save(Output_dir +'FDSScene_time_' + inputConfig.params_2DFS['fire_name']                                                             \
                           + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_iteration,2))*np.array([100,1]),dtype=int)[::-1]), \
                           [time_iteration]                                                                                                      )

        if  FireScene2D is not None:
            idx = np.where(FireScene2D.front == 1)
            ff_flow_here.ros[idx] =  FireScene2D.ros[idx]
            ff_flow_here.normal_x[idx] =  FireScene2D.normal_x[idx]
            ff_flow_here.normal_y[idx] =  FireScene2D.normal_y[idx]
            ff_flow_here.flameDepth[idx] =  FireScene2D.flameDepth[idx]
            ff_flow_here.fi[idx] =  FireScene2D.fi[idx]
            ff_flow_here.time[idx] =  time_iteration


        #control end of the loop
        #-----------------------
        
        #if time not selected, continue the loop here
        #--------------------------------------------
        if ( not processFDS.process_input_data.load_time_flag[itime] ): 
            # deallocate arry allocated in the temporal loop
            #----------------------------
            processFDS.Process_Input_Data.deallocate_array_in_loop()
            
            itime_saved += 1
            continue

        else:

            #save all domain in netcdf format 
            #----------------------------------
            processFDS.Process_Input_Data.save_netcdf(itime+1)


            # run postfds 
            #---------------------------------
            if (processFDS.global_var.dopostfds        ) & \
               (processFDS.process_input_data.nhelim > 0) & \
               (itime < len(processFDS.process_input_data.timea)-2)   : processFDS.Process_Input_Data.run_postfds(itime+1)


            # write big domain
            #-----------------------
            if (processFDS.process_input_data.load_time_flag_plt[itime]):  
                processFDS.global_var.timestr_id = itime+1
                processFDS.tecplot.save_flow(itime+1) 
                if processFDS.process_input_data.flag_part_glo:
                    processFDS.tecplot.save_particle(itime+1) 
                if processFDS.process_input_data.nvar_bndf>0:
                    processFDS.tecplot.save_ground(itime+1) 


            # deallocate arry allocated in the temporal loop
            #----------------------------
            processFDS.Process_Input_Data.deallocate_array_in_loop()

            itime_saved += 1
            continue

    ''' 
    ax = plt.subplot(121)
    ax.imshow(np.ma.masked_where(plotMask<0,plotMask).T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r,alpha=.3)
    ax.imshow(np.ma.masked_where(arrivalTime<0,arrivalTime).T,origin='lower',interpolation='nearest')
    ax = plt.subplot(122)
    ax.imshow(np.ma.masked_where(plotMask<0,plotMask).T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
    
    plt.show()
    pdb.set_trace()
    '''

    # flush memory
    processFDS.Process_Input_Data.deallocate_remaining_array()

    #move back dir to current dir
    os.chdir(path_here)    
    

    return ff_flow_here, timeSeries, plotMask, arrivalTime, grid_e, grid_n


#####################################################
def compute_residenceTime(inputConfig, ff_flow_here, timeSeries, plotMask, arrivalTime, flag_parallel, Output_dir):

    residenceTime = np.zeros_like(ff_flow_here.xc)
    T_residTime_max = inputConfig.params_2DFS['T_residenseTime_min_max'][1]
    T_residTime_min = inputConfig.params_2DFS['T_residenseTime_min_max'][0]
    T_arrivalTime   = inputConfig.params_2DFS['T_arrivalTime']

    time_saved = timeSeries.time
    #clean time series
    idx_time = np.where(time_saved >= 0)
    x_all = time_saved[idx_time]
    idx_plot = np.where(plotMask > 0)
    ii = 0; ii_len = len(idx_plot[0])

    temp_saved = np.zeros(plotMask.shape+time_saved.shape)
    for i_time, time_iteration in enumerate(time_saved):
        try:
            Firescene = np.load(Output_dir +'FDSScene_' + inputConfig.params_2DFS['fire_name']                                                     \
                                                + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_iteration,2))*np.array([100,1]),dtype=int)[::-1]))
        except:
            pdb.set_trace()
        Firescene = Firescene.view(np.recarray)
        temp_saved[:,:,i_time] = Firescene.Temp[:,:,0]

    args_here = []
    indices_pool = []
    for i,j in zip(idx_plot[0],idx_plot[1]):
        y = temp_saved[i,j,:] # T series
        y = y[idx_time] # clean time 
        x = x_all
        if y.min() < 270:
            pdb.set_trace()

        #idx = np.where(y==0) # clean time before fire arrived
        #y[idx] = T_threshold

        if (len(y) < 10)  : 
            continue 
        if (y.max() < 520):
            continue

        T_residTime = min([T_residTime_max,max([.8*y.max(),T_residTime_min])])

        indices_pool.append([i,j])
        args_here.append([x,y,T_residTime,T_arrivalTime,inputConfig.params_2DFS['dt_residenseTime_computation']])

    if flag_parallel: 
        # set up a pool to run the parallel processing
        cpus = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cpus)

        # then the map method of pool actually does the parallelisation  
        results = pool.map(fS2D.func_star_residenceTime, args_here)
        pool.close()
        pool.join()
        for k, [i,j] in enumerate(indices_pool):
            residenceTime[i,j] = results[k][0]
    
    else:
        k_len = len(indices_pool)
        for k, [i,j] in enumerate(indices_pool):
           
            #if (i != 217) | (j != 260):    
            #if i<40 :
            #    continue
            print('... {:d}/{:d} ({:3.1f}%)\r'.format(k,k_len,old_div(100.*k,k_len)), end=' ')
            sys.stdout.flush()
                
            #residenceTime[i,j], arrivalTime[i,j], res = get_residenceTime(*args_here[k])
            residenceTime[i,j], res = fS2D.get_residenceTime(*args_here[k])

            if False:
                x_plot = np.arange(args_here[k][0].min(),args_here[k][0].max(),.1)
                
                mpl.rcdefaults()
                mpl.rcParams['text.usetex'] = True
                mpl.rcParams['font.family'] = 'Comic Sans MS'
                mpl.rcParams['axes.linewidth'] = 1
                mpl.rcParams['axes.labelsize'] = 16.
                mpl.rcParams['legend.fontsize'] = 'small'
                mpl.rcParams['legend.fancybox'] = True
                mpl.rcParams['font.size'] = 14.
                mpl.rcParams['xtick.labelsize'] = 16.
                mpl.rcParams['ytick.labelsize'] = 16.
                mpl.rcParams['figure.subplot.left'] = .05
                mpl.rcParams['figure.subplot.right'] = .92
                mpl.rcParams['figure.subplot.top'] = .93
                mpl.rcParams['figure.subplot.bottom'] = .1
                mpl.rcParams['figure.subplot.hspace'] = 0.1
                mpl.rcParams['figure.subplot.wspace'] = 0.2


                fig = plt.figure(figsize=(14,6))
                ax = plt.subplot(121)
                im = ax.imshow(arrivalTime.T,origin='lower',interpolation='nearest')
                divider = make_axes_locatable(ax)
                cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
                cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal')
                cbar.set_label(r'$T_{a}$ (s)',labelpad=10)

                ax.set_title(r'Arrival Time $T_{a}$ (s)')
                ax.scatter(i,j,c='w',s=100)
                idx = np.where(plotMask==2)
                ax.set_xlim(idx[0].min()-3,idx[0].max()+3)
                ax.set_ylim(idx[1].min()-3,idx[1].max()+3)
                ax.axes.set_aspect('equal')
                ax.set_axis_off()

                ax = plt.subplot(122)
                ax.scatter(args_here[k][0],args_here[k][1],c='k',label='$T_{pixel}$')
                ax.plot(x_plot, fS2D.lamda_fct__(x_plot,res,args_here[k][1].min()),c='r',label='$T_{pixel}$ modelled')
                ax.axhline(y=args_here[k][2], c='k',linestyle='--',label=r'$T_{resi}$ threshold')
                ax.axhline(y=T_arrivalTime, c='k',linestyle=':',label=r'$T_{a}$ threshold')

                ax.set_xlabel('time (s)')
                ax.set_xlim(0,x_plot.max())
                ax.set_ylabel(r'T_{pixel} (K)')
                
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[::-1], labels[::-1],loc="upper right", shadow=False)

                plt.show()
                pdb.set_trace()

    return residenceTime


#####################################################
def process_modelOutput(inputConfig, FireName, flag_plot=False,flag_parallel=False):
    
    '''
    write in inputConfig.params_model['output_dir'] + 'FromModels/'
    firescene2D, atmos, diag_res, timeseries, and ff_flow file as in MesoNH processing function, 
    load_MesoNH_scene.process_modelOutput
    '''

    Input_dir           = inputConfig.params_model['input_dir']
    Output_dir          = inputConfig.params_model['output_dir'] + 'FromModels/'
    flag_plot_2dfs_diag = inputConfig.params_model['flag_plot_2dfs_diag']
   
    max_bckgrd_H = inputConfig.params_model['max_bckgrd_H']

    ensure_dir(Output_dir)
    out_dir_image_fireScene2D = inputConfig.params_model['output_dir'] + 'GeoRefDiagInfo_'+ inputConfig.params_2DFS['fire_name'] + '/fireScene2D_plot/'
    ensure_dir(out_dir_image_fireScene2D)
   
    ff_flow_here, timeSeries, plotMask, arrivalTime, grid_e, grid_n = extract_fireScene_from_FDS(inputConfig, Output_dir, flag_plot=flag_plot)

    #save time series
    np.save(Output_dir+'timeSeries',timeSeries)

    #plt.imshow(plotmask.T,origin='lower',interpolation='nearest')
    #plt.imshow(np.ma.masked_where(FireScene2D.front==0,FireScene2D.front).T,origin='lower',cmap=cm.Greys,interpolation='nearest')
    #plt.show()
    #pdb.set_trace()

    #and output array similat to diag_res_cte with the mesh, plotmask, arrival time and residence time
    diag_res_cte  = np.zeros(ff_flow_here.shape, \
                             dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float),('arrivalTime',float),('residenceTime',float)]))
    diag_res_cte = diag_res_cte.view(np.recarray) 
    diag_res_cte.grid_e = grid_e 
    diag_res_cte.grid_n = grid_n 
    diag_res_cte.plotMask       = plotMask 
    diag_res_cte.arrivalTime    = arrivalTime
    
    #compute residence time with fds function
    if inputConfig.params_model['Atm_model_name'] == 'FDS':
        residenceTime =  np.zeros_like(grid_e)
    else:
        print('compute residence time ...', end=' ') 
        residenceTime = compute_residenceTime(inputConfig, ff_flow_here, timeSeries, plotMask, arrivalTime, flag_parallel, Output_dir)
        mask = residenceTime > 0
        diag_res_cte.residenceTime = fS2D.interpolate_and_blur(residenceTime, mask, 0, diag_res_cte, method='nearest', kernel=2)
        print('done')

        if flag_plot_2dfs_diag:
            fS2D.plot_arrivalTime_residenceTime(FireName, out_dir_image_fireScene2D, diag_res_cte)  
    
    #save diag array
    np.save(Output_dir+inputConfig.params_2DFS['fire_name']+'_workArray_diag_res_cte',diag_res_cte)
 
    #finally fill up ff_flow with ROS and normal ... to be done
    #ff_flow = finalize_ff_flow(inputConfig, ff_flow_here, time_all_frame,plotmask)
    ff_flow = ff_flow_here

    #... and save ff_flow
    np.save(Output_dir+'ff_flow', ff_flow)
    
    if (inputConfig.params_model['Atm_model_name'] != 'FDS') & (flag_plot_2dfs_diag):
        fS2D.plot_flameDepth_FI_normal_ROS(FireName, out_dir_image_fireScene2D, diag_res_cte,ff_flow)
    
    #check
    if False:
        for i_time, time in enumerate(time_all_frame):

            time_fireScene, FireScene2D = np.load(Output_dir +'fireScene_' + inputConfig.params_2DFS['fire_name'] + \
                                                             '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=int)[::-1] ) )

            plt.imshow(np.ma.masked_where((diag_res_cte.arrivalTime <= 0)|(diag_res_cte.arrivalTime >= .9*9.e9),diag_res_cte.arrivalTime).T,origin='lower')
            plt.imshow(np.ma.masked_where(FireScene2D.front==0,FireScene2D.front).T,origin='lower',cmap=cm.Greys_r)
            plt.show()
            pdb.set_trace()

    return Output_dir


