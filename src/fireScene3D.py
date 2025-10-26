from __future__ import print_function
from __future__ import division
from builtins import map
from builtins import zip
from builtins import range
from past.utils import old_div
import numpy as np 
import pdb 
import math
import random 
import scipy
import scipy.optimize as opt_scipy
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import multiprocessing
import os 
import random
from PIL import Image, ImageDraw
from matplotlib import cm 
import sys
import cv2 
from scipy.spatial import Delaunay

#homebrewed
import dart_tools

#constant
delta_Hc = 20.696         # MJ/kg - heat of combustion
emission_f_CO2 = 1665.    # g/kg
emission_f_CO  = 101.     # g/kg
soot_yield = 0.02         # g/g
eps = 1.e-3               # small number
T_ground_cte = 1373.          # K  Wang et al 2009 using data from kremens et al 2003  
RHO_SOOT = 1850.          # kg/m3
boltzmann_constant = 5.67e-8

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d) 


###################################################
def triangleArea(A, B, C):
    AB = [B[0]-A[0], B[1]-A[1]]
    AC = [C[0]-A[0], C[1]-A[1]]
    return 0.5 * abs(AB[0]*AC[1] - AB[1]*AC[0])


###################################################
def norm2D(A):
    return math.sqrt(A[0]**2+A[1]**2)


###################################################
def dotProduct(A,B): 
    return A[0]*B[0] + A[1]*B[1]


###################################################
def vectProduct(A,B):
    return  A[0]*B[1] - A[1]*B[0]


######################################################################
def Tprofile_wotton12(T_ground,z,h):

    # flame temperature in Kelvin from Wotton et al 2012. 
    # From .1 to the ground, T is linearly interpolated. 

    z_ = old_div(z,h) #dimensionless high

    if z_ <.1 : 
        T_midLevel = 273 + (334-258 * math.log(.1))
        return old_div((T_midLevel-T_ground),(.1-0.0)) * z_ + T_ground
    else:
        return 273 + (334-258 * math.log(z_))


#######################################################################
def Tprofile_rose(z,h):
    x = old_div(z,h)
    return -349.68*x**2 - 27.876*x + 1119


########################################################################
def Tprofile(args,flag_model):
    if flag_model == 'rose':
        return Tprofile_rose(*args[0])
    elif flag_model == 'wotton':
        return Tprofile_wotton12(*args[1])
    else:
        print('issue in flag_model, ', flag_model)
        pdb.set_trace()

######################################################################
def sootprofile(z, h, dz, model = 'guessed_exp', pol_fit = None):


    if model == 'guessed_exp':
        #if z < h_plot: # no soot in the fuel bed
        #    return 0.
        
        if h < dz: 
            return 1

        if old_div((z-h),dz) > .5:         # allow an error of 20% on the height -- (24/04/15) not sure what this comment means
            pdb.set_trace()
        elif old_div(z,h) > 1:
            return 0
        else:
            return  old_div((1 - math.exp(-(z-h))), (1 - math.exp(h)))   # original guess profile

    elif model == 'hangar':
        if  pol_fit is None:
            print('missing pol_fit :', pol_fit) 
            pdb.set_trace()

        fit = np.poly1d(pol)
        return fit(z)

    else: 
        print('bad selection of soot model:', model)
        pdb.set_trace()



######################################################################
def COprofile(zh,Fh):
    return 0


######################################################################
def CO2profile(zh,Fh):
    return 0


######################################################################
def flameTail(x,Fd):
    #tau = .7
    tau = 1.2
    return old_div((math.exp(old_div(-x,tau)) - math.exp(old_div(-Fd,tau))), (1 - math.exp(old_div(-Fd,tau)))) 


######################################################################
def flameTailTemperature(x,Fd,T,T_ambient):
    tau = 10.
    #tau = 100
    returnT =  old_div(T * (math.exp(old_div(-x,tau)) - math.exp(old_div(-Fd,tau))), (1 - math.exp(old_div(-Fd,tau)))) 

    if returnT < T_ambient: 
        return T_ambient
    else: 
        return returnT

#######################################################################
def flame_height_model(FI,wind_speed):
    return old_div(FI, (385 * wind_speed))


#######################################################################
def flame_length_model(FI,flag_model):
    if flag_model== 'wotton': return  0.0475 * FI **(0.493 )
    if flag_model== 'rose'      : return  0.0124 * FI **(0.6736)


#######################################################################
def flame_tilt_height_model(Fl_arr,ws_arr):
    
    '''
    input : flame lengh, wind speed
    output: flame tilt (ground to flame) radian, flame height (m)
    '''

    #constant
    g  = 9.8
    pi = 3.14

    nbre_pt = Fl_arr.shape[0]
    theta_arr = np.zeros(nbre_pt)
    Fh_arr    = np.zeros(nbre_pt)
    for i in range(nbre_pt):

        Fl = Fl_arr[i]
        ws = ws_arr[i]

        if Fl == 0:
            Fh_arr[i] = 0
            theta_arr[i] = 0
        else:
            alpha = old_div(3 * ws**2, (2 * g))

            Fh_arr[i]    = .5* (math.sqrt( alpha**2 + 4 * Fl**2) - alpha)  # > 0 root of the equation h**2 + alpha h - Fl**2 = 0
            theta_arr[i] = math.asin(old_div(Fh_arr[i],Fl))

    if nbre_pt > 1:
        return  theta_arr, Fh_arr
    else:
        return  theta_arr[0], Fh_arr[0]


######################################################
def local_wind(fireScene2D, ff_flow, windTimeSeries, time, atmosphericScene, height_wind_measure):

    # ambient wind at fire front time
    if windTimeSeries is not None:
        idx = np.abs(windTimeSeries.time - time).argmin()
        u_ambient = [windTimeSeries.u[idx], windTimeSeries.v[idx]]
    else:
        u_ambient = None

    #fire fromt location
    index_ff = np.where(fireScene2D.front == 1)

    # Local wind speed
    ##################
    # if no atmospheric scene is present the ambient wind is define as wind component normal to the fire front, if no fire front no wind.
    # this could be imporved
    local_wind =  np.zeros(fireScene2D.shape,dtype=np.dtype([('u',float),('v',float)]))
    local_wind = local_wind.view(np.recarray)
    
    if atmosphericScene is None:
        for i,j in zip(index_ff[0],index_ff[1]):
            if u_ambient is None:
                local_wind_norm = ff_flow.ros[i,j]
                local_wind.u[i,j] = local_wind_norm * ff_flow.normal_x[i,j]
                local_wind.v[i,j] = local_wind_norm * ff_flow.normal_y[i,j]
            else:
                normal = [ ff_flow.normal_x[i,j], ff_flow.normal_y[i,j] ]
                local_wind_norm = dotProduct(u_ambient,normal)
                local_wind.u[i,j] = local_wind_norm * ff_flow.normal_x[i,j]
                local_wind.v[i,j] = local_wind_norm * ff_flow.normal_y[i,j]

    else: # ambient local wind is extracted from the atmospheric scene at 2m above the ground
        dx = atmosphericScene.xc[1,0,0] - atmosphericScene.xc[0,0,0]
        dy = atmosphericScene.yc[0,1,0] - atmosphericScene.yc[0,0,0]
        dz = atmosphericScene.zc[0,0,1] - atmosphericScene.zc[0,0,0]

        pts_ff = list(zip(atmosphericScene.xc[:,:,0][index_ff],atmosphericScene.yc[:,:,0][index_ff])) 
        tree_neighbour    = scipy.spatial.cKDTree(pts_ff) # all point tree

        for i,j in zip(index_ff[0],index_ff[1]):
            for k_grd in range(atmosphericScene.shape[2]):
                if atmosphericScene.flag_grd[i,j,k_grd] ==0:
                    break
           
            try:
                k_Xm = np.where( np.abs(atmosphericScene.zc[i,j,:] - (atmosphericScene.zc[i,j,k_grd] + height_wind_measure) ) < old_div(dz,2) )[0][0]
            except:
                pdb.set_trace()
            
            point_here = atmosphericScene.xc[i,j,0],atmosphericScene.yc[i,j,0]
            d, inds = tree_neighbour.query(point_here, k = 3)            

            pt_around=[]
            pt_index_around=[]
            for ind in inds:
                pt_ind     = np.array(pts_ff[ind])
                pt_ind_idx = np.where( (np.abs(atmosphericScene.xc[:,:,0] - pt_ind[0]) <  old_div(dx,2)) & (np.abs(atmosphericScene.yc[:,:,0] - pt_ind[1]) <  old_div(dy,2)) )
                pt_around.append      (pt_ind    )
                pt_index_around.append(pt_ind_idx)

                pt_ind_behind = pt_ind - ff_flow.flameDepth[pt_ind_idx] * np.array([ff_flow.normal_x[pt_ind_idx],ff_flow.normal_y[pt_ind_idx]]).T[0]
                pt_ind_behind_idx = np.where( (np.abs(atmosphericScene.xc[:,:,0] - pt_ind_behind[0]) <  old_div(dx,2)) &\
                                              (np.abs(atmosphericScene.yc[:,:,0] - pt_ind_behind[1]) <  old_div(dy,2))  )
                
                pt_around.append(      pt_ind_behind    )
                pt_index_around.append(pt_ind_behind_idx)

            pt_index_around_ordered = [pt_index_around[0], pt_index_around[2], pt_index_around[3], \
                                       pt_index_around[1], pt_index_around[5],  pt_index_around[4] ]
            #MERDE#
            try:
                polygon_ff_flow =[ tuple( pt ) for pt in np.dstack(np.hstack(np.array(pt_index_around_ordered)))[0]]
            except:
                pdb.set_trace()
            img = Image.new('L', fireScene2D.shape , 0)
            ImageDraw.Draw(img).polygon(polygon_ff_flow, 1, 1)
            mask_ff_flow = np.copy(img).T

            idx_wind = np.where(mask_ff_flow == 1)

            #plt.imshow(fireScene2D.front.T,origin='lower',interpolation='nearest')
            #plt.imshow(np.ma.masked_where(mask_ff_flow==0,mask_ff_flow).T,origin='lower',cmap=cm.Greys_r,interpolation='nearest',alpha=0.4)
            #plt.show()


            if len(idx_wind[0]) != 0 : # this means ff_flow.flameDepth is non zeros here 

                u_Xm = atmosphericScene.u[:,:,k_Xm]
                v_Xm = atmosphericScene.v[:,:,k_Xm]
                local_wind.u[i,j] = u_Xm[idx_wind].mean()
                local_wind.v[i,j] = v_Xm[idx_wind].mean()
        
            else: 
                local_wind.u[i,j] = atmosphericScene.u[i,j,k_Xm]
                local_wind.v[i,j] = atmosphericScene.v[i,j,k_Xm] 


        #plt.imshow(local_wind.T,origin='lower')
        #plt.show()
        #pdb.set_trace()

        #plt.imshow(fireScene2D.front.T,origin='lower',interpolation='nearest')
        #idx = np.where(fireScene2D.front == 1)
        #plt.quiver(idx[0],idx[1],local_wind.u[idx],local_wind.v[idx])
        #plt.show()
        #pdb.set_trace()

    return local_wind


#############################################################
def TemperatureVeg_evolution_model(x,params,Tambient):
    [a, b, c, d, f] = params
    y = np.zeros(x.shape)
    index = np.where(x<f)
    y[index] = Tambient
    index = np.where(x>=f)
    y[index] = Tambient + a* (x[index]-f)**b * np.exp(-c * (x[index]-f)**d)
    return y


##############################################################
def TemperatureVeg_noise_model(x,params):
    a, b, c, d = params
    y =  10**d + a * np.exp(-10**c * (x-b)**2)
    return y


######################################################################
def vegT_FREm2_rose(inputconfig,time_since_ff,Tambient):
    
    dir_in = '../data_static/Modeled_Tc/'
    #load fit for cooling 
    f = open(dir_in + 'param_coolingVeg_'+inputconfig.params_3DFS['burn_name']+'.txt','r')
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
    f = open(dir_in + 'param_noiseTVeg_'+inputconfig.params_3DFS['burn_name']+'.txt','r')
    lines = f.readlines()
    f.close()
    a = float(lines[1].split('=')[1].replace('\n',''))
    b = float(lines[2].split('=')[1].replace('\n','')) 
    c = float(lines[3].split('=')[1].replace('\n','')) 
    d = float(lines[4].split('=')[1].replace('\n','')) 
    res_noise = [a,b,c,d]

    #compute fre from model Temperature evolution
    time_t = np.arange(-200,800,.5)

    #frame time in the time line of the tc
    time_ff = time_t[TemperatureVeg_evolution_model(time_t,res,Tambient).argmax()]
    frame_time_tc = time_ff + time_since_ff

    #compute fre for nbre_tc tc and get the mean
    Tc = TemperatureVeg_evolution_model(time_t,res,Tambient) *  ( 1+  TemperatureVeg_noise_model(time_t,res_noise) * (random.random()* 2 - 1) )
    #clip Tc so that it stay above Tambient
    idx = np.where(Tc < Tambient)
    Tc[idx] = Tambient

    frp = boltzmann_constant * (Tc**4 - ambientT**4) * 1.e-6 # MW
    dt = time_t[1]-time_t[0]
    
    index = np.where(time_t<=frame_time_tc)
    fre_m2 = frp[index].sum() * dt

    Tveg = Tc[np.abs(time_t-frame_time_tc).argmin()]

    return Tveg, fre_m2


######################################################################
def vegT_FREm2_gaussian(time_2ff, T_ambient, T_at_ff, residenceTime, T_var):
    dt = 1.
    time_t = np.arange(0,time_2ff+dt,dt)
    #define the variation of temperature
    def Temp_t(t_in):
        residenceTime_cor = max([residenceTime,1])
        exp_in = -1*( t_in/residenceTime_cor )**2
        idx = np.where(exp_in>-100)

        out = np.zeros_like(exp_in) + T_ambient
        out[idx] = (T_at_ff - T_ambient) * np.exp(exp_in[idx]) + T_ambient
        return out 

    #plt.plot(time_t,Temp_t(time_t))
    #plt.show()

    try:
        FRP_m2 = boltzmann_constant * (Temp_t(time_t)**4 - T_ambient**4)
        FRE_m2 = np.trapz(FRP_m2,time_t) * 1.e-6 # MW
    except: 
        pdb.set_trace()

    return Temp_t(np.array([time_2ff])), FRE_m2


######################################################################
def vegT_FREm2(inputconfig,time_2ff, T_ambient, T_at_ff, residenceTime, T_var, flag_model_Temp_veg):

    if time_2ff < 0 : 
        return T_ambient , 0
    
    else:
        if flag_model_Temp_veg == 'gaussian':
            return vegT_FREm2_gaussian(time_2ff, T_ambient, T_at_ff, residenceTime, T_var)

        elif flag_model_Temp_veg == 'rose':
            return vegT_FREm2_rose(inputconfig,time_2ff,T_ambient)

        else:
            print('need to defined flag_model_Temp_veg: ',flag_model_Temp_veg) 
            pdb.set_trace()


######################################################################
def grdTemp_rose(x_2ff,burn_name):
    '''
    see ../firescene_4dart/cooling_krap for the derivation
    '''
    x = np.arange(-200,800,1)
    def lamda_fct_here(x,params):
        y = np.zeros(x.shape)
        for i,x_ in enumerate(x):
            a, b, c, d, f = params
            e = 0
            if x_ < f :
                y[i] = e
            else:
                y[i] =  e + a * (x_-f)**b * math.exp(-10**-c * (x_-f)**d)
        return y

    dir_in = '../data_static/Modeled_Krap/'
    f = open(dir_in + 'param_coolingKrap_'+burn_name+'.txt','r')
    lines = f.readlines()
    f.close()
    a = float(lines[1].split('=')[1].replace('\n',''))
    b = float(lines[2].split('=')[1].replace('\n','')) 
    c = float(lines[3].split('=')[1].replace('\n','')) 
    d = float(lines[4].split('=')[1].replace('\n','')) 
    f = float(lines[5].split('=')[1].replace('\n','')) 
    params = [a,b,c,d,f]
    
    #params = [20000., 650., 10000., 190.]
    
    radiance = lamda_fct_here(x,params)
    
    x_ff = 150 # as defined in ../firescene_4dart/cooling_krap
    x_loc = x_ff + x_2ff
    ind = np.abs(x-x_loc).argmin()

    return np.array([radiance[ind]])


###############################################
def in_hull(p, hull):
    """
    Test if points in `p` are in `hull`

    `p` should be a `NxK` coordinates of `N` points in `K` dimension
    `hull` is either a scipy.spatial.Delaunay object or the `MxK` array of the 
    coordinates of `M` points in `K`dimension for which a Delaunay triangulation
    will be computed
    """
    if not isinstance(hull,Delaunay):
        hull = Delaunay(hull)

    return hull.find_simplex(p)>=0


################################################
def func_star_fillupGap(arg):
    return fillupGap(*arg)

################################################
def fillupGap(inds, Firescene, all_pts_grid, pgx, pgy, pgz, flag_parallel ):
    
    #all_pts_grid = np.array([pgx.flatten(),pgy.flatten(),pgz.flatten()]).transpose()

    '''
    # pts in flame 
    condition =[inds[i_pt][iii]+1 in Firescene.flag for iii in range(len(inds[i_pt])) ]
    nbre_triangle_available = len(np.where(condition)[0])
    if nbre_triangle_available < 3:
        return (np.array([],dtype=np.int),np.array([],dtype=np.int))
    '''
    condition = (Firescene.flag == -999) # dummy condition to initialize 
    for ii in range(len(inds)):
        if  inds[ii] > 0: 
            condition |=  (Firescene.flag == inds[ii])  
    index =  np.where( condition )
    #index = np.where( (Firescene.flag ==inds[i_pt][0]+1) | (Firescene.flag ==inds[i_pt][1]+1) | (Firescene.flag ==inds[i_pt][2]+1) | \
    #                  (Firescene.flag ==inds[i_pt][3]+1) | (Firescene.flag ==inds[i_pt][4]+1) | (Firescene.flag ==inds[i_pt][5]+1)   )
    pts_inFlame =  np.array([pgx[index].flatten(),pgy[index].flatten(),pgz[index].flatten()]).transpose()

    try :
        flag_hull_flat = in_hull(all_pts_grid, pts_inFlame)
        flag_hull = flag_hull_flat.reshape(pgz.shape)
    except Exception as err:
        if not flag_parallel:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d') 
            
            #idx = np.where(Firescene.flag != 0)
            #ax.scatter(pgx[idx],pgy[idx],pgz[idx])
            
            for pt in pts_inFlame:
                ax.scatter(pt[0],pt[1],pt[2],color='red')
            plt.show()
            pdb.set_trace()
        #just keep pt in flame, we are here because the flame is a line, no convex shape
        flag_hull = np.zeros(pgz.shape)
        flag_hull[index] = 1

    index = np.where(flag_hull)
    return index


######################################################
def FireScene3D(name_simu, inputConfig, time_ff, fireScene2D, atmScene, \
                ff_flow, wind_speed, veg_mask, veg_map,                      \
                diag_res_cte, z_mesh,                                        \
                dxyz,                                                        \
                T_ambient,                                                   \
                flag_write_netcdf = 'init',                                  \
                flag_txt=False ,flag_netcdf=False,                           \
                flag_parallel=False,                                         \
                                                       ):

    firefront2D_front = fireScene2D.front
    firefront2D_mask  = np.where((diag_res_cte.plotMask==2) & (ff_flow.arrivalTime>=0)& (ff_flow.arrivalTime<=time_ff), 1, 0)

    i_loc, j_loc = np.where(firefront2D_front == 1)

    flag_model_Fl = inputConfig.params_3DFS['flag_model_Fl']
    flag_model_Tprof = inputConfig.params_3DFS['flag_model_Tprof']        
    flag_model_Temp_veg = inputConfig.params_3DFS['flag_model_Temp_veg']  
    flag_model_Temp_grd = inputConfig.params_3DFS['flag_model_Temp_grd']

    nx,ny = firefront2D_front.shape
    nz = z_mesh.shape[0]
    dx, dy, dz = dxyz
    x_mesh = diag_res_cte.grid_e[:,0]
    y_mesh = diag_res_cte.grid_n[0,:]
    mask_plot = diag_res_cte.plotMask # 2D =2 in the plot
    ArrivalTime = ff_flow.arrivalTime


    # create arrays and init parameter
    ##################################
    print('create fire 3D fire scene')
    Firescene   = np.zeros([nx,ny,nz],dtype=[ ('Temp',float) ,\
                                              ('CO2',float)  ,\
                                              ('CO',float)   ,\
                                              ('soot',float) ,\
                                              ('H2O',float),\
                                              ('flag',int),   \
                                              ('Temp_veg',float),\
                                              ('Temp_grd',float),\
                                              ('fv',float),\
                                              ('MassDry',float),\
                                              ('MassChar',float),\
                                              ('kappa_veg',float),\
                                              ('flag_veg',int),\
                                              ('flag_aerosol',int),\
                                              ('aerosol',float),\
                                              ('fv_aerosol',float)])
    Firescene = Firescene.view(np.recarray)
    Firescene_fields = ['Temp','CO2','CO','soot','H2O'] # field that need to be interpolated in the flame
    Firescene.Temp = T_ambient

    #compute mass vegeation distribution according to the front location
    ####################################################################
    #init fuel mass
    veg_mass = np.zeros(veg_mask.shape)
    index_plot = np.where(veg_map.load > 0) # only put mass where we put mass in the fuel map (ie we do not consider tree here)
    for i_pt, [index_plot_i,index_plot_j] in enumerate(zip(index_plot[0],index_plot[1])):
        index_vertical_point = np.where(veg_mask[index_plot_i,index_plot_j,:] == 1)[0]
        nbre_pt = len(index_vertical_point)
        mass_per_pixel = dx * dy * veg_map.load[index_plot_i,index_plot_j]
        mass_per_cell  = old_div(mass_per_pixel, nbre_pt)
        veg_mass[index_plot_i,index_plot_j,index_vertical_point] = mass_per_cell
    
    totalmass = veg_mass.sum()
    totalmass_check = 0.
    idx = np.where(veg_map.load>0)
    for i,j in zip(idx[0],idx[1]):
        totalmass_check += dx*dy*veg_map.load[i,j]
    print('init totalmass =', totalmass, totalmass_check)
  
    #estimate mass burn from arrivalTime map
    #init veg Temp
    index = np.where(veg_mask == 1)
    index2d = (index[0],index[1])
    Firescene.Temp_veg[index] = veg_map.temperature[index2d]
    
    #plt.imshow(Firescene.Temp_veg[:,:,0])
    #plt.colorbar()
    #plt.show()
    #pdb.set_trace()
    
    index = np.where( ((time_ff - ArrivalTime) > 0) & (diag_res_cte.plotMask == 2) ) # point behind the ff
    #loop over each point behind the ff and remove the mass starting from the highest cell 
    xxx = []; ttt = []
    for i_pt, [index_i, index_j] in enumerate(zip(index[0],index[1])):
        
        time_after_ff = time_ff - ArrivalTime[index_i,index_j]
        
        if ff_flow.fi[index_i, index_j] > 100:  # kW/m
            Temp_grd_ii_jj = 900. # K - assume flaming
        else:                      #     assume radiation is mainly the vegetation, so BB, so T is derived from stefan boltzman with epsilon = 1 
            try:
                if ff_flow.flameDepth[index_i, index_j] == 0 :
                    Temp_grd_ii_jj = T_ambient
                else:
                    Temp_grd_ii_jj = max( [ T_ambient,
                                           (1./boltzmann_constant * 
                                               ( old_div(inputConfig.params_cte['frp_to_HRR_ratio']*ff_flow.fi[index_i, index_j]*1.e3,ff_flow.flameDepth[index_i, index_j])))**(1./4)
                                          ] )
            except:
                pdb.set_trace()
        residenceTime_ii_jj = ff_flow.residenceTime[index_i, index_j] / 5

        Temp_veg, FRE_m2    = vegT_FREm2(inputConfig, time_after_ff, T_ambient, Temp_grd_ii_jj, residenceTime_ii_jj, 50, flag_model_Temp_veg )
        
        if Temp_veg < T_ambient :
            pdb.set_trace()
        xxx.append(time_ff - ArrivalTime[index_i, index_j])
        ttt.append(Temp_veg)


        # XX add FRE in vegT_cooling_law data, and then use FRE below
        fuel_consumed_m2 =  min([ inputConfig.params_3DFS['FRE2Mass'] * FRE_m2 , veg_map.load[index_i,index_j] ])
        fuel_consumed_per_pixel = fuel_consumed_m2 * dx * dy
        
        index_vertical_point = np.where(veg_mask[index_i,index_j,:] == 1)[0]
        mass_2_remove = fuel_consumed_per_pixel
        for kk in  index_vertical_point[::-1]:
            mass_2_remove_in_cell = min([veg_mass[index_i,index_j,kk],mass_2_remove])
            
            veg_mass[index_i,index_j,kk]           = veg_mass[index_i,index_j,kk] - mass_2_remove_in_cell
            Firescene.Temp_veg[index_i,index_j,kk] = Temp_veg  

            if veg_mass[index_i,index_j,kk] < 0 : 
                print('<0 mass')
                pdb.set_trace()
            mass_2_remove = mass_2_remove - mass_2_remove_in_cell

    #update veg_mask to remove flag where there is no more fuel
    index = np.where(veg_mass ==0)
    veg_mask[index] = 0
    Firescene.flag_veg = veg_mask

    if False: #flag_merde:
        plt.figure()
        plt.imshow(Firescene.Temp_veg[:,:,0].T,origin='lower',interpolation='nearest')
        plt.title('top Temp veg')
        plt.colorbar()
        
        plt.figure()
        plt.scatter(xxx,ttt)

        plt.figure()
        ax = plt.subplot(211)
        ax.imshow(veg_mask[:,:,0].T,origin='lower',interpolation='nearest')
        ax.imshow(np.ma.masked_where(firefront2D_front!=1, firefront2D_front).T,origin='lower',interpolation='nearest',cmap=cm.Greys_r)

        ax = plt.subplot(212)
        ax.imshow(veg_mask[:,:,1].T,origin='lower',interpolation='nearest')
        ax.imshow(np.ma.masked_where(firefront2D_front!=1, firefront2D_front).T,origin='lower',interpolation='nearest',cmap=cm.Greys_r)

        plt.show()
        pdb.set_trace()
    
    if wind_speed is not None: 
        
        if True: 
            # loop over fire front to build up the flame
            ############################################
            print('build up flame plane...')
            #print('######## RESIDENCE TIME IS MULTIPLY BY 5 TO AVOID TOO MUCH DEAD FRONT') 
            total_m_CO2  = 0  # kg total mass of gas and soot
            total_m_CO   = 0  # kg
            total_m_soot = 0  # kg
            i_flameSheet = 0
            print('Nbre pt on the fire front = ', len(i_loc))
            print('iSheet   FI(kW/m)    Fl(m)  Fh(m)  Fd(m)  Tilt(o)  heat(MW)  Rt(s)  detrainment baseFlameLoc')
            print('-------------------------------------------------------------------')
            FI_max = 0; Fl_max= 0.; Fh_max = 0.; Fd_max = 0.; tilt_max = 0.
            wind_dir = np.zeros(wind_speed.shape,dtype=np.dtype([('x',float),('y',float)]))
            wind_dir = wind_dir.view(np.recarray)
            wind_norm = np.sqrt(wind_speed.u**2+wind_speed.v**2)
            idx = np.where(wind_norm != 0)
            wind_dir.x[idx] = old_div(wind_speed.u[idx],wind_norm[idx])
            wind_dir.y[idx] = old_div(wind_speed.v[idx],wind_norm[idx])

            for ii_pt, [i,j] in enumerate(zip(i_loc,j_loc)):
                
                i_pt = ii_pt + 1
                
                Firescene_tmp = np.zeros(Firescene.shape,dtype=Firescene.dtype)
                Firescene_tmp = Firescene_tmp.view(np.recarray)


                # plane of the flame is define by wind direction, if no wind model, the wind direction is set up as the ros direction
                #refPlane_parr   = np.array([ wind_dir.x[i,j], wind_dir.y[i,j] ]) 
                #refPlane_normal = np.array([-wind_dir.y[i,j], wind_dir.x[i,j] ])
                
                refPlane_parr   = np.array([ ff_flow.normal_x[i,j], ff_flow.normal_y[i,j] ]) 
                refPlane_normal = np.array([-ff_flow.normal_y[i,j], ff_flow.normal_x[i,j] ])
                refPt    = [i,j]

                # flame geometry
                FI   = ff_flow.fi[i,j]
                ROS  = ff_flow.ros[i,j]
                Fd   = ff_flow.flameDepth[i,j]
                Rt_here = ff_flow.residenceTime[i,j]
                local_wind = np.sqrt(wind_speed.u[i,j]**2+wind_speed.v[i,j]**2)
                
                try:
                    Fl   = flame_length_model(FI,flag_model_Fl)
                    tilt, Fh   = flame_tilt_height_model(np.array([Fl]), np.array([local_wind]))
                except: 
                    pdb.set_trace()

                width= dx 
                heat_release = FI * width * 1.e-3
                dFlame = math.sqrt(dx*dy)

                # T_ground, estimated from FI/flameDepth = sigma T**4
                #T_tmp = (1./boltzmann_constant * ( inputConfig.params_cte['frp_to_HRR_ratio']*FI*1.e3/Fd))**(1./4)
                #Firescene_tmp.Temp_grd[i,j,0] = vegT_noise(T_tmp, 100, T_ambient)
                Temp_grd_ij = Firescene.Temp_veg[i,j,0]

                #check if the ff has been as this location longer than the residence time.
                #if so, the fire is dead
                time_since_ff = time_ff - ArrivalTime[i,j]
                if time_since_ff > Rt_here:
                    print('{0:04d}      {1:8.2f}      {2:4.2f}   {3:4.2f}   {4:4.2f}   {5:6.2f}     {6:6.2f}    {7:6.2f}    {8:6.2e}    {9:4.2f}  {10:s}'.\
                            format(i_flameSheet,FI,Fl,Fh,Fd,tilt*180/3.14,heat_release,Rt_here,-9999,-999, '##dead front DelatT={:.3f}'.format(time_since_ff-Rt_here)))
                    i_flameSheet += 1
                    continue


                #if wind_dir is not align with ros, we have a back fire, skip the point
                if dotProduct([wind_dir.x[i,j],wind_dir.y[i,j]], [ff_flow.normal_x[i,j],ff_flow.normal_y[i,j]] ) < 0:
                    print('{0:04d}      {1:8.2f}      {2:4.2f}   {3:4.2f}   {4:4.2f}   {5:6.2f}     {6:6.2f}    {7:6.2f}    {8:6.2e}    {9:4.2f}  {10:s}'.\
                          format(i_flameSheet,FI,Fl,Fh,Fd,tilt*180/3.14,heat_release,Rt_here,-9999,-999, '##back fire'))
                    i_flameSheet += 1
                    ##pass grd temp to Firescene
                    #idx = np.where(Firescene_tmp.Temp_grd != 0)
                    #Firescene.Temp_grd[idx] = Firescene_tmp.Temp_grd[idx]
                    continue

                if Fd < dFlame:
                    print('{0:04d}      {1:8.2f}      {2:4.2f}   {3:4.2f}   {4:4.2f}   {5:6.2f}     {6:6.2f}    {7:6.2f}    {8:6.2e}    {9:4.2f}  {10:s}'.\
                            format(i_flameSheet,FI,Fl,Fh,Fd,tilt*180/3.14,heat_release,Rt_here,-9999,-999, '##no flame'))
                    i_flameSheet += 1
                    ##pass grd temp to Firescene
                    #idx = np.where(Firescene_tmp.Temp_grd != 0)
                    #Firescene.Temp_grd[idx] = Firescene_tmp.Temp_grd[idx]
                    continue
               
                def temp_eq(x):
                    return flameTail(x,Fd) - .75 # drop of 25% of the max concentration
                location_tilt_angle = opt_scipy.newton(temp_eq, 0)

                A = [    0                                                                                    , 0                  ]
                B = [int(round( old_div(-1*Fd,dFlame),0))                                                              , 0                  ]
                C = [int(round(old_div(Fl * math.cos(tilt),dFlame),0)    )+int(round( old_div(-1*location_tilt_angle,dFlame),0)), int(round(old_div(Fh,dz),0))] #-int( -0.5*Fd/dFlame) ]
                D = [int(round( old_div(-1*location_tilt_angle,dFlame),0))                                             , 0                  ] # location of the base of the flame, 
                                                                                                                                     # used to compute Fl for every Pt for the profile
               
                Fd = int(round(old_div(Fd,dFlame),0))*dFlame  #discretized Fd

                flameArea = triangleArea(A, B, C)
                flameVolume = flameArea * width 
             
                if flameArea == 0 :
                    print('{0:04d}      {1:8.2f}      {2:4.2f}   {3:4.2f}   {4:4.2f}   {5:6.2f}     {6:6.2f}    {7:6.2f}    {8:6.2e}    {9:4.2f}  {10:s}'.\
                          format(i_flameSheet,FI,Fl,Fh,Fd,tilt*180/3.14,heat_release,Rt_here,-9999,location_tilt_angle, '##no flame'))
                    ##pass grd temp to Firescene
                    #idx = np.where(Firescene_tmp.Temp_grd != 0)
                    #Firescene.Temp_grd[idx] = Firescene_tmp.Temp_grd[idx]
                    i_flameSheet += 1
                    continue # Fh is too small to be resolved by the resolution of our 3D scene

         
                # to get gas concentration we use now heat of combustion and residence time. 
                ########################################################
                #CHF = flame_arr[i,j,2] * FRP2CHF
                #buoyancyF = g * Rgas /(cp * pressure) * CHF * Fd * dy
                #Rad = (Fd * dy/pi)**(0.5)
                #zv = 5./(6*alpha) * Rad
                #updraft_w = 5./(6*alpha) * (0.9 * alpha * buoyancyF /zv )**(1./3)
                #
                #updraft = math.sqrt(updraft_w**2 + wind_speed[i,j]**2)
                #time to reach the flame tip is 
                #Delta_t = Fl/updraft
                #
                #mass = flame_arr[i,j,2] * FRP2mass * Delta_t  # mass burnt per second (kg)
                #########################################################
                burnt_mass = old_div(heat_release,delta_Hc) * Rt_here #kg
                c_detrainment = 0.00001          # guessed value to keep some soot in the flame
                c_detrainement_wind = 0.1     #
                total_detrainement =  ( 1 - math.exp(- c_detrainment * Rt_here * ( 1 + old_div(c_detrainement_wind * local_wind,ROS) )) )
                #print 'detrainment per flame sheet = ', total_detrainement
                mass_loss_in_plume = burnt_mass * total_detrainement
              
                #xx = 1.*np.arange(0,20)
                #plt.figure()
                #plt.plot(xx,  ( 1 - np.exp(- c_detrainment * xx * ( 1 + c_detrainement_wind * local_wind/ROS )) ))
                #plt.show()
                #pdb.set_trace()

                #print local_wind/(ROS*Rt**3)
                mass_in_plume = burnt_mass - mass_loss_in_plume
                
                m_CO2  = mass_in_plume * emission_f_CO2 * 1.e-3  # kg
                m_CO   = mass_in_plume * emission_f_CO  * 1.e-3  # kg
                m_soot = mass_in_plume * soot_yield              # kg
                
                total_m_CO2  += m_CO2
                total_m_CO   += m_CO
                total_m_soot += m_soot

                mean_rho_CO2  = old_div(m_CO2, flameVolume)
                mean_rho_CO   = old_div(m_CO, flameVolume) 
                mean_rho_soot = old_div(m_soot, flameVolume)
                        


                print('{0:04d}      {1:8.2f}      {2:4.2f}   {3:4.2f}   {4:4.2f}   {5:6.2f}     {6:6.2f}    {7:6.2f}    {8:6.2e}    {9:4.2f}   {10:4.2f}'.\
                      format(i_flameSheet,FI,Fl,Fh,Fd,tilt*180/3.14,heat_release,Rt_here,total_detrainement,location_tilt_angle, Temp_grd_ij))
                i_flameSheet += 1
                FI_max = max([FI_max,FI]); Fl_max= max([Fl_max,Fl]); Fh_max = max([Fh_max,Fh]); Fd_max = max([Fd_max,Fd]); tilt_max = max([tilt_max,tilt])

                # loop over the all space and set up primary flame plane which are perpendicular to the fire front
                ##################################################################################################
                V_test = 0.
                nbr_cell_in_flame_sheet_per_vertical_level = np.zeros(nz)
                flag_print_triangle_flame = False
                #if i_pt == 891: flag_print_triangle_flame = True
                if flag_print_triangle_flame:
                    plt.figure()
                    plt.scatter(A[0],A[1],c='k')
                    plt.scatter(B[0],B[1],c='k')
                    plt.scatter(C[0],C[1],c='k')
                    plt.scatter(D[0],D[1],c='k')
                dist2FlamePlane_arr = []    
                pt_grd = []

                for jj in range(ny):
                    for ii in range(nx):
               
                        # if distance of the pt to the Ref plane is less than (dx*dy*dz)**1/3, 
                        # then consider it as part of the flame 
                        dist2FlamePlane = abs(dotProduct(refPlane_normal, [ (x_mesh[i]-x_mesh[ii]), (y_mesh[j]-y_mesh[jj]) ]))
                        dist2FlamePlane_arr.append(dist2FlamePlane)
                        if dist2FlamePlane > ((dx*dy*dz)**(1./3)) *.66 :
                            continue

                        # distance to ref point in the flame plane
                        dist2RefPt = dotProduct(refPlane_parr, [ (x_mesh[ii]-x_mesh[i]), (y_mesh[jj]-y_mesh[j]) ] )
                        
                        for kk in range(nz):
                            zh = dz * kk
                            P = [int(round(old_div(dist2RefPt,dFlame),0)), int(round(old_div(zh,dz),0))]
                            #print P 
                            flameArea1 = triangleArea(P, A, C)
                            flameArea2 = triangleArea(P, A, B)
                            flameArea3 = triangleArea(P, C, B)
                            
                            mm = 0
                            if (P[0] == B[0]) & (P[1] == B[1] ) & flag_print_triangle_flame:
                                print('found B')
                                mm = 1
                                #pdb.set_trace()    

                            totalArea = flameArea1 + flameArea2 + flameArea3
                            if abs(totalArea - flameArea) > eps: 
                                if (mm == 1) & flag_print_triangle_flame :
                                    print('@1')
                                    #pdb.set_trace()
                                continue
                            
                            if P[1] > C[1]: # eps is too big, we just remove the point that are above the flame height 
                                if (mm == 1) & flag_print_triangle_flame :
                                    print('@2')
                                    #pdb.set_trace()    
                                continue
                            
                            distance_2_A = (P[0]-A[0]) * dFlame # distance to the base of the flame, if > 0 distance_2_A = 0. all point ahead of A are not affected
                            if distance_2_A > 0 : distance_2_A = 0
                            distance_2_A = abs(distance_2_A)
                            
                            if (distance_2_A > Fd ) :
                                #print 'P is further than B, ??'
                                if (mm == 1) & flag_print_triangle_flame :
                                    print('@3')
                                    #pdb.set_trace()    
                                continue
                                #pdb.set_trace()
                            
                            # means we are behind the fire front but not abobe the fueld bed, then we remove the point from the flame structure
                            if (distance_2_A > 0) & (mask_plot[ii,jj] != 2): 
                                if (mm == 1) & flag_print_triangle_flame :
                                    print('@4')
                                    #pdb.set_trace()    
                                continue
                            
                            #if (P[0] == B[0]) & (P[1] == B[1] ):
                            #    pdb.set_trace()

                            
                            distance_2_D = dFlame * math.sqrt( (P[0]-D[0])**2 + (P[1]-D[1])**2)
                            #print distance_2_D,Fl 
                            if flag_print_triangle_flame:
                                plt.scatter(P[0],P[1],c='r',marker='+')
                                if P[1] == 0:
                                    pt_grd.append([ii,jj,kk])

                            Firescene_tmp.flag[ii,jj,kk] = -1                                             # flame flag for the current flame sheet

                            #for the gas
                            args = [[distance_2_D,Fl], [Temp_grd_ij,zh,Fh]] # [[rose], [wotton]]
                            T_here = Tprofile(args,flag_model_Tprof)
                            Firescene_tmp.Temp[ii,jj,kk] =  flameTailTemperature(distance_2_A,Fd,T_here,T_ambient)                 # Temperature
                            
                            Firescene_tmp.CO2[ii,jj,kk]  =  mean_rho_CO2  * CO2profile(zh,Fh)  * flameTail(distance_2_A,Fd)        # CO2
                            Firescene_tmp.CO[ii,jj,kk]   =  mean_rho_CO   * COprofile(zh,Fh)   * flameTail(distance_2_A,Fd)        # CO
                            Firescene_tmp.soot[ii,jj,kk] =  mean_rho_soot * sootprofile(zh,Fh,dz) * flameTail(distance_2_A,Fd)        # soot kg/m3
                            
                            #mm = [sootprofile(zh,Fh,Lz_plot,dz) for zh in np.arange(0,3,.03)] 
                            #plt.figure()
                            #plt.plot(mm,np.arange(0,3,.03),marker='o')
                            #plt.show()
                            #pdb.set_trace()

                            #for the vegetation
                            #if  veg_mask[ii,jj,kk] == 1 :
                            #    #Temperature induced by the flame passage
                            #    Temp_veg    = vegT_noise(vegT_cooling_law( time_ff-ArrivalTime[ii,jj], T_ambient, T_ground, Rt_here), T_ground, T_ambient)
                            #    xxx.append(time_ff - ArrivalTime[ii,jj])
                            #    ttt.append(Temp_veg)
                            #    Firescene_tmp.Temp_veg[ii,jj,kk] = Temp_veg 
         
                            if Firescene_tmp.soot[ii,jj,kk] is np.nan: 
                                print(Firescene_tmp.soot[ii,jj,kk])
                                pdb.set_trace()
            
                            if Firescene_tmp.soot[ii,jj,kk] < 0 :
                                print(Firescene_tmp.soot[ii,jj,kk])
                                pdb.set_trace()
                
                if flag_print_triangle_flame:
                    plt.figure()
                    plt.imshow(firefront2D_front[:,:].T,origin='lower',interpolation='nearest')
                    plt.scatter(i,j,c='w')
                    [plt.scatter(pt[0],pt[1],c='w') for pt in pt_grd]

                    plt.quiver(i,j,refPlane_parr[0],refPlane_parr[1])

                    plt.show()
                    pdb.set_trace()
                    
                #apply correction to conserve the mass in the flame sheet (the profile applied above do not conserve the mass)
                index = np.where(Firescene_tmp.flag == -1)
                if len(index[0]) < 3:
                    if flag_print_triangle_flame:
                        print('not enough point in this flame sheet')
                        pdb.set_trace()
                    ##pass grd temp to Firescene
                    #idx = np.where(Firescene_tmp.Temp_grd != 0)
                    #Firescene.Temp_grd[idx] = Firescene_tmp.Temp_grd[idx]
                    i_flameSheet += 1            
                    continue
                else: # update Firescene
                    for field in Firescene.dtype.names:
                        if field in ['Temp_veg', 'flag_veg']: # vegetation is done above
                            continue
                        Firescene[field][index] = Firescene_tmp[field][index]  
                    Firescene_tmp = None

                #for soot
                m_soot_now = Firescene.soot[index].sum()
                if m_soot_now != 0:
                    correction = old_div(m_soot,m_soot_now)
                    Firescene.soot[index] = Firescene.soot[index] * correction
                #for CO
                m_CO_now = Firescene.CO[index].sum()
                if m_CO_now != 0:
                    correction = old_div(m_CO,m_CO_now)
                    Firescene.CO[index] = Firescene.CO[index] * correction
                #for CO2
                m_CO2_now = Firescene.CO2[index].sum()
                if m_CO2_now != 0:
                    correction = old_div(m_CO2,m_CO2_now)
                    Firescene.CO2[index] = Firescene.CO2[index] * correction
                #update the flag
                Firescene.flag[index] = i_pt

            print('---max---')
            print('          {:6.2f}      {:4.2f}   {:4.2f}   {:4.2f}   {:4.2f}'.format(FI_max,Fl_max,Fh_max,Fd_max,tilt_max*180/3.14))
            print('before filling up, soot max = ', Firescene.soot.max())
           
            if False:
                f = open('./point_from_trianle.txt','w')
                indices = np.where(Firescene.flag == 1)
                for i, i_index in enumerate(indices[0]):
                    j_index = indices[1][i]
                    k_index = indices[2][i]
                    f.write("{0:4.2f} {1:4.2f} {2:4.2f}\n".format(x[i_index],y[j_index],z[k_index]))
                f.close()
            
            #np.save('merde_flag' , flag_mm)
        
        else: 
            Firescene.flag = np.load('merde_flag.npy')

        '''
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d') 
        for kk in range(nz):
            for jj in range(ny):
                for ii in range(nx):
                    if Firescene.flag[ii,jj,kk] == 0:
                        continue
                    else:
                        ax.scatter(x[ii],y[jj],z[kk])
        plt.show()
        pdb.set_trace()
        '''

        #filling the gap in beetwen the plane on 2D horizontal slice
        ############################################################
        print('fill up gap in beetween flame sheet...') # call twice to get a more compact volume
        pgy,pgx,pgz = np.meshgrid(y_mesh,x_mesh,z_mesh)
        flag_mm = np.copy(Firescene.flag)

        #create a hull with the known point in the flame
        #and fill it with pt
        # it is done sequentially along the fire front to avoid to fill up all the inside of the ff is ellipsoidal

        flag = np.zeros(pgz.shape)
        #do interpolation per front
        img_, contours,hierarchy  = cv2.findContours(np.array(firefront2D_mask, dtype=np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
        args = []
        all_pts_grid = np.array([pgx.flatten(),pgy.flatten(),pgz.flatten()]).transpose()
        for ic, contour in enumerate(contours):
            polygon =[ tuple( pt[0][::-1] ) for pt in contour ]
            if len(contour)>3:
                img = Image.new('L', firefront2D_mask.shape , 0)
                ImageDraw.Draw(img).polygon(polygon, outline=1, fill=0)
                firefront2D_front_ = np.copy(img).T 
            else: 
                firefront2D_front_ = np.zeros(firefront2D_mask.shape)

            i_loc, j_loc = np.where( (firefront2D_front_ == 1) ) #& (Firescene.flag[:,:,0]>0) )
            if len(i_loc)>3: # if we have a fire front

                tree    = scipy.spatial.cKDTree(list(zip(x_mesh[i_loc], y_mesh[j_loc])))
                distance, inds = tree.query(list(zip(x_mesh[i_loc], y_mesh[j_loc])), k = min([6,len(i_loc)]), distance_upper_bound=ff_flow.flameDepth[np.where(firefront2D_front_ == 1)].max() )
                
                
                try: 
                    inds2 = []
                    for inds_ in inds:
                        inds2.append([])
                        for ii in inds_:
                            inds2[-1].append( Firescene.flag[i_loc[ii],j_loc[ii],0] )
                except: 
                    pdb.set_trace()
                
                for i_pt in range(len(inds2)):    
                    
                    # pts in flame 
                    #condition =[ (inds2[i_pt][iii]!=0) for iii in range(len(inds[i_pt])) ]
                    #condition =[ (inds2[i_pt][iii] in Firescene.flag) & (inds2[i_pt][iii]!=0) for iii in range(len(inds[i_pt])) ]
                    #nbre_triangle_available = len(np.where(condition)[0])
                    tmp = np.array(inds2[i_pt])
                    nbre_triangle_available = np.unique(tmp[np.where( tmp != 0)]).shape[0]
                    if nbre_triangle_available >= 3:
                        args.append([inds2[i_pt], Firescene, all_pts_grid, pgx, pgy, pgz,flag_parallel])
        
        print('{:d} contours found and {:d} pts to use for interpolation'.format(len(contours), len(args)), end='\n')
        #random.shuffle(args)

        if False: #flag_parallel:
            cpus = multiprocessing.cpu_count()
            print('{:d} proc used'.format(cpus))
            # set up a pool to run the parallel processing
            pool = multiprocessing.Pool(processes=cpus)

            # then the map method of pool actually does the parallelisation  
            results = pool.map(func_star_fillupGap, args)
            pool.close()
            pool.join()
            for ii, idx in enumerate(results):
                flag[idx] = 1
        
        else:
            for iii, arg in enumerate(args):    
                print('{:5.2f} %'.format(100.*iii/len(args)), arg[0] , end='\r')
                sys.stdout.flush()
                idx = func_star_fillupGap(arg)
                #index = fillupGap(i_pt, inds, Firescene, pgx, pgy, pgz )
                flag[idx] = 1
                #if len(idx[0])>0: pdb.set_trace()
            print ('',end='\r')

        print('Delaunay interpolation done             ') 
           
        #plt.imshow(flag[:,:,0].T,origin='lower',interpolation='nearest')
        #plt.show()
        #pdb.set_trace()

        #and now interpolate field of Firescene within the convex hull of the flume
        index_pts_in_flame = np.where(flag == 1)
        if len(index_pts_in_flame[0]) > 0 :
            index_pts_know     = np.where( Firescene.flag >= 1)
            index_pts_unknown  = np.where((Firescene.flag  <1) & (flag == 1))
            if len(index_pts_unknown[0]) != 0 :
                for field in Firescene_fields:
                    tmp = Firescene[field][index_pts_know].flatten()
                    xs, ys, zs = pgx[index_pts_know].flatten(),    pgy[index_pts_know].flatten(),    pgz[index_pts_know].flatten()
                    xt, yt, zt = pgx[index_pts_unknown].flatten(), pgy[index_pts_unknown].flatten(), pgz[index_pts_unknown].flatten()

                    try:
                        tree    = scipy.spatial.cKDTree(list(zip(xs, ys, zs)))
                    except ValueError:
                        print('scipy.spatial.cKDTree failed')
                        pdb.set_trace()

                    try:
                        d, inds = tree.query(list(zip(xt, yt, zt)), k = 5)
                    except ValueError:
                        print('tree.query failed')
                        pdb.set_trace()

                    weight = 1.0 / d**2
                    tmp_idw = old_div(np.sum(weight * tmp[inds], axis=1), np.sum(weight, axis=1))
                   
                    #update Firescene with new interpolated field
                    tmp2 = np.array(Firescene[field])
                    tmp2[index_pts_unknown] = tmp_idw
                    Firescene[field] = tmp2


            #finally update flag
            Firescene.flag = flag
        else:
            print('   no interpolation done, no flame found')

        print('after filling up, soot max = ', Firescene.soot.max())
        
        #pdb.set_trace()
        '''
        ax = fig.add_subplot(122, projection='3d')
        for kk in range(nz):
            for jj in range(ny):
                for ii in range(nx):
                    if Firescene.flag[ii,jj,kk] != 1:
                        continue
                    else:
                        ax.scatter(x[ii],y[jj],z[kk])
        plt.show() 
        '''

        #renormalize the quantity of gaz and soot, the call to fill_upgap add extra mass wthin the flame sheet that need to be corrected
        index = np.where(Firescene.flag == 1)
        #for soot
        total_m_soot_now = Firescene.soot[index].sum()
        if total_m_soot_now != 0 :
            correction = old_div(total_m_soot,total_m_soot_now)
            Firescene.soot[index] = Firescene.soot[index] * correction
        #for CO
        total_m_CO_now = Firescene.CO[index].sum()
        if total_m_CO_now != 0 : 
            correction = old_div(total_m_CO,total_m_CO_now)
            Firescene.CO[index] = Firescene.CO[index] * correction
        #for CO2
        total_m_CO2_now = Firescene.CO2[index].sum()
        if total_m_CO2_now != 0 :
            correction = old_div(total_m_CO2,total_m_CO2_now)
            Firescene.CO2[index] = Firescene.CO2[index] * correction

        print('total mass CO2  = {0:4.2f} {1:4.2f}'.format( Firescene.CO2.sum(), total_m_CO2))
        print('total mass CO   = {0:4.2f} {1:4.2f}'.format( Firescene.CO.sum(), total_m_CO))
        print('total mass soot = {0:4.3f} {1:4.3f}'.format( Firescene.soot.sum(), total_m_soot))

        
        #if False: 
        #    plt.figure()
        #    cx = plt.subplot(111, projection='3d')
        #    
        #    for kk in range(nz):
        #        for jj in range(ny):
        #            for ii in range(nx):
        #                if Firescene.flag[ii,jj,kk] != 1:
        #                    continue
        #                cx.scatter(x[ii],y[jj],z[kk],c='r')
        #
        #    plt.show()

    #set up the Temperature of the ground
    #########################################
    print('setup grd temperature ...')
    Firescene.Temp_grd = T_ambient
    if flag_model_Temp_grd == 'na':
        tmp = Firescene.Temp_veg[:,:,0]
        idx_below_veg = np.where(tmp >  T_ambient)
        idx_clear_veg = np.where(tmp <= T_ambient)
        Temp_grd_0 = np.zeros(tmp.shape)
        Temp_grd_0[idx_below_veg] =  tmp[idx_below_veg]
        Temp_grd_0[idx_clear_veg] =  T_ambient
        Firescene.Temp_grd[:,:,0] = Temp_grd_0
   
        #plt.imshow(Firescene.Temp_grd[:,:,0])
        #plt.colorbar()
        #plt.show()
        #pdb.set_trace()

    elif flag_model_Temp_grd == 'rose':
        
        xxx = []; ttt = []
        index_plot = np.where(mask_plot == 2)
        for i, [idx_plot_i,idx_plot_j] in enumerate(zip(index_plot[0],index_plot[1])):
            
            time_since_ff = time_ff - ArrivalTime[idx_plot_i,idx_plot_j]
            if (time_since_ff > 0):
           
                #get max of Veg of gas
                Firescene.Temp_grd[idx_plot_i,idx_plot_j,0] = max([Firescene.Temp_veg[idx_plot_i,idx_plot_j,0],Firescene.Temp[idx_plot_i,idx_plot_j,0]])

                Temp_init = Firescene.Temp_grd[idx_plot_i,idx_plot_j,0]
                Delta_rad_grd    = grdTemp_rose(time_since_ff,inputConfig.params_3DFS['burn_name']) * ( 1 + .5 * random.random() )  
                temperature_cell = (Firescene.Temp_grd[idx_plot_i,idx_plot_j,0]**4 + Delta_rad_grd**4)**(1./4)
                Firescene.Temp_grd[idx_plot_i,idx_plot_j,0] = temperature_cell

                xxx.append(time_since_ff)
                ttt.append(Delta_rad_grd)

        if False:
            plt.figure()
            plt.imshow(np.ma.masked_where(mask_plot<2,Firescene.Temp_grd[:,:,0]),interpolation='nearest')
            plt.colorbar()
            plt.title('Temp_grd') 
            plt.figure()
            plt.scatter(xxx,ttt)

            plt.show()

    else:
        print('no entry for flag_model_Temp_grd: ', flag_model_Temp_grd)
        pdb.set_trace()


    '''
    to be added
    '''
    #add atmospheric scene if present
    #################################
    flag_addAtm = False
    if False: #(atmScene is not None) :   # this is not done here now but Directly in DART dao
        flag_addAtm = True
        print ('add AtmScene to Firescene, ...  ')
        print ('######## NEED TO IMPROVE GRID MATCH BETWEEN FIRE AND ATM, for now only H20 is added, no aerosol absorption')
        idx_aerosol = np.where( (atmScene.tracer > 1.e-2 ) & (Firescene.flag[:,:,:] !=1) )
        #set up flag
        Firescene.flag_aerosol[idx_aerosol] = 1
        #set Temperature
        Firescene.Temp[idx_aerosol]    = atmScene.temp[idx_aerosol]
        #set concentration
        #Firescene.aerosol[idx_aerosol] = atmScene.tracer[idx_aerosol]
        Firescene.H2O[idx_aerosol]     = atmScene.H2O[idx_aerosol]

    if (Firescene.Temp.std() < 1.) & (atmScene is not None): # assume no fire model, so get temperature from atm model
        idx_temp_neg = np.where(atmScene.temp < 0)
        atmScene.temp[ idx_temp_neg ] = T_ambient # correct for missing temperature
        Firescene.Temp = atmScene.temp 
            
    # compute absorption coefficient
    ################################

    #for soot, we outpout only fraction volume ratio, kappa is later computer using Atreaya or Poitou formulation, kappa = 5.5/lambda_MIR x fv
    index = np.where(Firescene.soot > 0)
    Firescene.fv =  old_div(Firescene.soot,RHO_SOOT)

    #for vegetation  
    index   = np.where(Firescene.Temp_veg > 0)
    Vcell = dx*dy*dz
    for i,j,k in zip(index[0],index[1],index[2]):
        Firescene.kappa_veg[i,j,k] = old_div(0.25 * veg_map.sv[i,j] * (old_div(veg_mass[i,j,k],Vcell)), veg_map.density[i,j])
        Firescene.MassDry[i,j,k]   = veg_mass[i,j,k]
        #char is kept to zeros for now
    #for aerosol
    if flag_addAtm:
        Firescene.fv_aerosol =  old_div(Firescene.aerosol,RHO_SOOT)   # this is probably wrong, to check please
        

    if flag_txt: 
    # dump txt file
        #--------------
        f = open(os.path.join(outputDir,'fs_xyz_dimension.txt'),'w')
        f.write("{0:4d} {1:4d} {2:4d} \n".format(x_mesh.shape[0],y_mesh.shape[0],z_mesh.shape[0]))
        f.write("\n".join(" ".join(map(str, kk)) for kk in (x_mesh,y_mesh,z_mesh)))
        f.close()
        dump3DArray(os.path.join(outputDir,'fs_T.txt'),   Firescene.Temp[:,:,:])
        dump3DArray(os.path.join(outputDir,'fs_CO2.txt'), Firescene.CO2[:,:,:])
        dump3DArray(os.path.join(outputDir,'fs_CO.txt'),  Firescene.CO[:,:,:])
        dump3DArray(os.path.join(outputDir,'fs_soot.txt'),Firescene.soot[:,:,:])

    
    if flag_netcdf: 
    # dump netcdf file
    #------------------
        outputDir = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/DART_maket/' 
                                                                    # simulations/t_{:03d}_{:02d}_s'.\
                                                                    #format(*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])+'/'
        if not os.path.isdir(outputDir):
            ensure_dir(outputDir)
        
        dart_tools.dump_netcdf(outputDir,name_simu,x_mesh,y_mesh,z_mesh,Firescene,time_ff,flag_write=flag_write_netcdf)

        if (atmScene is not None):
            dxA, dyA, dzA = atmScene.xc[1,1,1]-atmScene.xc[0,0,0], atmScene.yc[1,1,1]-atmScene.yc[0,0,0], atmScene.zc[1,1,1]-atmScene.zc[0,0,0] 
            dart_tools.dump_netcdf_atm(outputDir, name_simu, atmScene.xc[:,0,0]-dxA/2,
                                                             atmScene.yc[0,:,0]-dyA/2, 
                                                             atmScene.zc[0,0,:]-dzA/2,
                                                             atmScene, time_ff, flag_write=flag_write_netcdf)
        #pdb.set_trace()

    return x_mesh,y_mesh,z_mesh,Firescene


################################################################
def dump_dart_xml(inputConfig,time_ff,time_ff00,i_time,name_simu,dx,dy,dz,xs,ys,zs,Firescene,T_ambient,cameraInfo, flag_parallel, flag_set_up_box4_RadFlux=False, flag_test_geo = False):

    nx,ny,nz = Firescene.shape
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc']

    # dump plot.xml and temperatures.txt needed in DART
    #--------------------------------------------------
    outputDir = root_postproc + '/DART_maket/'
    if not os.path.isdir(outputDir):
        ensure_dir(outputDir)
   
    DARTimageflag = '{:s}_'.format(inputConfig.params_DART['dart_config_bands']) \
                    if ('dart_config_bands' in inputConfig.params_DART.keys()) else ''
    
    if flag_set_up_box4_RadFlux:
        outputDir = root_postproc + \
                '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s_sens_box/'.\
                                                                    format(DARTimageflag,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1] )     
    else:
        if inputConfig.params_DART['flag_run_sensitivity']:
            suffix = '_sens'
        else:
            suffix = ''
        outputDir = root_postproc + \
                '/DART_maket/simulations/{:s}t_{:03d}_{:02d}_s'.\
                                                                    format(DARTimageflag,*np.array(math.modf(round(time_ff,2))*np.array([100,1]),dtype=np.int)[::-1])+suffix+'/' 
    ensure_dir(outputDir)
    
    print('dump xml files and temperature.txt needed by DART in dir=',outputDir)
    dart_tools.dump_dart_xml(inputConfig, root_postproc, name_simu,time_ff,time_ff00,i_time,nx,ny,nz,dx,dy,dz,xs,ys,zs,Firescene,outputDir,flag_parallel,\
                             getFRP=flag_set_up_box4_RadFlux,cameraInfo=cameraInfo,T_ambient=T_ambient, flag_test_geo=flag_test_geo)

    return 0


##############################################
def camera_on_hemisphere(inputConfig,diag_res_cte,zmesh):

    dx_diag, dy_diag = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]

    #define cameraInfo output
    nbre_view = inputConfig.params_DART['run_sensitivity_nbre_view']
    nx,ny = diag_res_cte.shape
    #resolutions  = inputConfig.params_DART['flag_run_sensitivity_resolution_range']
    resolutions  = [1] # camera are not dealing with resolution in DART
    nbre_distance = len(resolutions) 

    pi = math.pi
    nPhi   = int(round(np.sqrt(nbre_view*2),0))
    phi = np.linspace(0,2*pi,nPhi+1)[:-1]
    
    nTheta = max([2,int(old_div(1.*nbre_view, nPhi))])
    Lyx = min([diag_res_cte.grid_e[-1,0]-diag_res_cte.grid_e[0,0] + dx_diag, 
               diag_res_cte.grid_n[0,-1]-diag_res_cte.grid_n[0,0] + dy_diag]) 
    thetaMax = np.radians(60.)
    theta = np.linspace(0,thetaMax,nTheta+1)
    
    distance_2_Center_init =  zmesh.max() - dx_diag*.01
    if inputConfig.params_DART['run_sensitivity_camType'] == 'pinhole':
        distance_2_Center_init = inputConfig.params_DART['run_sensitivity_pinholeDistToCenter']

    #define location relative to the center of the maket centerMaket 
    originMaket = np.array([diag_res_cte.grid_e[0,0],diag_res_cte.grid_n[0,0],0])
    centerMaket = np.array([diag_res_cte.grid_e[old_div(nx,2),old_div(ny,2)],diag_res_cte.grid_n[old_div(nx,2),old_div(ny,2)],0])
    centerMaket -= originMaket # in DART reference 
    loc = []; phiTheta = []; dist = []

    for i_reso in range(nbre_distance):
        distance_2_Center = distance_2_Center_init * resolutions[i_reso]
        for i_theta in range(nTheta):
            for i_phi in range(nPhi):
                if theta[i_theta] == 0:
                    phi_ = 0
                else:
                    phi_ = phi[i_phi]

                loc.append(np.array([ distance_2_Center * np.sin(theta[i_theta]) * np.cos(phi_), 
                                      distance_2_Center * np.sin(theta[i_theta]) * np.sin(phi_),
                                      distance_2_Center * np.cos(theta[i_theta])               ]))
                phiTheta.append([phi_,theta[i_theta]])
                dist.append(distance_2_Center)
                if theta[i_theta] == 0:
                    break
   
    #create cameraInfo
    nbre_cam = len(loc)
    item= (0,0,0,0,0,0,0,0,0,0,'pinhole',0,0,0,0,0)
    cameraInfo = np.array([item]*nbre_cam,dtype=np.dtype([('x',float),('y',float),('z',float),\
                                                   ('phi',float),('theta',float),('rot_intr',float),('sizeX',float),('sizeY',float), \
                                                   ('imgWidth',float), ('imgHeight', float),\
                                                   ('type','<20U' ), ('focal',float),('fov',float),('nx',float),('ny',float), ('estimatedPixelSize',float)]))
    cameraInfo = cameraInfo.view(np.recarray)

    #if diag_res_cte.plotMask.max() == 0: 
    #    idx_plot = np.where(diag_res_cte.plotMask == 0)
    #else:
    #    idx_plot = np.where(diag_res_cte.plotMask == 2)
    #plot_center = np.array([diag_res_cte.grid_e[idx_plot].mean(), diag_res_cte.grid_n[idx_plot].mean(),0])
   
    #i_image = np.where(np.array(inputConfig.params_DART['image_info_conf_file']) == 'forSensitivity')[0][0]
    #if inputConfig.params_DART['image_info_conf_file'][i_image] in inputConfig.params_DART.keys():
    #    camera_params_info =  inputConfig.params_DART[inputConfig.params_DART['image_info_conf_file'][i_image]]
    #else:
    #    camera_params_info = np.load('../data_static/CameraInfo/camera_params_info_'+\
    #                                         inputConfig.params_DART['image_info_conf_file'][i_image]+\
    #                                         '.npy', allow_pickle=True)[0]
    #nx__ = camera_params_info['nx']; ny__ = camera_params_info['ny']; fov = camera_params_info['lens'] 
    
    for i_cam in range(nbre_cam):
       
        if inputConfig.params_DART['run_sensitivity_camType'] == 'InsideSensor': 
            cameraInfo.type[i_cam] = 'insideScenePinHole'
            
            cameraInfo.x[i_cam], cameraInfo.y[i_cam], cameraInfo.z[i_cam] = loc[i_cam] + centerMaket #+ .5*np.array([dx_diag, dy_diag,0])
            
            azimuthAngle = (phiTheta[i_cam][0]+pi) 
            if azimuthAngle > 2*pi: 
                azimuthAngle -= 2*pi
            azimuthAngle = azimuthAngle * 180/pi
            cameraInfo.phi[i_cam] = azimuthAngle

            zenith = pi - phiTheta[i_cam][1]
            cameraInfo.theta[i_cam] = zenith * 180. / pi
            cameraInfo.rot_intr[i_cam] = 0.

            pixel_size =  dx_diag
            #nx__ = int(int( Lyx/pixel_size +1 )/2 * 2)
            #ny__ = int(int( Lyx/pixel_size +1 )/2 * 2)
            nx__ = int(int( np.round(Lyx/pixel_size +1,0) )/2) * 2
            ny__ = int(int( np.round(Lyx/pixel_size +1,0) )/2) * 2

            cameraInfo.sizeX[i_cam]  = nx__
            cameraInfo.sizeY[i_cam]  = ny__
           
            distance_2_plotCenter = np.sqrt( ((np.array([cameraInfo.x[i_cam],cameraInfo.y[i_cam],cameraInfo.z[i_cam]]) - centerMaket)**2).sum())
            fov = old_div( 2* math.atan(pixel_size * nx__ /2 /distance_2_plotCenter) * 180, math.pi)
            cameraInfo.fov[i_cam] = fov
          
            cameraInfo.focal[i_cam] = 0.1
            cameraInfo.imgWidth[i_cam]  = 2. * np.tan( fov*math.pi/180. / 2. ) * cameraInfo.focal[i_cam]
            cameraInfo.imgHeight[i_cam] = 1.*ny__/nx__ * cameraInfo.imgWidth[i_cam]

            
            ifov = fov / nx__
            cameraInfo.estimatedPixelSize[i_cam] = 2 * distance_2_plotCenter * np.tan(ifov/2*pi/180)

        elif inputConfig.params_DART['run_sensitivity_camType'] == 'pinhole':
            
            cameraInfo.type[i_cam] = 'pinhole'

            cameraInfo.x[i_cam], cameraInfo.y[i_cam], cameraInfo.z[i_cam] = loc[i_cam] + centerMaket + .5*np.array([dx_diag, dy_diag,0]) + 0.001*np.array( [dx_diag, dy_diag,0])
            
            azimuthAngle = phiTheta[i_cam][0] * 180. / pi
            if azimuthAngle >= 360:
                azimuthAngle = azimuthAngle - 360
            cameraInfo.phi[i_cam] = azimuthAngle
            cameraInfo.theta[i_cam] = phiTheta[i_cam][1]* 180. / pi
            cameraInfo.rot_intr[i_cam] = 0.

            pixel_size =   dx_diag
            #nx__ = int(int( Lyx/pixel_size  )/2 * 2)
            #ny__ = int(int( Lyx/pixel_size  )/2 * 2)
            nx__ = int(int( np.round(Lyx/pixel_size +1,0) )/2) * 2
            ny__ = int(int( np.round(Lyx/pixel_size +1,0) )/2) * 2

            cameraInfo.nx[i_cam] = nx__ 
            cameraInfo.ny[i_cam] = ny__
            
            distance_2_plotCenter = np.sqrt( ((np.array([cameraInfo.x[i_cam],cameraInfo.y[i_cam],cameraInfo.z[i_cam]]) - centerMaket)**2).sum())
            fov = old_div( 2* math.atan(pixel_size * nx__ /2 /distance_2_plotCenter) * 180, math.pi)
            cameraInfo.fov[i_cam] = fov
            
    #add correction on theta
    cameraInfo_theta_max = cameraInfo.theta.max()
    for i_cam in range(nbre_cam):
        #print( cameraInfo.theta[i_cam], end=' ')
        if (cameraInfo.theta[i_cam] != 0) & (not(inputConfig.params_sensAna['flag_test_isotropie_on_homogene_plot'])):
            cameraInfo.theta[i_cam] +=   .8 * ( fov/2 - inputConfig.params_DART['run_sensitivity_extraZenithAngle']) * ( cameraInfo.theta[i_cam]/ cameraInfo_theta_max ) 

        #print( cameraInfo.theta[i_cam], cameraInfo.nx[i_cam], cameraInfo.ny[i_cam] )

    if False:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        for i_cam in range(nbre_cam):
            ax.scatter(cameraInfo.x[i_cam],cameraInfo.y[i_cam],cameraInfo.z[i_cam])
        fig.savefig('./merde.png')
        plt.close()
        pdb.set_trace()


    return cameraInfo
