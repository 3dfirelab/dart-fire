from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
import numpy as np 
import importlib
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
import cv2
import pdb
import asciitable
import sys

#homebrewed 
#import fireScene2D as fS2D
sys.path.append('./tools/')
import georefircam_tools as tools
import tools_orthoIrCam as toolsORC

######################################################
def load_time_info_vis(image_info_file):
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(image_info_file)
    name_ = np.array(data['col1'])
    time_ = np.array(data['col2'])
    return name_, time_


######################################################
#def shrink_average(data, rows, cols):
#    return ((data.reshape(rows, data.shape[0]/rows, cols, data.shape[1]/cols).sum(axis=1)/(data.shape[0]/rows)).sum(axis=2)/(data.shape[1]/cols))

######################################################
def create_mask_map_obs(inputConfig, z_mesh, diag_res_cte, flag_plot=False):

    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 

    dirData = root_postproc + inputConfig.params_2DFS['dir_MIR'] + '/'
    #high_res_cte = np.load(dirData+inputConfig.params_2DFS['cameraName']+'_workArray_high_res_cte.npy')
    #high_res_cte = high_res_cte.view(np.recarray)
    
    #diag_res_cte = np.load(dirData+inputConfig.params_2DFS['cameraName']+'_workArray_diag_res_cte.npy')
    #diag_res_cte = diag_res_cte.view(np.recarray)
    
    total_fuel_load = inputConfig.params_veg['total_fuel_load'] # .2654 #kg/m2
    #range of gray_scale value for different veg type
    fuel_type = []; fuel_height = []
    for i_spec in range(inputConfig.params_veg['nbre_species']):
        fuel_type.append(inputConfig.params_veg['gray_scale'][i_spec])
        fuel_height.append(inputConfig.params_veg['fuelDepth'][i_spec]) # [-999,denseGrass_heigt,lightGrass_heigt]
    
    if inputConfig.params_veg['nbre_species'] == 1.:  # we have only one species
        #create an image with one species 
        gray_img = np.zeros(diag_res_cte.shape)
        idx_plot = np.where(diag_res_cte.plotMask == 2)
        gray_img[idx_plot] = 0.5

    else:
        #load ref image
        ######################
        dirData = root_postproc + inputConfig.params_2DFS['dir_vis'] + '/'
        '''
        #get time of ref image
        image_info_file = root_postproc + inputConfig.params_2DFS['dir_vis'][:-1] + '/Raw/filename_time.npy'
        infoRaw = np.load(image_info_file,  allow_pickle=True, encoding='latin1')
        infoRaw = infoRaw.view(np.recarray)
        time_ref_img = infoRaw.time[np.where(infoRaw.name == inputConfig.params_2DFS['vis_image_ref'].encode('utf-8'))[0][0]]
        
        #get the georeference frame for the reference frame
        image_info_file = root_postproc + inputConfig.params_2DFS['dir_vis'][:-1] + '/filename_time.npy'
        infoGeo = np.load(image_info_file,  allow_pickle=True, encoding='latin1')   
        
        Ref_image = dirData + infoGeo.name[np.where(infoGeo.time_ == time_ref_img)[0][0]]
        ref_img = cv2.transpose(cv2.flip(cv2.imread(Ref_image),0))
        '''
        ref_img = np.load(dirData+inputConfig.params_2DFS['fire_name']+'refVisibleView.npy')
        #convert to gray scale
        gray_img_highres = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        gray_img = toolsORC.downgrade_resolution_4nadir(gray_img_highres, diag_res_cte.shape, flag_interpolation='average')

    #load grid and plot mask
    ######################
    idx_plot = np.where(diag_res_cte.plotMask ==2)
    dx_diag_res,dy_diag_res = diag_res_cte.grid_e[1,1]-diag_res_cte.grid_e[0,0], diag_res_cte.grid_n[1,1]-diag_res_cte.grid_n[0,0]
    plot_area = len(idx_plot[0])* dx_diag_res * dy_diag_res
    ##and create vertical mesh for fireScene3D
    #z_mesh = np.arange(0,inputConfig.params_3DFS['Lz']+inputConfig.params_3DFS['dz'],inputConfig.params_3DFS['dz'])

 
    #plot histpgram of the gray scale image
    ######################
    if (flag_plot) & (inputConfig.params_veg['nbre_species'] != 1.): 
        #plt.figure()
        #ax = plt.subplot(121)
        #plt.imshow(gray_img_highres.T,origin='lower')
        #ax = plt.subplot(122)
        #plt.imshow(gray_img.T,origin='lower')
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
        mpl.rcParams['figure.subplot.left'] = .02
        mpl.rcParams['figure.subplot.right'] = .98
        mpl.rcParams['figure.subplot.top'] = .96
        mpl.rcParams['figure.subplot.bottom'] = .15
        mpl.rcParams['figure.subplot.hspace'] = 0.1
        mpl.rcParams['figure.subplot.wspace'] = 0.18
        fig = plt.figure(figsize=(12,5))
        hist = np.histogram(gray_img[idx_plot].flatten(),bins=50)
        hist_hr = np.histogram(gray_img_highres[idx_plot].flatten(),bins=50)
        ax = plt.subplot(122)
        ax.bar(hist[1][:-1],hist[0],color='k')
        #ax.bar(hist_hr[1][:-1],hist_hr[0],color='k')
        ax.set_yscale('log',nonpositive='clip')
        ax.set_ylim(1,hist[0].max()*1.1)
        ax.fill_betweenx([1,hist[0].max()*1.1],fuel_type[0][0],fuel_type[0][1],color='.01',alpha=.5)
        ax.fill_betweenx([1,hist[0].max()*1.1],fuel_type[1][0],fuel_type[1][1],color='.5',alpha=.5)
        ax.fill_betweenx([1,hist[0].max()*1.1],fuel_type[2][0],fuel_type[2][1],color='.8',alpha=.5)

        ax.set_xlabel('pixel value')
        ax.set_ylabel('number of pixel')

        ax = plt.subplot(121)
        ax.imshow(np.ma.masked_where(diag_res_cte.plotMask !=2, gray_img).T,origin='lower',interpolation='nearest',cmap=cm.Greys_r,\
                  extent=(0,diag_res_cte.shape[0],0,diag_res_cte.shape[1]))
        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_axis_off()
        ax.axes.set_aspect('equal')
        ax.set_title('georeferenced visivble image \n gray scale',y=.8,horizontalalignment='center', verticalalignment='bottom')
        
        fig.savefig(root_postproc+inputConfig.params_2DFS['fire_name'] +'Fuel_vis_grayScale_histogram.png')
        plt.close(fig)

        '''
        data = gray_img
        def format_coord(x, y):
            numrows, numcols = data.shape
            col = int(y)
            row = int(x)
            if col>=0 and col<numcols and row>=0 and row<numrows:
                z = data[row,col]
                return 'x=%d, y=%d, z=%5.3f'%(x, y, z)
            else:
                return 'x=%d, y=%d'%(x, y)
        ax.format_coord = format_coord
        '''
    
    #create fuel map (2D) and estimate fueld load per veg type
    ######################
    #fuelMap  = np.zeros(gray_img.shape,dtype=np.int)
    fuelMap = np.zeros(gray_img.shape,dtype=np.dtype([('species',np.int),('load',np.float),('sv',np.float),('density',np.float),('height',np.float),('temperature',np.float)]))
    fuelMap = fuelMap.view(np.recarray)

    for i, range_fuel in enumerate(fuel_type):
        idx = np.where( (gray_img>=range_fuel[0] ) & (gray_img<range_fuel[1]) & (diag_res_cte.plotMask ==2) )     
        fuelMap.species[idx] = i + 1
  
    if flag_plot : 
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
        mpl.rcParams['figure.subplot.left'] = .02
        mpl.rcParams['figure.subplot.right'] = .98
        mpl.rcParams['figure.subplot.top'] = .9
        mpl.rcParams['figure.subplot.bottom'] = .15
        mpl.rcParams['figure.subplot.hspace'] = 0.1
        mpl.rcParams['figure.subplot.wspace'] = 0.18
        fig = plt.figure(figsize=(8,5))
        ax = plt.subplot(111)
        
        cmap = mpl.colors.ListedColormap(['blue','black', 'brown', 'green'])
        bounds=[-.5,.5,1.5,2.5,3.5]
        norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
        
        im = ax.imshow(np.ma.masked_where(diag_res_cte.plotMask ==0, fuelMap.species).T,origin='lower',interpolation='nearest',\
                  extent=(0,diag_res_cte.shape[0],0,diag_res_cte.shape[1]),cmap=cmap, norm=norm)
        
        idx = np.where(diag_res_cte.plotMask==2)
        ax.set_xlim(idx[0].min()-1,idx[0].max()+1)
        ax.set_ylim(idx[1].min()-1,idx[1].max()+1)
        ax.axes.set_aspect('equal')
        ax.set_title('vegetation mask',horizontalalignment='center', verticalalignment='bottom')


        cbaxes = fig.add_axes([.1, 0.08, .8, 0.03])
        cbar = fig.colorbar(im ,cax = cbaxes,orientation='horizontal',ticks=[0,1,2,3])
        cbar.ax.set_xticklabels(['road', 'tree/shrubs', 'dense grass', 'light grass'])# horizontal colorbar
        
        ax.set_axis_off()

        fig.savefig(root_postproc+inputConfig.params_2DFS['fire_name'] +'Fuel_mask.png')
        plt.close(fig)

    #compute fuel load
    total_mass = total_fuel_load * plot_area

    # tree and shrub are not in the total fuel load
    
    area_spec = []
    for i_spec in range(inputConfig.params_veg['nbre_species']):
        area_spec.append(len(np.where((fuelMap.species == i_spec+1) & (diag_res_cte.plotMask ==2))[0]) * dx_diag_res * dy_diag_res)

    print('check area calculation (=1, ok) :', old_div(np.array(area_spec).sum(), plot_area))

    sum_fuel_load = old_div(total_mass, np.array(np.array(area_spec)*np.array(inputConfig.params_veg['ratio_fuel_density'])).sum())
    fuel_load_spec = []
    for i_spec in range(inputConfig.params_veg['nbre_species']):
       fuel_load_spec.append(inputConfig.params_veg['ratio_fuel_density'][i_spec]*sum_fuel_load) 

    print('fuel load per spec:')
    for i_spec in range(inputConfig.params_veg['nbre_species']):
        print('  ', i_spec, fuel_load_spec[i_spec])
    
    idx = np.where(fuelMap.species>0)
    for i,j in zip(idx[0],idx[1]): 
        fuelMap.load[i,j]         = fuel_load_spec[fuelMap.species[i,j]-1]
        fuelMap.sv[i,j]           = inputConfig.params_veg['sv'][fuelMap.species[i,j]-1]
        fuelMap.density[i,j]      = inputConfig.params_veg['D'][fuelMap.species[i,j]-1]
        fuelMap.height[i,j]       = inputConfig.params_veg['fuelDepth'][fuelMap.species[i,j]-1]
        fuelMap.temperature[i,j]  = inputConfig.params_veg['Temperature_veg'][fuelMap.species[i,j]-1] + 273

    #create 3D fuel Mask
    ######################
    fuelMask = np.zeros([gray_img.shape[0],gray_img.shape[1],z_mesh.shape[0]]) # 3D
   
    idx = np.where(fuelMap.load > 0)
    for i,j in zip(idx[0],idx[1]):
        idz = np.where((z_mesh >=0) & (z_mesh<=fuelMap.height[i,j]) )
        fuelMask[i,j,idz] = 1

    #plt.figure()
    #ax = plt.subplot(211)
    #ax.imshow(fuelMask[:,:,0].T,origin='lower')
    #ax = plt.subplot(212)
    #ax.imshow(fuelMask[:,:,1].T,origin='lower')
    #plt.figure()
    #plt.imshow(fuelMap.height.T,origin='lower',vmin=0)
    #plt.show()
    #pdb.set_trace()

    return fuelMask, fuelMap


######################################################
def create_mask_map(flag_model_obs, inputConfig, z_mesh, diag_res_cte, flag_plot=False):

    if flag_model_obs == 'Obs':
        return create_mask_map_obs(inputConfig, z_mesh, diag_res_cte, flag_plot=flag_plot)
    
    elif flag_model_obs == 'Model':
        
        #root_postproc = inputConfig.params_model['output_dir'] + '2DFire/'
        #diag_res_cte = np.load(root_postproc+inputConfig.params_2DFS['cameraName']+'_workArray_diag_res_cte.npy')
        #diag_res_cte = diag_res_cte.view(np.recarray)
        
        #z_mesh = np.arange(0,inputConfig.params_3DFS['Lz']+inputConfig.params_3DFS['dz'],inputConfig.params_3DFS['dz'])

        fuelMap = np.zeros(diag_res_cte.shape,dtype=np.dtype([('species',np.int),('load',np.float),('sv',np.float),\
                                                              ('density',np.float),('height',np.float),('temperature',np.float)]))
        fuelMap = fuelMap.view(np.recarray)
        idx = np.where(diag_res_cte.plotMask == 2)
        fuelMap.species[idx] =  1  # only one species
        for i,j in zip(idx[0],idx[1]): 
            fuelMap.sv[i,j]      = inputConfig.params_veg['sv'][fuelMap.species[i,j]-1]
            fuelMap.density[i,j] = inputConfig.params_veg['D'][fuelMap.species[i,j]-1]
            try: 
                fuelMap.load[i,j]    = inputConfig.params_veg['fuelLoad'][fuelMap.species[i,j]-1]
            except KeyError:
                fuelMap.load[i,j]    = -99.
            try : 
                fuelMap.height[i,j]  = inputConfig.params_veg['fuelDepth'][fuelMap.species[i,j]-1]
            except KeyError:
                fuelMap.height[i,j]  = -99.
            try : 
                fuelMap.temperature[i,j]  = inputConfig.params_veg['Temperature_veg'][fuelMap.species[i,j]-1]
            except KeyError:
                fuelMap.temperature[i,j]  = -99.



        fuelMask = np.zeros([diag_res_cte.shape[0],diag_res_cte.shape[1],z_mesh.shape[0]]) # 3D
        idx = np.where(diag_res_cte.plotMask == 2)
        for i,j in zip(idx[0],idx[1]):
            idz = np.where((z_mesh >=0) & (z_mesh<= fuelMap.height[i,j]) )
            fuelMask[i,j,idz] = 1

        return fuelMask, fuelMap

    else:
        print('')
        print('issue')
        print('')
        pdb.set_trace()
    

######################################################
if __name__ == '__main__':
######################################################

    FireName = 'knp14_skukuza6'     
    inputConfig = importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_params_'+FireName+'.py').load_module()

    fuelMask, fuelMap = create_mask_map(inputConfig, flag_plot=True)
