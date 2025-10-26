params_run ={# flag that control the driver  
            'flag_process_vis_image'  : False,
            'flag_cornerFire_tracker':  False,  # not needed here
            'flag_2DfireScene':         False,
            'flag_AtmScene'   :         False, # control MNH 
            'flag_3DfireScene':         False,
            'flag_RTE_model':           'DART', # = DART | SRTE39
            'flag_run_RTE_model':       True,
            'flag_process_DART_output': True,
            'flag_plot_DART_output':    True,
            #
            'flag_only_Georef':         False,
            }


params_cte = {'frp_to_HRR_ratio': 0.1,
              'chf_to_HRR_ratio': 0.8,
              'FI_correction_factor' : 3,
              'heatOfCombustion': 20e3, # kJ/kg
              }

params_model = {'Atm_model_name'         : 'MesoNH', # = MesoNH| FDS
                'onlyAtm'                : True,
                'removeGas'              : False,
                'input_dir'              : '/mnt/data/MNH/FireFlux/Data/',
                'output_dir'             : '/mnt/data/MNH/FireFlux/Postproc/',
                'mesoNH_dir'     : 'MesoNH/',
                'mesoNH_time'     : 'CORTE.1.TEST1.time.txt',
                'plotmask_file'   : 'case.nc',
                'arrivalTime_file': 'ForeFire_ArrivalTime/bmap.vtk', # come from raw bmap.vti converted to vtk with paraview
                'dir_ForeFire_ff' : 'ForeFire/',
                'dxy': [1,1],  # resolution of the 2D firescene
                'residenceTime': 25., #30, #s
                'max_bckgrd_H': 2., # max background sensible heat kW/m2
                'height_wind_measure': 1.,} 


params_2DFS = {#misc
              

              'dataInputType': 'model',
              'fire_name'      : 'fireflux',
              'fire_date'      : 'na',
              #dir
              'root'           : '/mnt/data/MNH/FireFlux/',
              'root_data_in'   : '',
              'dir_postproc'   : '',
              'dir_MIR'        : '2DFire',
              'dir_gps'        : 'na',
              'dir_vis'        : 'na',
              #location file and grid info
              'flag_cf_format' : 'na',   # or textFile_latlong
              'cf_file'        : 'na', # corner plot here, missing corner fire.
              'contour_file'   : 'na', # use Point in cfFile
              'grid_resolution': -999,  # if na estimated from the distance of the camera to the plot
              'grid_size'      : -999.,  # m -- need to remove the plotMask in dir_postproc to apply change
              #visible image
              'vis_image_videoName'  : 'na',
              'flag_extract_image_from_video': False,
              'ask_for_pixel_Plotcorner': 'na',
              'flag_geo_vis_restart': False, #if True do not remove previous file
              'vis_image_ref'        : 'na', #skukuza6 'GOPR2875.JPG'
              'vis_mir_timeShift'    :  'na', # in second >0 if the nadir camera in advance
              #camera info
              'cameraLocation_file': 'na',
              'lens'               : -999, 
              'cameraLocation'     : 'na',
              'flag_use_old_list_frame_ok' : False,
              'filter_on'          : False, 
              'filter_first_last_frame'   : ['na','na'], #if all ['all','na'], otherwise [first frame, last frame ] number 
              #diag parameters
              'T_arrivalTime' : 600,    
              'T_residenseTime_min_max': [700,750],
              'flame_depth_method': 'na', #Visible or MIRcam
              'T_flameDepth': 'na' ,
              'roi_window'    : -999,    # 20
              #diag product characteristic
              'scaling_ratio_res': -999,  #scaling ratio resolution (integer, dx/f): multiple of 16, 8, 4, or 2
              'time_resolution'  : -999,
              #for plotting:
              'levels_Temp' : [600, 700, 800, 900],
              'ros_legend'  : 2.0, 
              'ros_color'  : 'w', 
              #flag
              'flag_plot_2dfs_diag'            : False,
              'flag_do_georef'                 : False,
              'flag_create_mir_animation'      : False,
              'flag_compute_resid_Arri_Time'   : False,
              'flag_extract_diag'              : False,
              'flag_compute_flame_depth_FI_vis': False,
              'flag_timeSeries'                : False,
              'flag_overlay_mir_vis'           : False
              }


params_3DFS = {#output
               'flag_netcdf'    : True,    
               # misc
               'time_analysis': [45820,46060], #[46060,46200,46340,46580],
               'Lz'           : 20.0,  # m
               'dz'           : 0.2,   # m
               'scaling_ratio_3Dfs'          : 1.,   # 1. to keep same as in firescene2D or a multiple of 16, 8, 4, or 2               
               'T_ambient'    : 17.7,  # Celcius
               
               #3D flame model
               'flag_model_Fl'   : 'wotton', # rose or wotton
               'flag_model_Tprof': 'wotton', # rose or wotton
               #Vegetation degradation
               'FRE2Mass': .47,
               'flag_model_Temp_veg': 'gaussian', #  rose or gaussian
               'flag_model_Temp_grd': 'na', #  rose or 'na'
               'burn_name': '172', #required if flag_model_Temp_veg == rose 
               #supplementary dir
               'dir_output'      : '3DFire/',
               'dir_wind_measure': None,
               #wind data
               'wind_files' : None,
               'wind_var'   : None,
               'cte_wind'   : [ 'na', 'na'],
               #test flag in dao
               'GrdAmbientT': False,  
               'removeFlame': False,  
               'removeVeg': False, 
               'removeAtm': False, 
              }


params_veg =  {#vegetation
               'nbre_species':1,
               'gray_scale': ['na'], # range of each species in the grayscale image. here tree_shrub, dense grass, light grass
               'sv'         :[5.e3], # m-1
               'bulkD'      :['na'], 
               'D'          :[400.], # kg/m3
               'fuelLoad'  :[1.08],  # kg/m2
               'fuelDepth' :[0.75] ,  # m
               'moisture'  :[0.09],  # -
               'fuelWidth' :['na'],
               'fuelLenght':['na'],
               'Temperature_veg'     :[20], # celcius
               'total_fuel_load': 'na', #kg/m2
               'ratio_fuel_density': [1.], # - # same as ratio of fuel load, =1 if nbre_species = 1
               }


params_DART = {#dir
              #'root_dart_simulation': '/home/paugam/DART553/user_data/simulations/',
              #'rout_dart_tools':      '/home/paugam/DART553/tools/linux/',
              #dart config
              'useDAO': True,                
              'useLux': True,                
              'lux_max_time': 10, # 30 
              'lux_rayDensity': 500, #5000 
              'lux_vegModel': 'fluid', # 'turbid' or 'fluid'
              'nproc': 22,                
              'spectralbandConfigName': 'Agema550MIR', #'largeIR', 'Agema550MIR'
              'fv_threshold': 0.1, 
              'aerosol_tracer_threshold': 1.e-5,
              'flag_update_DART_maket': True, 
              #           
              'OPdataBase': 'fluid_Gas_4D_small_05cm_L001cm.db',
              # 
              'flag_run_sensitivity'  : False,
              'run_sensitivity_nbre_view'       : 40,
              'flag_model_image': True,
              'run_sensitivity_camType'            : 'pinhole', # 'pinhole' or 'InsideSensor'
              'run_sensitivity_pinholeDistToCenter': 6., 
              'run_sensitivity_extraZenithAngle'   : 6., # in degree (+ val are substracted to zenith angle)
              #
              'flag_run_radiometerFlux'  : False,
              'radiometer_plot_SpectralqrRange'  : [0,1.0],
              #
              'spectralbandConfigName': 'Agema550MIR', #'largeIR', 'Agema550MIR'. 
                                                       # if flag_run_sensitivity, then hard force to Agema550MIR
              'image_info_type'          : ['pinhole', ],  # 0,0 is the SW corner
              'image_info_loc_x'         : [240,],  # 0,0 is the SW corner
              'image_info_loc_y'         : [290],
              'image_info_loc_z'         : [900],
              'image_info_angle_phi'     : [180  ],     # azimuth is pointing south and clockwise
              'image_info_angle_theta'   : [0  ],
              'image_info_angle_rot_intr': [0 ],
              'image_info_conf_file'     : ['AGEMA_va_40'],
              #'radiometer'               : {'nbrPix': 1001, 'zenithMin':0, 'zenithMax':90, 'radius':0.01, 'theta':0 },
}

params_sensAna = {
                 'run_backgrd_simulation' :True, # only needed for sens analysis
                 'flag_test_isotropie_on_homogene_plot': False,
                 'PSF_sigma': .98,  #.86,#(TET) # pixels
                 'limitNbre_shift': 20, 
                 #plotting possible image obs
                 'selection_time_for_possible_image': [46200], # need to be a in params_3DFS['time_analysis']
                 #for the sens, select reso
                 'selection_reso_2_run': [10,50,100],  # in meter. we ll get the closest one from ratio_reso_sens
                 'selection_reso_2_plot_in_angular_dist': [1,2,3], # subsample of above array starting a 1
                 }
