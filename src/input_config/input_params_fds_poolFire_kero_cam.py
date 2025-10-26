params_run ={# flag that control the driver  
            'flag_process_vis_image'  : False,
            'flag_cornerFire_tracker':  False,  # not needed here
            'flag_2DfireScene':         False,
            'flag_AtmScene':            False,
            'flag_3DfireScene':         False,
            'flag_RTE_model':           'DART', # = DART | SRTE39
            'flag_run_RTE_model':       False,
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

params_model = {'Atm_model_name'         : 'FDS', # = MesoNH| FDS
                'onlyAtm'                : False,
                'onlyGas'                : False,
                'input_dir'              : '/media/paugam/arpeich/FDS/Erez_Kerosene2/'         ,
                'output_dir'             : '/media/paugam/arpeich/FDS/Erez_Kerosene2/Postproc/',
                'input_fds_config_file'  : 'input_Erez_Kerosene_1_75m_RF_0_3_2stepSoot_hadi.fds' ,
                'flag_out_3DFS_from_FDS' : True,  # if False 2D info are extracted from the fds scene
                'max_bckgrd_H'           : 2.     , # max background sensible heat kW/m2
                'flag_plot_2dfs_diag'    : True,
                #'Acetone_dirData'        : 'na',
                #'Acetone_surfName'        : 'na',
                #'Acetone_bndfFile'       : 'na',
                #'Acetone_bndfID'         : [], 
                'curtainLoc':[[4,2.0,2.25],],
                
		'onlyGas'  : False,  
                'onlyGrd'  : False,
                'onlyVeg'  : False,
                'onlySoot' : False,

                } 

params_2DFS = {#misc
              'fire_name': 'kero',
              'fire_date'      : 'na',
              'dataInputType'  : 'model',
              #dir
              'root'      : 'na', # if na will use params_model['input_dir']
              'root_data_in'   : '',
              'dir_postproc'   : '',
              'dir_MIR'        : 'FromModels',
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
              'T_residenseTime_min_max': [650,700], #[700,750],
              'dt_residenseTime_computation': 1. , #default is 5s,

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
               #'time_analysis': ['all'], # ['all'],#['all'], #[46060,46200,46340,46580],
               'time_analysis': [15], # ['all'],#['all'], #[46060,46200,46340,46580],
               'scaling_ratio_3Dfs'          : 1, #10   
               'dz'                          : 0.01,   #.1, #m
               #supplementary dir
               'dir_output'      : '3DFire_cam/',
               'dir_wind_measure': None,
               #wind data
               'wind_files' : None,
               'wind_var'   : None,
               'cte_wind'   : [ 'na', 'na']
               }

params_veg =  {#vegetation
               'nbre_species':1,                  # only works for one species here, to improve later
               'sv'         :[9.e3], # m-1
               'bulkD'      :[12.89], 
               'D'          :[512.], # kg/m3
               }

params_DART = {#dir
              #'root_dart_simulation': '/home/paugam/DART_user_data/simulations/',
              #'root_dart_tools':      '/home/paugam/DART585_1225/tools/linux/',
              #dart config
              'dart_config_bands': 'cam',
              'useDAO': True,                
              'useLux': True,                
              'dao_tempThresh':400,
              'lux_max_time': 3600.,
              'lux_rayDensity': 5000,
              'lux_vegModel': 'fluid',
              'nproc': 22,                
              'fv_threshold': 1.5e-4 , # low value here because of the 1.19 kg/m3 at z=0 for the pool fire set up#ratio of the max fv to clip. keep plot with fv > fv_threshold * fv.max()
              'flag_update_DART_maket': True,                
              'flag_run_radiometerFlux'  : False,
              'radiometer_plot_SpectralqrRange'  : [0,1.0],
              'flag_compute_FRP': False, #required pinhole image
              #           
              #'OPdataBase': 'fluid_Gas_4D_Erez_L010cm.db',
              'OPdataBase': 'fluid_Gas_4D_small_05cm_L001cm.db',
              #
              'flag_run_sensitivity'  : False,
              'run_sensitivity_nbre_view'       : 40, 
              'run_sensitivity_camType'            : 'pinhole', # 'pinhole' or 'InsideSensor'
              'run_sensitivity_pinholeDistToCenter': 6., 
              'run_sensitivity_extraZenithAngle'   : 6., # in degree (+ val are substracted to zenith angle)
              'flag_model_image': True,
              'spectralbandConfigName': 'dualIR', #'verylargeIR', #'largeIR', 'Agema550MIR', 'dualIR'
                                                   # if flag_run_sensitivity, then hard force to Agema550MIR
              #
              'image_info_type'          : ['insideScenePinHole', 'insideSceneFishEye'],  # 0,0 is the SW corner
              'image_info_loc_x'         : [0.005, 0.005],  # 0,0 is the SW corner
              'image_info_loc_y'         : [2.005, 2.005],
              'image_info_loc_z'         : [0.985, 0.985],
              'image_info_angle_phi'     : [0,0],     # azimuth is pointing south and clockwise
              'image_info_angle_theta'   : [90,90],
              'image_info_angle_rot_intr': [90,90],
              #'image_info_conf_file'     : ['OPTRISPI640_va_60','AGEMA_va_40'],
              'image_info_conf_file'     : ['lwir','radiometer'],
              #
              #'image_info_type'          : ['pinhole', 'insideScenePinHole', 'insideSceneFishEye', 'insideSceneOrtho'],  # 0,0 is the SW corner
              #'image_info_type'          : ['pinhole', 'insideScenePinHole', 'insideScenePinHole'],  # 0,0 is the SW corner
              #'image_info_loc_x'         : [2.005, 0.005, 0.005, 0.005],  # 0,0 is the SW corner
              #'image_info_loc_y'         : [2.005, 2.005, 2.005, 2.005],
              #'image_info_loc_z'         : [5.091, 0.485, 0.485, 0.485],
              #'image_info_angle_phi'     : [0  , 0, 0, 0],     # azimuth is pointing south and clockwise
              #'image_info_angle_theta'   : [0  , 90, 90, 90],
              #'image_info_angle_rot_intr': [90,  90, 90, 0],
              #'image_info_conf_file'     : ['AGEMA_va_20', 'OPTRISPI640_va_60', 'radiometer', 'ortho'],
              #
              
              #'image_info_type'          : ['insideSceneOrtho'],  # 0,0 is the SW corner
              #'image_info_loc_x'         : [0.005],  # 0,0 is the SW corner
              #'image_info_loc_y'         : [2.005],
              #'image_info_loc_z'         : [0.415], # + 0.01=dz
              #'image_info_angle_phi'     : [ 0],     # azimuth is pointing south and clockwise
              #'image_info_angle_theta'   : [ 90],
              #'image_info_angle_rot_intr': [ 0],
              #'image_info_conf_file'     : [ 'ortho'],
              'lwir': {'nx': 640, 'ny': 480, 'lens': 70.0, 'srf': '../data_static/Camera/optrisPI640/SpectralResponseFunction/optrisPI640.txt', 'focal': 0.105},
              'mir': {'nx': 640, 'ny': 480, 'lens': 70.0, 'srf': '../data_static/Camera/agema550/SpectralResponseFunction/agema550.txt', 'focal': 0.105},
              #
              'radiometer'               : {'nbrPix': 1001, 'zenithMin':0, 'zenithMax':90., 'radius':0.01, 'theta': 180, 
                                            'srf':'../data_static/Camera/optrisPI640/SpectralResponseFunction/optrisPI640.txt' },
              'merde': {'nx': 640, 'ny': 480, 'lens': 60.0, 'srf': '../data_static/Camera/optrisPI640/SpectralResponseFunction/optrisPI640.txt', 'focal': 0.105},
              'ortho':{'nx':5, 'ny':5, 'focalW':0.05, 'focalH':0.05 }, # 1259 focalH and focalW are inversed
              }

params_sensAna = {
                 'run_backgrd_simulation' :True, # only needed for sens analysis
                 'flag_test_isotropie_on_homogene_plot': False,
                 'PSF_sigma': .98,  #.86,#(TET) # pixels
                 'limitNbre_shift': 10, 
                 #plotting possible image obs
                 'selection_time_for_possible_image': [46200], # need to be a in params_3DFS['time_analysis']
                 #for the sens, select reso
                 'selection_reso_2_run': [0.1, 2],  # in meter. we ll get the closest one from ratio_reso_sens
                 'selection_reso_2_plot_in_angular_dist': [1,2], # subsample of above array starting a 1
                 }
