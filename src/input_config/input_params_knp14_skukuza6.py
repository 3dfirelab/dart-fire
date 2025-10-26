params_run ={# flag that control the driver  
            'flag_process_vis_image'  : False,
            'flag_cornerFire_tracker':  False,  # to be implemented here
            'flag_2DfireScene':         False, 
            'flag_AtmScene'   :         False, # control MNH 
            'flag_3DfireScene':         True,
            'flag_RTE_model':           'DART', # = DART | SRTE39
            'flag_run_RTE_model':       True,
            'flag_process_DART_output': True,
            'flag_plot_DART_output':    True,
            #
            'flag_only_Georef':         False,            
            }


params_cte = {'frp_to_HRR_ratio'     : 0.1,
              'chf_to_HRR_ratio'     : 0.8,
              'FI_correction_factor' : 3,
              }


params_model = {'Atm_model_name'         : 'MesoNH', # = MesoNH| FDS
                'onlyAtm'                : True,
                'removeGas'              : False,
                'input_dir'              : '/media/paugam/arpeich/data/2014_SouthAfrica/26th/burn1/', #'/mnt/data/MNH/FireFlux/Data/',
                'output_dir'             : '/media/paugam/arpeich/data/2014_SouthAfrica/Postproc/Skukuza6/', #/mnt/data/MNH/FireFlux/Postproc/',
                'mesoNH_dir'     : 'MNH/',
                #'mesoNH_time'     : 'CORTE.1.TEST1.time.txt',
                'plotmask_file'   : '',
                'arrivalTime_file': '', 
                'dir_ForeFire_ff' : '',
                'dxy': [], #[5.,5.],  # resolution of the 2D firescene
                'residenceTime': -999, #30, #s
                'max_bckgrd_H': 2., # max background sensible heat kW/m2
                'height_wind_measure': 1.,} 


params_2DFS = {#misc
              'MIRcamera'  : 'agema550_40',
              'LWIRcamera' : 'optrisPI400_10mm',
              'dataInputType': 'obs',
              'fire_name'      : 'skukuza6',
              'fire_date'      : '2014-08-26',
              #dir
              'root'           : '/media/paugam/arpeich/data/2014_SouthAfrica/',
              'root_data_in'   : '26th/burn1/',
              'dir_postproc'   : 'Skukuza6/',
              'dir_MIR'        : 'MIR301c/',
              'dir_LWIR'       : 'LWIR301c/',
              'dir_ROS'        : 'ROS_Sensitivity_MIR301c/output_dx=01.0_dt=001.0__mir_SegNablaT_fsrbf/',
              'dir_FRP'        : 'FRP/',
              'dir_vis'        : 'VIS301c/',
              #location file and grid info
              'flag_cf_format' : 'shapeFile_latlong',   # or textFile_latlong
              'cf_file'        : 'R082610A/Point_ge', # corner plot here, missing corner fire.
              'contour_file'   : 'R082610A/Area_gen', # use Point in cfFile
              'grid_resolution': 1.,  # if na estimated from the distance of the camera to the plot
              'grid_size'      : 550.,  # m -- need to remove the plotMask in dir_postproc to apply change
              #visible image
              'vis_image_videoName'  : 'no video, image only', #skukuza6 'GOPR2875.JPG'
              'flag_extract_image_from_video': False,
              'ask_for_pixel_Plotcorner': False, # if False, code expect a envi gcp file in Instrument_location/
              'flag_geo_vis_restart': True, #if True do not remove previous file -- not in use in new georef vis
              #
              'create_bckgrd'        : False, # create image bck used used in the georef of vis image
              'increment_bckgrd_image': 1, # increment use in the loop to create the background image
              'diff_id_image_to_stop_bckgrd': 100, 
              #
              'do_georef_vis'        : True, 
              'crop_bottom_sample'   : [0,60,120,180], # this is to remove any appearance of my foot at the bottom of the image
              'threshold_plume_grayscale': 20, # this is to remove the part of the image consider in the plume in the correlation calculation
              'resume_visGeoref'     : False, # False = start again from scratch, True = use existing georef image
              #
              'do_ros': True,
              #
              'vis_camera_type'      : 'gopro4',# claibration file need to be there ../data_static/CameraCalibration/calibration_'vis_camera_type'.npy
              'vis_image_ref'        : 'GOPR2875.JPG', #skukuza6 'GOPR2875.JPG'
              'first_image_id_fire'  : None,
              'vis_mir_timeShift'    :  'na', # in second >0 if the nadir camera in advance
              'dir_time_calibration' :  '26th/calibaration_vis_IR/26burn1/', 
              'time_calibration_vis' :  'GOPR2144.JPG',
              'time_calibration_mir' :  'NEW000228.MAT',
              'time_calibration_lwir':  'Record_2014-08-26_10-53-44.csv',
              #camera info
              'cameraLocation_file': 'helicopter_gps_corrected.txt',
              'lens'               : 40., 
              'cameraLocation'     : 'helicopter',
              'filter_on'          : True, 
              'filter_first_last_frame'   : ['all','na'], #if all ['all','na'], otherwise [first frame, last frame ] number 
              #mir file selection
              #'number_start'   : 56,             # mircam image
              #'number_end'     : 1836, 
              #diag parameters
              'T_arrivalTime' : 600,   # 500 for skukuza
              'T_residenseTime_min_max': [700,750],
              'dt_residenseTime_computation': 5. , #default is 5s,
              'flame_depth_method': 'Visible', #Visible or MIRcam
              'T_flameDepth': 'na' ,
              'roi_window'    : 20,    # 20
              #diag product characteristic
              'scaling_ratio_res': 1,  #scaling ratio resolution (integer, dx/f): multiple of 16, 8, 4, or 2
              'time_resolution'  : 5.,
              #for plotting:
              'levels_Temp' : [600, 700, 800, 900],
              'ros_legend'  : 2.0, 
              'ros_color'  : 'w', 
              #flag
              'flag_plot_2dfs_diag'            : True,
              'flag_do_georef'                 : False,  # create grid here
              'flag_run_georef_frame'          : False, # this is to georef IR
              'flag_use_old_list_frame_ok'     : True, # this is to check ig georef IR is ok
              'flag_create_mir_animation'      : False,
              'flag_compute_resid_Arri_Time'   : True,
              'flag_extract_diag'              : True,
              'flag_compute_flame_depth_FI_vis': True,
              'flag_timeSeries'                : True,
              'flag_overlay_mir_vis'           : True,
              }




params_3DFS = {#output
               'flag_netcdf'    : True,                
               # misc
               'time_analysis': [500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720, 740,  760, 780], # ['all'] would be all time line extracted from the 2D diag or selected time [700.],
               'Lz'           : 100.0,
               'dz'           : .3,
               'scaling_ratio_3Dfs' : 1.,   # 1. to keep same as in firescene2D or a multiple of 16, 8, 4, or 2
               'T_ambient'    : 27.,  # Celcius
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
               'cte_wind'   : [ 1, -1],
               #test flag in dao
               'GrdAmbientT': False,  
               'removeFlame': False,  
               'removeVeg': False, 
              }


params_veg =  {#vegetation
               'nbre_species':3,
               'gray_scale': [(0,80),(80,125),(125,255)], # range of each species in the grayscale image. here tree_shrub, dense grass, light grass
               'sv'         :[-999,5.e3,5.e3], # m-1
               'bulkD'      :['na','na','na'], 
               'D'          :[400.,400,400], # kg/m3
               'fuelLoad'  :[-999,-999,-999],  # kg/m2
               'fuelDepth' :[-999,.5,.1,] ,  # m
               'moisture'  :[0.01,0.01,0.01],  # - to check
               'fuelWidth' :['na','na','na'],
               'fuelLenght':['na','na','na'],
               'Temperature_veg'     :[30,30,29], # celcius 
               'total_fuel_load': 0.2654, #kg/m2     # navashni            
               'ratio_fuel_density': [0,5./6,1./6] # - # same as ratio of fuel loaf, here it is guessed           
               }


params_DART = {#dir
              #'root_dart_simulation': '/home/paugam/DART_user_data/simulations/',
              #'root_dart_tools':      '/home/paugam/DART585_1223/tools/linux/',
              #dart config
              'useDAO': True,                
              'useLux': True,                
              'lux_max_time': 240, 
              'lux_rayDensity':5000,
              'lux_vegModel': 'fluid',
              'nproc': 20,                
              'spectralbandConfigName': 'Agema550MIR', #'largeIR', 'Agema550MIR'
              'fv_threshold': 1.e-1 ,            # this is max_FireSceneResolution * fv_threshold -> flame 
              'aerosol_tracer_threshold': 3.e-2 ,# this is max_atmSceneResolution  * aerosol_tracer_threshold -> flame  
              'flag_update_DART_maket': True,                
              'flag_run_sensitivity'  : False,
              'run_sensitivity_nbre_view'    : 100, 
              'flag_model_image': False,
              #
              'image_info_conf_file': ['forSensitivity'],
              'forSensitivity': {'nx': 320, 'ny': 240, 'lens': 20},
              }

params_sensAna = {
                 'run_backgrd_simulation'              : True, # only needed for sens analysis
                 'flag_test_isotropie_on_homogene_plot': False,
                 'PSF_sigma': .98,  #.86,#(TET) # pixels
                 'limitNbre_shift': 20, 
                 #plotting possible image obs
                 'selection_time_for_possible_image': [650,800,850], # need to be a in params_3DFS['time_analysis']
                 # for the resolution sens
                 'selection_reso_2_run': [4,10,20],  # in meter. we ll get the closest one from ratio_reso_sens
                 'selection_reso_2_plot_in_angular_dist': [1,2,3], # subsample of above array starting a 1
                 }

params_satOverPass = {
        'satellite': 'TET-1',
        'time'     : '11:07:33.764377', # UTC
        'FRP'     : 25.2, # MW
        'outputDir': 'SatelliteOverpass'
        }
