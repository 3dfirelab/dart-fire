params_run ={# flag that control the driver  
            'flag_process_vis_image'  : False,
            'flag_cornerFire_tracker':  False,  # to be implemented here
            'flag_2DfireScene':         False,
            'flag_3DfireScene':         False,
            'flag_SRTE39':              False,
            'flag_DART':                False,
            'flag_process_DART_output': False,
            'flag_plot_DART_output':    True,
            }


params_cte = {'frp_to_HRR_ratio'     : 0.1,
              'chf_to_HRR_ratio'     : 0.8,
              'FI_correction_factor' : 3,
              }


params_2DFS = {#misc
              'camera_model': 'AGEMA550',
              'cameraName': '172_mir',
              'fire_date'      : '2013-06-17',
              #dir
              'root'      : '/home/paugam/2013_rose/',
              'root_data_in'   : '17_june_2013/RUN2/',
              'dir_postproc'   : '17_june_2013/RUN2',
              'dir_MIR'        : 'Tower_MirCam',
              'dir_gps'        : 'Instrument_location/',
              'dir_vis'        : 'Tower_Video/'     , # skukuza6 helicopter_gopro/
              #location file and grid info
              'flag_cf_format' : 'textFile_relative',   # or textFile_latlong
              'cf_file'        : '172_cf_location.txt', # corner plot here, missing corner fire.
              'contour_file'   : '172_cf_location.txt', # use Point in cfFile
              'grid_resolution': 'na',  # if na estimated from the distance of the camera to the plot
              'grid_size'      : 12.,  # m -- need to remove the plotMask in dir_postproc to apply change
              #visible image
              'vis_image_videoName'  : 'MOV006.MOD', #skukuza6 'GOPR2875.JPG'
              'flag_extract_image_from_video': False,
              'ask_for_pixel_Plotcorner': False, # if False, code expect a envi gcp file in Instrument_location/
              'flag_geo_vis_restart': False, #if True do not remove previous file
              'vis_image_ref'        : 'foo-009088.JPG', #skukuza6 'GOPR2875.JPG'
              'vis_mir_timeShift'    :  3.74, # in second >0 if the nadir camera in advance
              #camera info
              'cameraLocation_file': '172_agema_top_tower.txt',
              'lens'               : 20., 
              'cameraLocation'     : 'fix',
              'flag_use_old_list_frame_ok' : True, # if True, the check in georef is based on previous run
              'filter_on'          : True, 
              'filter_first_last_frame'   : ['all','na'], #for 172, filter was on all the time, otherwise [first frame, last frame ] number
              #mir file selection
              #'number_start'   : 56,             # mircam image
              #'number_end'     : 1836, 
              #diag parameters
              'T_arrivalTime' : 720,   # 500 for skukuza
              'T_residenseTime_min_max': [950,1000],              
              'flame_depth_method': 'MIRcam', #Visible or MIRcam
              'T_flameDepth': 900 ,
              'roi_window'    : 40,    # 20
              #diag product characteristic
              'scaling_ratio_res': 2, #8, #scaling ratio resolution (integer, dx/f): multiple of 16, 8, 4, or 2
              'time_resolution'  : 5.,
              #for plotting:
              'levels_Temp' : [700, 800, 850, 900, 1000],
              'ros_legend'  : .04, 
              'ros_color'  : 'k', 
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
               #misc
               'time_analysis': [10,50,100,150,200,250,300,350,400],
               #'time_analysis': [10,50],
               'Lz'           : 4.0,
               'dz'           : 0.1,
               'scaling_ratio_3Dfs'          : 1., #4.,   # 1. to keep same as in firescene2D or a multiple of 16, 8, 4, or 2
               'T_ambient'    : 27.,  # Celcius
               #3D flame model
               'flag_model_Fl'   : 'rose', # rose or wotton
               'flag_model_Tprof': 'rose', # rose or wotton
               #Vegetation degradation
               'FRE2Mass': .47,
               'flag_model_Temp_veg': 'rose', #  rose or gaussian
               'flag_model_Temp_grd': 'rose', #  rose or 'na'
               'burn_name': '172', # 
               #supplementary dir
               'dir_output'      : '3DFire/',
               'dir_wind_measure': '2D_sonics/',
               #wind data
               'wind_files' : ['2Dsonic_172_05m.dat', '2Dsonic_172_10m.dat'],
               'wind_var'   : ['05m', '10m'],
               'cte_wind'   : 'na'
              }


params_veg =  {#vegetation
               'nbre_species':1,
               'gray_scale': [(0,1)], # range of each species in the grayscale image. here tree_shrub, dense grass, light grass
               'sv'         :[5995.], # m-1
               'bulkD'      :['na'], 
               'D'          :[756.44], # kg/m3
               'fuelLoad'  :[1.255],  # kg/m2
               'fuelDepth' :[0.123] ,  # m
               'moisture'  :[0.106],  # - to check
               'fuelWidth' :['na'],
               'fuelLenght':['na'],
               'Temperature_veg'     :[30], # celcius 
               'total_fuel_load': 1.255, #kg/m2     # same as   fuelLoad       if nbre_species = 1
               'ratio_fuel_density': [1.] # - # same as ratio of fuel load, =1 if nbre_species = 1
               }


params_DART = {#dir
              'root_dart_simulation': '/home/paugam/DART553/user_data/simulations/',
              'rout_dart_tools':      '/home/paugam/DART553/tools/linux/',
              #dart config
              'flag_update_DART_maket': True,                
              'flag_run_sensitivity': True,
              'flag_run_sensitivity_nbre_view'    : 100, 
              }

params_sensAna = {
                 'run_backgrd_simulation':True, # only needed for sens analysis
                 'flag_test_isotropie_on_homogene_plot': False,
                 'PSF_sigma': .98,  #.86,#(TET) # pixels
                 'limitNbre_shift': 20, 
                 #plotting possible image obs
                 'selection_time_for_possible_image': [10,100], # need to be a in params_3DFS['time_analysis']
                 # for the resolution sens
                 'selection_reso_2_run': [.5,1,2,3],  # in meter. we ll get the closest one from ratio_reso_sens
                 'selection_reso_2_plot_in_angular_dist': [1,2,3], # subsample of above array starting a 1
                 }
