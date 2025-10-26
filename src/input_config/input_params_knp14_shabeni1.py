params_run ={# flag that control the driver  
            'flag_process_vis_image'  : True,
            'flag_cornerFire_tracker':  False,  # to be implemented here
            'flag_2DfireScene':         False,
            'flag_3DfireScene':         False,
            'flag_RTE_model':           'DART', # = DART | SRTE39
            'flag_run_RTE_model':       False,
            'flag_process_DART_output': False,
            'flag_plot_DART_output':    False,
            #
            'flag_only_Georef':         True,            
            }


params_cte = {'frp_to_HRR_ratio'     : 0.1,
              'chf_to_HRR_ratio'     : 0.8,
              'FI_correction_factor' : 3,
              }


#has to be updated for knp_s6
params_cornerFireLocator ={# parameters for the algo 
                           # tracking the location of the corner fire
                           'number_start' : '32200', # '31849'  # set a number here
                           'number_end'   : '32600', 
                           'change_file_name' : False,

                           #init scan parameter
                           'numberPixelThreshold_init'             : 10,
                           'distanceThreshold_init'                : 10,
                           'tempThreshold_init'                    : 10,
                           'similarity_hist_clusterThreshold_init' : 50,
                           #max scan parameter
                           'numberPixelThreshold_max'             : 20, 
                           'distanceThreshold_max'                : 100, 
                           'tempThreshold_max'                    : 30,
                           'similarity_hist_clusterThreshold_max' : 100,   
                           #
                           'T_threshold_init' :465.,
                           'hist_bin_w'       : 2,
                           'roi_w'            : 7,
                           'roi_h'            : 7,
                           #
                           'normDotProduct_limit_good'     : .3,
                           'normDotProduct_limit_good_ask' : .36,
                           #
                           'flag_reset_start'  : True,
                           'flag_displayCfInfo': True,
                           'plot_hist'         : False,
                           #
                           'nbre_consecutice_bad_frame_limit' : 3,
                           'diff_nbrePixelOut_limit'          : .5,
                          }

params_2DFS = {#misc
              'camera_model': 'AGEMA550',
              'cameraName': 'shabeni1_mir',
              'fire_date'      : '2014-08-22',
              #dir
              'root'      : '/mnt/data/2014_SouthAfrica/',
              'root_data_in'   : '22th/burn2/',
              'dir_postproc'   : 'Shabeni1',
              'dir_MIR'        : 'MIR',
              'dir_gps'        : 'Instruments_Location/',
              'dir_vis'        : 'helicopter_gopro/',
              'dir_ir'         : None, 
              #location file and grid info
              'flag_cf_format' : 'shapeFile_latlong',   # or textFile_latlong
              'cf_file'        : 'plot/Point_ge_ronan', # corner plot here, missing corner fire.
              'contour_file'   : 'plot/Area_gen', # use Point in cfFile
              'grid_resolution': 1.,  # if na estimated from the distance of the camera to the plot
              'grid_size'      : 550.,  # m -- need to remove the plotMask in dir_postproc to apply change
              #visible image
              'vis_image_videoName'  : 'no video, image only', #skukuza6 'GOPR2875.JPG'
              'flag_extract_image_from_video': False,
              'ask_for_pixel_Plotcorner': False, # if False, code expect a envi gcp file in Instrument_location/
              #'flag_geo_vis_restart': True, #if True do not remove previous file
              #
              'create_bckgrd'        : True, # create image bck used used in the georef of vis image
              'increment_bckgrd_image': 1, # increment use in the loop to create the background image
              'diff_id_image_to_stop_bckgrd': 100, 
              #
              'do_georef_vis'        : True, 
              'crop_bottom_sample'   : [0,60,120,180], # this is to remove any appearance of my foot at the bottom of the image
              'threshold_plume_grayscale': 20, # this is to remove the part of the image consider in the plume in the correlation calculation
              'resume_visGeoref'     : False, # False = start again from scratch, True = use existing georef image
              #
              'do_ros': False,
              #
              'vis_camera_type'      : 'gopro',# claibration file need to be there ../data_static/CameraCalibration/calibration_'vis_camera_type'.npy
              'vis_image_ref'        : 'GOPR7813.JPG', #skukuza6 'GOPR2875.JPG'
              'first_image_id_fire'  : None,
              'vis_mir_timeShift'    :  'na', # in second >0 if the nadir camera in advance
              'dir_time_calibration' :  '22th/calibaration_vis_IR/', 
              'time_calibration_vis' :  'GOPR1931.JPG',
              'time_calibration_mir' :  'NEW0001139.MAT',
              'time_calibration_lwir':  'Record_2014-08-24_14-10-02.csv',
              #camera info
              'cameraLocation_file': 'helicopter_gps_corrected.txt',
              'lens'               : 40., 
              'cameraLocation'     : 'helicopter',
              'flag_use_old_list_frame_ok' : False,
              'filter_on'          : False, 
              'filter_first_last_frame'   : ['all','na'], #if all ['all','na'], otherwise [first frame, last frame ] number 
              #mir file selection
              #'number_start'   : 56,             # mircam image
              #'number_end'     : 1836, 
              #diag parameters
              'T_arrivalTime' : 600,   # 500 for skukuza
              'T_residenseTime_min_max': [700,750],
              'flame_depth_method': 'Visible', #Visible or MIRcam
              'T_flameDepth': 'na' ,
              'roi_window'    : 20,    # 20
              #diag product characteristic
              'scaling_ratio_res': 2,  #scaling ratio resolution (integer, dx/f): multiple of 16, 8, 4, or 2
              'time_resolution'  : 5.,
              #for plotting:
              'levels_Temp' : [600, 700, 800, 900],
              'ros_legend'  : 2.0, 
              'ros_color'  : 'w', 
              #flag
              'flag_plot_2dfs_diag'            : False,
              'flag_do_georef'                 : False,  # create grid here
              'flag_run_georef_frame'          : False,
              'flag_create_mir_animation'      : False,
              'flag_compute_resid_Arri_Time'   : False,
              'flag_extract_diag'              : False,
              'flag_compute_flame_depth_FI_vis': False,
              'flag_timeSeries'                : False,
              'flag_overlay_mir_vis'           : True,
              }

params_3DFS = {#output
               'flag_netcdf'    : True,                
               # misc
               'time_analysis': [600, 650, 700, 750, 800, 850], # ['all'] would be all time line extracted from the 2D diag or selected time [700.],
               'Lz'           : 8.0,
               'dz'           : 0.2,
               'scaling_ratio_3Dfs'          : 1.,   # 1. to keep same as in firescene2D or a multiple of 16, 8, 4, or 2
               'T_ambient'    : 27.,  # Celcius
               #3D flame model
               'flag_model_Fl'   : 'rose', # rose or wotton
               'flag_model_Tprof': 'rose', # rose or wotton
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
               'cte_wind'   : [ 1, -1]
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
              'root_dart_simulation': '/home/paugam/DART553/user_data/simulations/',
              'rout_dart_tools':      '/home/paugam/DART553/tools/linux/',
              #dart config
              'flag_update_DART_maket': True,                
              'flag_run_sensitivity'  : False,
              'flag_run_sensitivity_nbre_view'    : 100, 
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
#        'time'     : '11:07:33.764377', # UTC
#        'FRP'     : 25.2, # MW
#        'outputDir': 'SatelliteOverpass'
        }
