params_2DFS = {
              'create_bckgrd'        : True, # create image bck used used in the georef of vis image
              'increment_bckgrd_image': 10, # increment use in the loop to create the background image
              'diff_id_image_to_stop_bckgrd': 700, 
              #
              'do_georef_vis'        : True, 
              'crop_bottom_sample'   : [0], # this is to remove any appearance of my foot at the bottom of the image
              'threshold_plume_grayscale': 100, # this is to remove the part of the image consider in the plume in the correlation calculation 
              #
              'do_ros'               : False, 
              #
              'resume_visGeoref'     : True, # False = start again from scratch, True = use existing georef image
              'root'      : '/mnt/duvel/Data/FireFlux2/',
              #'root'      : '/home/paugam/Data/FireFlux2/',
              'root_data_in'   : 'data/',
              'dir_postproc'   : '.',
              'dir_vis'        : 'vis/',
              'dir_ir'         : 'ir/',
              'first_image_id_fire'  : None,
              'vis_camera_type'      : None,# claibration file need to be there ../data_static/CameraCalibration/calibration_'vis_camera_type'.npy
              }
