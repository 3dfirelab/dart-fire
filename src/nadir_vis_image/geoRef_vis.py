
'''
Coregister image on prescribed Ref image
then Georef coregistered image using 
./homographyMatrix_GeoRef_XXXX.npy  
see geoRef_RefImage.py to produce the georef homography matrix

Potentially Ir images could also be georeference here using transformation from one cam to the other
however we still have some issue with the time synchro

also, correction for the distortion of the camera have also to be investigated
'''
from __future__ import print_function
from __future__ import division

from builtins import zip
from builtins import str
from builtins import input
from builtins import range
from past.utils import old_div
import numpy as np
import cv2
import socket
from matplotlib import pyplot as plt
import glob
import os
import multiprocessing
import pdb
import sys
from PIL import Image
from PIL.ExifTags import TAGS
import datetime
import subprocess
import shutil
import struct
import asciitable

#homebrewed
import read_optris
import cornerFirePicker as cFP
import timeShift

#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)   

#################################################
def warpImage(img1,img_in_name,time_frame,img_ref,out_dir,M_geoRef,M_coreg,grid_e, grid_n, image_suffix):

    MIN_MATCH_COUNT = 10
    FLANN_INDEX_KDTREE = 0
    flag_versionCode = 'new'
        
    index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
    search_params = dict(checks = 50)

    if M_coreg[0][0] == '': # if no coreg matrix we compute it
        #img_ref = cv2.imread(img_ref_name,0)          # ref
        #img1 = cv2.imread('GOPR2977.JPG',0) # 
        #img1 = cv2.imread(img_in_name,0)
        #image_number = int(os.path.basename (img_in_name).split(image_suffix[-3:])[1].split('.J')[0])

        # Initiate SIFT detector
        #sift = cv2.SIFT()
        #print '@0'
        sift = cv2.xfeatures2d.SIFT_create()

        # find the keypoints and descriptors with SIFT
        #print '@1'
        kp1, des1 = sift.detectAndCompute(img1,None)
        #print '@2'
        kp2, des2 = sift.detectAndCompute(img_ref,None)

        if flag_versionCode == 'old':
            #print '@3'
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            #print '@4'
            matches = flann.knnMatch(des1,des2,k=2)
            #print '@5'
        else:  
            bf_vis = cv2.BFMatcher()
            matches = bf_vis.knnMatch(des1,des2, k=2)

        # store all the good matches as per Lowe's ratio test.
        good = []
        for m,n in matches:
            if m.distance < 0.7*n.distance:
                good.append(m)

        if len(good)>MIN_MATCH_COUNT:
            #print '  nbre match Point = ', len(good)
            src_pts = np.float32([ kp1[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
            dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)

            #M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)

            #h,w = img1.shape
            #pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
            #print '@6'
            dst_pts_final = cv2.perspectiveTransform(dst_pts,M_geoRef)
            #print '@7'
            M, mask = cv2.findHomography(src_pts, dst_pts_final, cv2.RANSAC,5.0)
            #print '@8'
            try:
                matchesMask = mask.ravel().tolist()
            except AttributeError:
                return   [], [[-999.]] 
        else:
            print("Not enough matches are found - %d/%d" % (len(good),MIN_MATCH_COUNT))
            matchesMask = None

            return   [], [[-999.]] 

    else: 
        M = M_coreg

    #img2 = cv2.polylines(img2,[np.int32(dst)],True,255,3, cv2.LINE_AA)
    #
    img1_geo = np.zeros([grid_e.shape[0],grid_e.shape[1],3])
    img1 = cv2.imread(img_in_name)
    for i_band in range (3):
        img1_geo[:,:,i_band] = cv2.warpPerspective(img1[:,:,i_band], M, (grid_e.shape[1],grid_e.shape[0]),borderValue=-999)[::-1]
    #print '@9'
    
    #plt.figure()
    #ax = plt.subplot(121)
    #ax.imshow(img2)
    #ax = plt.subplot(122)
    #ax.imshow(img4-img2)

    #plt.show()
    return  img1_geo, M 

   
#############################################################################
def func_star(args__):
    """Function to split input arguments,    
    """
    return warpImage(*args__)

#######################################
def get_field (exif,field) :
    for (k,v) in exif.items():
        #print TAGS.get(k)
        if TAGS.get(k) == field:
            return v

#############################################################################
def wrap_optris(time_frame,delta_t,                    \
                homography_Coreg, homography_GeoRef,\
                path_lwir,out_dir,grid_e, grid_n  ,im_ref  ,im_ref_geo   ):

    #select optris image
    print(delta_t)
    print((time_frame + datetime.timedelta(0,delta_t)).strftime('Record_%Y-%m-%d_%H-%M-%S.csv'))
    filename = path_lwir + (time_frame - datetime.timedelta(0,delta_t)).strftime('Record_%Y-%m-%d_%H-%M-%S.csv')
    lwir_raw = read_optris.read_optris(filename)
  
    homogra = np.dot(homography_GeoRef,homography_Coreg)
    lwir_georef = cv2.warpPerspective(lwir_raw.T, homogra, (grid_e.shape[1],grid_e.shape[0]),borderValue=0)
    
    #lwir_rec = cv2.warpPerspective(lwir_raw.T,homography_Coreg , (im_ref.shape[1],im_ref.shape[0]),borderValue=0)
    #plt.imshow(im_ref)
    #plt.figure()
    #plt.imshow(lwir_rec)
    #plt.show()

    plt.imshow(im_ref_geo,interpolation='nearest',cmap = plt.get_cmap('gray'))
    plt.contour(lwir_georef)
    plt.show()


################################################
def get_moi_details(fn):
    """ get recording details from moi file
        
    @param file:  moi file name
    @return:      dictionary containing data from MOI file
    @see:         http://en.wikipedia.org/wiki/MOI_(file_format)
    """    
    md = { }
    fh = open(fn,"rb")
    try:
        b = fh.read(129)

    finally:
        fh.close()
    if b[0:2] == "V6":
        
        
        # WARNING: format length may depend on platform
        fmt = "!2sxxhhbbbbxxi"

        if struct.calcsize(fmt) != 18:
            raise TypeError("invalid struct length; adjust unpack format")
        vals = struct.unpack(fmt, b[0:18])
        version, filesize, year, month, day, hour, minute, duration = vals
        md["version"] = version
        md["filesize"] = filesize
        md["datetime"] = datetime.datetime(year, month, day,
                                           hour, minute, 0)
        md["duration"] = duration
    else:
        LOG.warning("unsupported MOI version %s in [%s]" % (b[0:2], fn)) 
    md["video_format"] = ord(b[128]) & 4
    return md


##################################################
def extract_image_from_video(video_in, ignition_time, end_time, time_shift, dir_out):

    fire_duration = (end_time - ignition_time).total_seconds()

    ##copy video file localy
    #shutil.copy2(video_in,'./')
    #shutil.copy2(os.path.dirname(video_in)+'/'+os.path.basename(video_in).split('.')[0]+'.MOI' ,'./')
    
    ##extract images every 0.1 second
    rate = 10
    subprocess.call(['avconv', '-i',os.path.basename(video_in),'-vsync','1','-r','{0:d}'.format(rate),'-vf',\
                     'scale=1120:630','-qscale', '1',                                                       \
                     '-f','image2','foo-%06d.JPG']                                                          )

    #time each frame
    moi_file = './' + os.path.basename(video_in).split('.')[0]+'.MOI'
    moi = get_moi_details(moi_file)
    time_first_frame = moi['datetime']

    '''
    This only works for MTS video format
    
    output,error = subprocess.Popen(['exiftool',os.path.basename(video_in)],\
                                    stdout = subprocess.PIPE, stderr= subprocess.PIPE).communicate()

    for line in output.split('\n'):
        if line[:18] == 'Date/Time Original':
            tmp = line[34:]
            tmp2 = tmp.split(' ')[0]
            year   = int(tmp2.split(':')[0])
            month  = int(tmp2.split(':')[1])
            day    = int(tmp2.split(':')[2])
            tmp2 = tmp.split(' ')[1]
            hour   = int(tmp2.split(':')[0])
            minute = int(tmp2.split(':')[1])
            second = int(tmp2.split(':')[2][0:2])
            time_first_frame = datetime.datetime(year,month,day,hour,minute,second)
            break
        else:
            time_first_frame = -999

    if time_first_frame == -999:
        print 'did not manage to define time stamp'
        pdb.set_trace()
    '''

    time_list  = 'time_filename.txt'
    f = open(time_list,'w')
    image_ = glob.glob('./*.JPG')
    image_to_move = []
    for image__ in sorted(image_):
        sec = old_div(1. * int(image__.split('foo-')[1].split('.')[0]),rate)
        time_s = (time_first_frame + datetime.timedelta(0,sec) -ignition_time).total_seconds() + time_shift
        line = os.path.basename(image__) + "   {0:13.6f}\n".format(time_s)
        f.write(line)

        if (time_s > -20) & (time_s <= fire_duration + 20): 
            image_to_move.append(image__)
    f.close()

    #clean directory
    ensure_dir(dir_out)
    for image__ in sorted(image_to_move):
        shutil.move(image__,dir_out)
    shutil.move(time_list,dir_out)
    
    #clean working dir
    image_ = glob.glob('./*.JPG')
    for image in image_:
        os.remove(image)

    #os.remove(os.path.basename(video_in))
    #os.remove(moi_file)
    return 0


###################################################
def screenOutNoneFireImage_and_copy(FireName,inputConfig, image_in, ignition_time, end_time, time_shift, img_ref, dir_out, root_postproc,flag='copy'):
   

    #load time difference 
    if os.path.isfile(root_postproc + 'Time_pixel_correction/'+FireName+'_mir2vis_time.npy'):
        delta_t_vis_mir = np.load(root_postproc + 'Time_pixel_correction/'+FireName+'_mir2vis_time.npy')[0]
    elif str(time_shift).replace('.','',1).isdigit():
        delta_t_vis_mir = time_shift
    else:
        delta_t_vis_lwir, delta_t_vis_mir = timeShift.get_time_shift_vis_lwir_mir(FireName,inputConfig)
        
        #print 'missing info on time shif between vis and mir. see code coregister_IRvis.py in ./nadir_vis_image dir'
        #pdb.set_trace()

    fire_duration = (end_time - ignition_time).total_seconds()
    image_to_copy = []
    time_image_to_copy = []
    time_in_file = os.path.isfile(os.path.dirname(image_in[0])+'/time_filename.txt')
    if time_in_file:
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.splitter.process_line = None
        data = reader.read(os.path.dirname(image_in[0])+'/time_filename.txt')
        image_filename = np.array(data['col1'])
        image_time     = np.array(data['col2'])
    
    for image in sorted(image_in):
        
        if time_in_file:
            time_sinceIgni = image_time[np.where(image_filename == os.path.basename(image))[0][0]]
        else:
            #get time frame
            img = Image.open(image)
            exif_data = img._getexif()
            img = None
            time_frame = datetime.datetime.strptime(get_field(exif_data,'DateTime'), "%Y:%m:%d %H:%M:%S")
            time_sinceIgni = (time_frame - ignition_time).total_seconds() - delta_t_vis_mir
        
        if (time_sinceIgni > -20) & (time_sinceIgni<=fire_duration+20):
            image_to_copy.append(image)
            time_image_to_copy.append(time_sinceIgni)
    
    if os.path.dirname(image_in[0])+'/'+os.path.basename(img_ref) not in image_to_copy:
        #add reference image
        image_to_copy.append(img_ref)
        if time_in_file:
            time_sinceIgni = image_time[np.where(image_filename == os.path.basename(img_ref))[0][0]]
        else:
            img = Image.open(img_ref)
            exif_data = img._getexif()
            img = None
            time_frame = datetime.datetime.strptime(get_field(exif_data,'DateTime'), "%Y:%m:%d %H:%M:%S")
            time_sinceIgni = (time_frame - ignition_time).total_seconds() - delta_t_vis_mir
        time_image_to_copy.append(time_sinceIgni)
    

    #make a clean _raw directory
    if flag == 'copy':
        #and start copy
        ensure_dir(dir_out)
        time_list  = 'time_filename.txt'
        f = open(dir_out+ time_list,'w')
        for i, image in enumerate(image_to_copy):
            shutil.copy2(image,dir_out)
         
            try :
                line = os.path.basename(image) + "   {0:13.6f}\n".format(time_image_to_copy[i])
            except ValueError:
                pdb.set_trace()
            f.write(line)

        f.close()
        return 0

    elif flag == 'remove':
        ensure_dir(dir_out)
        time_list  = 'time_filename.txt'
        f = open(dir_out+ time_list,'w')
        for i, image in enumerate(image_to_copy):
            line = os.path.basename(image) + "   {0:13.6f}\n".format(time_image_to_copy[i])
            f.write(line)
        f.close()
        #remove not selected image
        for image in sorted(image_in):
            if image not in image_to_copy:
                os.remove(image)
    
        return 0

    else:
        print('pb here, stop')
        pdb.set_trace()



###################################################
def georef_visible_image(FireName,ignition_time,end_time, inputConfig, grid_e, grid_n, plotMask, cf_gps_utm):    

    print('')
    print('###########')
    print('# run georef_visible_image')
    print('###########')

    params_in = inputConfig.params_2DFS

    root         = params_in['root']
    image_ref    = params_in['vis_image_ref']
    root_data_in = params_in['root_data_in']
    #first_image  = params_in['vis_image_first']
    #last_image   = params_in['vis_image_last']
    dir_postproc =  params_in['dir_postproc']
    dir_vis             =  params_in['dir_vis']
    fireName_short            =  params_in['cameraName'].split('_')[0]
    vis_image_videoName = params_in['vis_image_videoName']
    flag_extract_image_from_video = params_in['flag_extract_image_from_video']
    time_shift                    = params_in['vis_mir_timeShift']
    cameraLocation                = params_in['cameraLocation']
    flag_restart                  = params_in['flag_geo_vis_restart']
    ask_for_pixel_corner          = params_in['ask_for_pixel_Plotcorner']
    #define grid    
    dx,dy = grid_e[1,1]-grid_e[0,0], grid_n[1,1]-grid_n[0,0]

    #pc_name = socket.gethostname()
    #if pc_name == 'ubu':
    #    root = '/mnt/discE/KNP14/'
    #elif pc_name == 'landlord':
    #    root = '/home/paugam/2014_SouthAfrica/'
    #else:
    #    print 'who am I?'
    #    sys.exit()


    #fireName_short = 'Skukuza6'


    #if fireName_short == 'Skukuza6':
    #    image_ref = 'GOPR2875.JPG'
    #    root_data_in = '26th/burn1/'
    #    #first_image = 2508  #Skukuza6 all
    #    #last_image  = 4442
    #    first_image = 2900   #Skukuza6 test
    #    last_image  = 4300 # 3899
    #elif fireName_short ==  'Skukuza4':
    #    image_ref = 'GOPR5218.JPG'
    #    root_data_in = '26th/burn2/'
    #    first_image = 4984   
    #    last_image  = 5791
    
    root_data = root + root_data_in
    root_postproc = root + 'Postproc/' + dir_postproc +  '/'
    path_vis  = root_data + dir_vis
    #path_mir  = root_data + 'helicopter_agema/'
    #path_lwir = root_data + 'helicopter_optris/'
    path_instrument = root_postproc + params_in['dir_gps']

    if cameraLocation == 'helicopter':
        flag_parallel = False # only works for fix camera
    else: #'fix' 
        flag_parallel = True 

    out_dir_raw = root_postproc + dir_vis[:-1] + '_raw/'
    out_dir_geo = root_postproc + dir_vis
    #clean directory
    if (not flag_restart) & os.path.isdir(out_dir_geo):
        shutil.rmtree(out_dir_geo)
    ensure_dir(out_dir_geo)
    if (not flag_restart) & flag_extract_image_from_video & os.path.isdir(out_dir_raw):
        shutil.rmtree(out_dir_raw)
    ensure_dir(out_dir_raw)


    image_in_Data = glob.glob(path_vis+'*.JPG')
    # extract image from video if no image found in raw data dir
    ##################
    if (len(image_in_Data) == 0 ):
        image_in_raw = glob.glob(out_dir_raw+'*.JPG')
        if (flag_extract_image_from_video) & (len(image_in_raw) == 0):
            video_file = path_vis + vis_image_videoName
            if not str(time_shift).replace('.','',1).isdigit():
                print('')
                print('need time_shift from input config file to continue here')
                print('')
                pdb.set_trace()
            #XX need to add in fct below a screening over the fire duration using ignition_time
            extract_image_from_video(video_file, ignition_time, end_time, time_shift, out_dir_raw)

            #select reference image
            if image_ref == 'na':
                image_ref = input('enter name of the reference image: ')
            
            image_in_raw = glob.glob(out_dir_raw+'*.JPG')
            screenOutNoneFireImage_and_copy(FireName,inputConfig,image_in_raw, ignition_time, end_time,time_shift, path_vis + image_ref, out_dir_raw, root_postproc,flag='remove')

        else:
            screenOutNoneFireImage_and_copy(FireName,inputConfig,image_in_raw, ignition_time, end_time,time_shift, path_vis + image_ref, out_dir_raw, root_postproc,flag='remove')
        
        image_in = glob.glob(out_dir_raw+'*.JPG')
    
    else: 
        #select reference image
        if image_ref == 'na':
            print('I should have a reference image input. stop here')
            pdb.set_trace()
        #only screen out image that are not with fire
        screenOutNoneFireImage_and_copy(FireName,inputConfig,image_in_Data, ignition_time, end_time,time_shift, path_vis + image_ref, out_dir_raw, root_postproc,flag='copy')
        image_in = glob.glob(out_dir_raw+'*.JPG')

    if len(image_in) == 0: 
        print('no vis image selected')
        pdb.set_trace()

    #open ref image
    image_ref = out_dir_raw + image_ref
    if not os.path.isfile(image_ref):
        print('no ref image in ', out_dir_raw)
        pdb.set_trace()
    global img_ref
    img_ref = cv2.imread(image_ref)          # ref

    #load homography matrix and time diff for all camera
    if os.path.isfile(out_dir_raw + 'homographyMatrix_GeoRef_'+os.path.basename(image_ref).split('.')[0]+'.npy'):
        M_geoRef = np.load(out_dir_raw + 'homographyMatrix_GeoRef_'+os.path.basename(image_ref).split('.')[0]+'.npy')
    
    else: # ask to select the cf on the image
        # cornerPlot location on the ref image
        if (ask_for_pixel_corner):
            if (not os.path.isfile(path_vis+'cfPixel_'+fireName_short+'_'+os.path.basename(image_ref).split('.')[0]+'.npy')):
                ny,nx = img_ref.shape[:2]

                fig = plt.figure(figsize=(15,10))
                ax = fig.add_subplot(111)
                ax.set_title('click to build line segments')
                ima = ax.imshow(img_ref,origin='lower')
                line, = ax.plot([0],[0],linestyle='None', marker='+', color='r', markersize=20)
                ax.set_xlim(0,nx-1)
                ax.set_ylim(ny-1,0)
                #line, = ax.plot([0], [0])  # empty line
                linebuilder = cFP.cornerFirePicker(line,fireName_short,image_ref,suffix='cfPixel',outdir=out_dir_raw)
                plt.show()
                pdb.set_trace()
                src_pts = np.load(path_vis+'cfPixel_'+fireName_short+'_'+os.path.basename(image_ref).split('.')[0]+'.npy')     
            
            else:
                src_pts = np.load(path_vis+'cfPixel_'+fireName_short+'_'+os.path.basename(image_ref).split('.')[0]+'.npy')     


        else: #read file created with envi
            if not os.path.isfile(path_instrument +'cfPixel_'+fireName_short+'_'+os.path.basename(image_ref).split('.')[0]+'.pts'):
                print('you need to provide the corner plot location of the visible image in envi format ')
                print('in directory: ', path_instrument)
                print('for ref image: ', image_ref)
                print('file : ','cfPixel_'+fireName_short+'_'+ os.path.basename(image_ref).split('.')[0]+'.pts')
                pdb.set_trace()
            reader = asciitable.NoHeader()
            reader.data.splitter.delimiter = ' '
            reader.data.start_line = 0
            reader.data.splitter.process_line = None
            data = reader.read(path_instrument +'cfPixel_'+fireName_short+'_'+os.path.basename(image_ref).split('.')[0]+'.pts')
            src_pts = np.array([data['col1'],data['col2']]) #- (np.zeros([2,4])+1)
        
        #cornerPlot location on the grid
        dst_pts = np.zeros(src_pts.shape)
        for i, pt in enumerate(zip(cf_gps_utm[0],cf_gps_utm[1])):
            idx = np.where( (np.abs(grid_e-pt[0])<old_div(dx,2)) & (np.abs(grid_n-pt[1])<old_div(dy,2)) )
            try:
                dst_pts[:,i] = [idx[0],idx[1]]
            except:
                pdb.set_trace()

        #get homography matrix for georefernecing ref image
        src_pts_in = np.dstack((src_pts[0,:]-1,src_pts[1,:]-1))
        src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)
        dst_pts_in = np.dstack((dst_pts[0,:]-1,dst_pts[1,:]-1))
        dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)

        M, mask = cv2.findHomography(src_pts_in,dst_pts_in, cv2.RANSAC,5.0)

        h,w = img_ref.shape[:2]
        pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
        dst = cv2.perspectiveTransform(pts,M)

        img_geo = np.zeros([grid_e.shape[0],grid_e.shape[1],3])
        for i_band in range (3): 
            img_geo[:,:,i_band] = cv2.warpPerspective(img_ref[:,:,i_band], M, (grid_e.shape[1],grid_e.shape[0]),borderValue=0).T
    
        #save matrix M
        np.save( out_dir_raw + './homographyMatrix_GeoRef_'+os.path.basename(image_ref).split('.')[0],M)

        M_geoRef = M

        plt.imshow(img_geo[:,:,0].T,origin='lower')
        plt.show()
    
    '''
    #not in used for now
    homography_Coreg_lwir2vis, delta_t_lwir2vis = np.load('homographyMatrix_GeoCorec_lwir2vis_time.npy')
    homography_Coreg_mir2vis,  delta_t_mir2vis  = np.load('homographyMatrix_GeoCorec_mir2vis_time.npy')
    '''

    #loop over the image and warp on ref image
    ##########################################

    #load image time
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(out_dir_raw + 'time_filename.txt')
    image_name      = np.array(data['col1'])
    time_image_name = np.array(data['col2'])

    i_cc = 0
    for cc in os.path.basename(image_in[0]):
        if not cc.isdigit():
            i_cc += 1
        else:
            break
    image_suffix = os.path.basename(image_in[0])[:i_cc]
    args_here = []
    #for i in range(10):
    for i, image in enumerate(sorted(image_in)):

        image_number = int(os.path.basename ( image ).split(image_suffix[-3:])[1].split('.J')[0])
        if flag_restart & os.path.isfile(out_dir_geo+image_suffix+'GeoRef_'+'{:06d}.jpg'.format(image_number)) : 
            continue

        #get time frame
        idx =  np.where(image_name  == os.path.basename(image))
        time_frame = time_image_name[idx][0]
        args_here.append([image,time_frame,img_ref,out_dir_geo,M_geoRef,[['']],grid_e, grid_n, image_suffix ]) 

    nbre_image = len(args_here)
    dd_split = 100
    if  nbre_image < dd_split:
        flag_parallel = False
    #start loop
    ###########
    if flag_parallel:
       
        i_ss = 0
        if (cameraLocation == 'fix'):
            args_here_ = [cv2.imread(args_here[0][0],0)] + args_here[0][:]

            #georef visible
            image_geoRef, homography_vis2Grid = func_star(args_here_ ) 
        
            #save image & homography matrix
            image_number        = int(os.path.basename ( args_here_[1] ).split(args_here_[-1][-3:])[1].split('.J')[0])
            cv2.imwrite(out_dir_geo+args_here[i_ss][-1]+'GeoRef_'+'{:06d}.jpg'.format(image_number),image_geoRef)
            np.save(out_dir_geo  + 'homographyMatrix_time_{:06d}'.format(image_number),[homography_vis2Grid,args_here[i_ss][0]])   
            i_ss = 1
        else: 
            homography_vis2Grid = [['']]

        #split per buntch 100 image
        ni = int(round(old_div(1.*nbre_image,dd_split)))
        if 1. *ni * dd_split < float(nbre_image):
            ni += 1
        for i in np.arange(ni):
            i_s = dd_split*i + i_ss
            i_e = min([dd_split*(i+1)+i_ss,nbre_image])
            args_here_ = []
            for i in range(i_s,i_e):
                
                args_here[i][5] = homography_vis2Grid
                args_here_.append( [cv2.imread(args_here[i][0],0)] + args_here[i][:]  )
            
            print('t= ', args_here_[0][2] , " ({:3.1f}%)\r".format(old_div(100.*i_s,nbre_image)))
            # set up a pool to run the parallel processing
            cpus = multiprocessing.cpu_count()
            pool = multiprocessing.Pool(processes=cpus)

            # then the map method of pool actually does the parallelisation  
            results = pool.map(func_star, args_here_)
            pool.close()
            pool.join()

            for i, result in enumerate(results):
                image_geoRef        = result[0]
                homography_vis2Grid = result[1]
                image_number        = int(os.path.basename ( args_here_[i][1] ).split(args_here_[i][-1][-3:])[1].split('.J')[0])
                #save image & homography matrix
                cv2.imwrite(out_dir_geo+args_here_[i][-1]+'GeoRef_'+'{:06d}.jpg'.format(image_number),image_geoRef)
                np.save(out_dir_geo  + 'homographyMatrix_time_{:06d}'.format(image_number),[homography_vis2Grid,args_here_[i][0]])   

    else:
        homography_vis2Grid = [['']] # 'not defined yet'
        #pdb.set_trace()
        for i, args_here__ in enumerate(args_here):
           
            args_here_ = list(args_here__)
            print('t= ', args_here_[1] , " ({:3.1f}%)\r".format(old_div(100.*i,nbre_image)), end=' ')
            sys.stdout.flush()

            if (i > 0) & (cameraLocation == 'fix') & (homography_vis2Grid[0][0] != -999) : 
                args_here_[5] = homography_vis2Grid
            args_here_ = [cv2.imread(args_here[i][0],0)] + args_here_

            #georef visible
            image_geoRef, homography_vis2Grid = func_star(args_here_ ) # call for warpimage 
       
            if homography_vis2Grid[0][0] != -999 :
                #save image & homography matrix
                image_number        = int(os.path.basename ( args_here_[1] ).split(args_here_[-1][-3:])[1].split('.J')[0])
                cv2.imwrite(out_dir_geo+args_here[i][-1]+'GeoRef_'+'{:06d}.jpg'.format(image_number),image_geoRef)
                np.save(out_dir_geo  + 'homographyMatrix_time_{:06d}'.format(image_number),np.array([homography_vis2Grid,args_here[i][0]],dtype=object))   

            #plt.imshow(image_geoRef); plt.show()
            #add optris
            ###########
            #lwir_georef = wrap_optris(time_frame,delta_t_lwir2vis,                      \
            #                          homography_Coreg_lwir2vis, homography_vis2Grid,\
            #                          path_lwir,out_dir,grid_e, grid_n,img_ref,image_geoRef)

            #if homography_vis2Grid[0][0] != -999:
            #    #display image
            #    ff = 2
            #    cv2.imshow('image',cv2.resize(image_geoRef,(image_geoRef.shape[1]/ff,image_geoRef.shape[0]/ff)) )
            #    cv2.waitKey(5000)

        #cv2.destroyAllWindows()

    #time geo frame
    ##################
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.start_line = 0
    reader.data.splitter.process_line = None
    data = reader.read(out_dir_raw + 'time_filename.txt')
    image_name      = np.array(data['col1'])
    time_image_name = np.array(data['col2'])
    image_name_number = []
    for name_ in image_name:
        image_name_number.append( int(name_.split(image_suffix[-3:])[1].split('.')[0]) )
    image_name_number = np.array(image_name_number)

    images = sorted(glob.glob(out_dir_geo+'*.jpg'))
    f = open(out_dir_geo + 'time_filename.txt','w')

    for i,image in enumerate(images): 
        
        new_name = out_dir_geo+image_suffix+'GeoRef_{:06d}.jpg'.format(i)
        os.rename(image,new_name)
        
        current_number = int(os.path.basename(image).split('.')[0].split('_')[1])
        old_name_npy = out_dir_geo+'homographyMatrix_time_{:06d}.npy'.format(current_number)
        new_name_npy = out_dir_geo+'homographyMatrix_time_{:06d}.npy'.format(i)
        os.rename(old_name_npy,new_name_npy)

        idx =  np.where( image_name_number  ==  int(os.path.basename(image).split('_')[1].split('.')[0]) )[0]
        if len(idx) != 1:
            pdb.set_trace()
        time_frame = time_image_name[idx]

        line = os.path.basename(new_name) + "   {0:13.6f}\n".format(float(time_frame))
        f.write(line)

    f.close()
    
    #create animation
    ##################
    print('create video ...')
    wd = os.getcwd()
    os.chdir(out_dir_geo)
    outVideo = out_dir_geo +fireName_short+'_vis.avi'
    if os.path.isfile(outVideo):
        os.remove(outVideo)
    subprocess.call(['ffmpeg', '-r','2', '-f', 'image2', 
                     '-i', image_suffix+'GeoRef_%06d.jpg','-r','25','-b','65307k', outVideo])
    os.chdir(wd)
    print('  done')

    return out_dir_geo

###################################################
if __name__ == '__main__':
###################################################


    print('see driver.py')
