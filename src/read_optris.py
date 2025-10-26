from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from builtins import object
from past.utils import old_div
import glob
import pdb 
import asciitable
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np 
import sys
import os
import datetime
import argparse
from scipy import ndimage
import socket
import cv2 
import img_scale
from skimage import measure, feature
import multiprocessing

sys.path.append('./nadir_vis_image/')
import timeShift

##################################################
def read_optris(filename):
    
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ';'
    reader.data.splitter.process_line = None
    reader.data.start_line = 0
    data = reader.read(filename)

    nx = len(data)
    ny = len(data[0][:-1])

    out = np.zeros([ny,nx])
    for i in range(nx):
        out[:,i] = data[i][:-1]
    out = out.T[::-1].T

    date_str, time_str = os.path.basename(filename).split('.')[0].split('_')[1:3] 
    time = datetime.datetime.strptime(date_str+'_'+time_str,"%Y-%m-%d_%H-%M-%S")

    return time, out

####################################################
def plot_optris(temp,dir_out,filename):
    
    mpl.rcParams['figure.subplot.left'] = 0
    mpl.rcParams['figure.subplot.right'] = .85
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.1

    vmin =  -5
    vmax =  150 #min([600,temp.max()])
    fig = plt.figure()
    ax = plt.subplot(111)
    im = ax.imshow(temp.T,origin='lower',interpolation='nearest',vmin = vmin, vmax = vmax)
    ax.set_axis_off()
    cbaxes = fig.add_axes([0.87, 0.08, 0.03, 0.84])
    cbar = fig.colorbar(im,cax = cbaxes,orientation='vertical',ticks=np.arange(vmin,vmax,50))
    
    tmp = os.path.basename(filename)
    fig.savefig(dir_out+tmp+'.png')
    plt.close(fig)

    return 0


#####################################################
def ensure_dir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)


#####################################################
def running_mean_neighbor(x):

    def test_func(values):
        return values.sum()

    def padwithzeros(vector, pad_width, iaxis, kwargs):
        vector[:pad_width[0]] = 0
        vector[-pad_width[1]:] = 0
        return vector

    footprint = np.array([[1,1,1],
                          [1,0,1],
                          [1,1,1]])
    nbre_neighbour = np.zeros_like(x)
    nbre_neighbour[:,:] = 8
    nbre_neighbour[0,:] = 5
    nbre_neighbour[-1,:] = 5
    nbre_neighbour[:,0] = 5
    nbre_neighbour[:,-1] = 5
    nbre_neighbour[0,0] = 3
    nbre_neighbour[0,-1] = 3
    nbre_neighbour[-1,-1] = 3
    nbre_neighbour[-1,-1] = 3

    x_padded = np.lib.pad(x, 1, padwithzeros)

    return  old_div(ndimage.generic_filter(x_padded, test_func, footprint=footprint)[1:-1,1:-1],nbre_neighbour)



#################################################
def convert_2_uint8(x,xmin,xmax):
    m = xmax-xmin
    p = xmin
    x_01 = img_scale.sqrt( old_div((x-p),m)  , scale_min=0, scale_max=1)
    return np.array(np.round(x_01*255,0),dtype=np.uint8)
       


#####################################
def test_distance_between_pair(M, src_pts, dst_pts, distance_test=2., MIN_MATCH_COUNT=10 ):
    distance_pair = []
    for i_pt, (ii,jj) in enumerate(zip(src_pts[:,0,0],src_pts[:,0,1])):
        tmp = np.dot(M,np.array([ii,jj,1]))
        dst_test = [ old_div(tmp[0],tmp[2]), old_div(tmp[1],tmp[2]) ]

        dst_match = dst_pts[i_pt,0,0],dst_pts[i_pt,0,1]

        distance_pair.append( np.sqrt( (dst_test[0]-dst_match[0])**2 + (dst_test[1]-dst_match[1])**2  ) )

    idx_good_pair = np.where(np.array(distance_pair) < 2. )[0]
    new_nbre_pt2 = idx_good_pair.shape[0]

    if new_nbre_pt2 < MIN_MATCH_COUNT:
        return  None , src_pts, dst_pts, 4
   
    src_pts_new     = np.zeros([new_nbre_pt2,1,2])
    dst_pts_new     = np.zeros_like(src_pts_new)
  
    src_pts_new[:,0,:] = [ src_pts[ii,0,:] for ii in  idx_good_pair]
    dst_pts_new[:,0,:] = [ dst_pts[ii,0,:] for ii in  idx_good_pair]

    M, mask = cv2.findHomography(src_pts_new, dst_pts_new, cv2.RANSAC,5.0)
    try:
        matchesMask = mask.ravel().tolist()
    except AttributeError:
        return   None , src_pts_new, dst_pts_new, 5
   
    return M, src_pts_new, dst_pts_new, 0



#################################################
def warp_img(img, img_ref, temp, temp_ref, mask_helico, tmin_bg, tmax_bg):


    #edges     = np.where( (feature.canny(img,     sigma=6)) & (mask_helico==1), np.ones(img.shape), np.zeros(img.shape)) 
    #edges_ref = np.where( (feature.canny(img_ref, sigma=6)) & (mask_helico==1), np.ones(img.shape), np.zeros(img.shape))


    MIN_MATCH_COUNT = 10
    FLANN_INDEX_KDTREE = 0
    sift = cv2.xfeatures2d.SIFT_create()
        
    # find the keypoints and descriptors with SIFT
    kp1, des1 = sift.detectAndCompute(img,None)
    kp2, des2 = sift.detectAndCompute(img_ref,None)

    bf = cv2.BFMatcher()
    matches  = bf.knnMatch(des1,des2, k=2)
    matches2 = bf.knnMatch(des2,des1, k=2)

    # store all the good matches as per Lowe's ratio test.
    good = []
    for m,n in matches:
        if m.distance < 0.8*n.distance:
            good.append(m)
    
    good2 = []
    for m,n in matches2:
        if m.distance < 0.8*n.distance:
            good2.append(m)

    nbre_match_pt_1 = len(good)
    nbre_match_pt_2 = len(good2)

    kp1_all  = [kp1]*nbre_match_pt_1
    kp2_all  = [kp2]*nbre_match_pt_1
    
    kp1_all2  = [kp1]*nbre_match_pt_2
    kp2_all2  = [kp2]*nbre_match_pt_2

    if (len(good)<MIN_MATCH_COUNT) | (len(good2)<MIN_MATCH_COUNT):
        return   None , None, None , 1
    
    else:
        #print '  nbre match Point = ', len(good)
        src_pts = np.float32([ kp1[m.queryIdx].pt for m,kp1 in zip(good,kp1_all) ]).reshape(-1,1,2)
        dst_pts = np.float32([ kp2[m.trainIdx].pt for m,kp2 in zip(good,kp2_all) ]).reshape(-1,1,2)

        src_pts2 = np.float32([ kp2[m.queryIdx].pt for m,kp2 in zip(good2,kp2_all2) ]).reshape(-1,1,2)
        dst_pts2 = np.float32([ kp1[m.trainIdx].pt for m,kp1 in zip(good2,kp1_all2) ]).reshape(-1,1,2)

        #only keep matching point
        idx_to_keep = []
        pt_to_keep = []
        for ii, pt in enumerate(zip(src_pts[:,0,0],src_pts[:,0,1])):
        
            #remove duplicate
            if pt in pt_to_keep:
                continue

            pts2 = dst_pts2[:,0,:]
            dist1 = np.sqrt(np.sum( (pt-pts2)**2,axis=1))
            idx = np.where(dist1 <= 1)
            if len(idx[0]) > 0:
                idx_ = np.where(dist1 == dist1.min())[0]

                dist2 = np.sqrt(np.sum( (dst_pts[ii,0,:]-src_pts2[idx_,0,:])**2) )
                
                if dist2 <= 2:
                    idx_to_keep.append(ii)
                    pt_to_keep.append(pt)


        new_nbre_pt = len(idx_to_keep)
        src_pts_old = np.copy(src_pts)
        dst_pts_old = np.copy(dst_pts)

        if new_nbre_pt < MIN_MATCH_COUNT:
            return   None , src_pts_old, dst_pts_old, 2

        src_pts     = np.zeros([new_nbre_pt,1,2])
        dst_pts     = np.zeros_like(src_pts)
      
        src_pts[:,0,:] = [ src_pts_old[ii,0,:] for ii in idx_to_keep ]
        dst_pts[:,0,:] = [ dst_pts_old[ii,0,:] for ii in idx_to_keep ]


        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,5.0)
        try:
            matchesMask = mask.ravel().tolist()
        except AttributeError:
            return   None, src_pts, dst_pts, 3

    
        #do the transformation from source to dst, remove the point that ends up to far from their pair and redo the warp
        ############            
        for tmp in [1,2]:
            M, src_pts, dst_pts, flag_ = test_distance_between_pair(M, src_pts, dst_pts, MIN_MATCH_COUNT=MIN_MATCH_COUNT)
            if flag_ != 0:
                return  None , src_pts, dst_pts, flag_
        
        #remove matching point with temperature outside background range
        ############           
        idx_src = np.dstack(np.array(np.round(src_pts,0),dtype=int))[0][:2]; idx_src = [idx_src[1],idx_src[0]]
        src_temp = temp[idx_src]
        idx_dst = np.dstack(np.array(np.round(dst_pts,0),dtype=int))[0][:2]; idx_dst = [idx_dst[1],idx_dst[0]]
        dst_temp = temp_ref[idx_dst]
       
        pts_temp_ok = np.zeros_like(src_pts)
        i_pt_ok = []
        for i_pt in range(src_temp.shape[0]):
            if ((src_temp[i_pt] >= tmin_bg) & (src_temp[i_pt] <= tmax_bg))  &\
               ((dst_temp[i_pt] >= tmin_bg) & (dst_temp[i_pt] <= tmax_bg))  :
                pts_temp_ok[i_pt,0,:] = [1,1]
                i_pt_ok.append(i_pt)
         
        idx = np.where(pts_temp_ok==1)
        new_nbre_pt3 = len(i_pt_ok)
        src_pts_new = src_pts[idx].reshape(new_nbre_pt3,1,2)
        dst_pts_new = dst_pts[idx].reshape(new_nbre_pt3,1,2)

        if new_nbre_pt3 < MIN_MATCH_COUNT:
            return   None , src_pts_new, dst_pts_new, 6
        try:
            M, mask = cv2.findHomography(src_pts_new, dst_pts_new, cv2.RANSAC,5.0)
            matchesMask = mask.ravel().tolist()
        except: 
            pdb.set_trace()
            return   None, src_pts_new, dst_pts_new, 7


        return M, src_pts_new, dst_pts_new, 0



#######################################
def star_warp_and_metrics(args):
    return warp_and_metrics(*args)



#######################################
def warp_and_metrics(frame, frame_ref, id_route_2_1st_ref, M_refs, id_refs, mask_helico, tmin_bg, tmax_bg, verbose=False):

    id_img = frame.id
    img    = frame.img
    temp   = frame.temp

    id_ref   = frame_ref.id
    img_ref  = frame_ref.img
    temp_ref = frame_ref.temp

    flag_warp_failed = False
    M, src_pts, dst_pts, flag_warp = warp_img(img, img_ref, temp, temp_ref, mask_helico, tmin_bg, tmax_bg)
   
    if M is not None: 
        if verbose: print('img {:04d} img_ref {:04d} | final nbre pt = {:4d} | '.format(i_file+1, id_ref, src_pts.shape[0]), end=' ')
        M_2_1stRef = np.copy(M)
         
        for ii in id_route_2_1st_ref + [id_ref]:
            M_2_1stRef=np.dot(np.array(M_refs)[np.where(np.array(id_refs)==ii)][0],M_2_1stRef)
        temp_warp = cv2.warpPerspective(temp, M_2_1stRef, \
                                               (img_ref.shape[1],img_ref.shape[0]), borderValue=0,flags=cv2.INTER_NEAREST)


        idx = np.where( (temp_ref>=tmin_bg) & (temp_ref<=tmax_bg) &\
                        (temp_warp>=tmin_bg) & (temp_warp<=tmax_bg) )
        
        if len(idx[0])==0: 
            flag_warp_failed = True
        else:
            correlation = np.corrcoef(temp_ref[idx],temp_warp[idx])[0][1]
          
            temp_ref_masked  = np.zeros_like(temp_ref) ;  temp_ref_masked[idx]  = temp_ref[idx]
            temp_warp_masked = np.zeros_like(temp_warp);  temp_warp_masked[idx] = temp_warp[idx]

            _, ssim_2d = measure.compare_ssim(temp_ref_masked, temp_warp_masked, win_size=21, full=True)

            ssim = ssim_2d[idx].mean()
            
    else: 
        flag_warp_failed = True
       

    if flag_warp_failed:
        correlation = -999.
        ssim = -999.
        temp_warp = None

    metrics = [correlation, ssim]
        
    #update_plot(id_img, id_ref, temp_warp, temp, temp_ref, \
    #            src_pts, dst_pts, correlation, ssim)
    
    return M, src_pts, dst_pts, temp_warp, flag_warp, metrics



###################################
def update_plot(id_img, id_ref, temp_warp, img_, img_ref_, src_pts, dst_pts, correlation, ssim):
    ax = plt.subplot2grid((2,2), (0,0), rowspan=2)
    ax.imshow(temp_warp.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r,vmin=tmin_bg,vmax=tmax_bg)
    ax.set_title('id {:04d} - ssim = {:5.3f} corr = {:5.3f} \n tmin, tmax = {:3.1f},{:3.1f}'.format(id_img, ssim, correlation, temp_warp.min(), temp_warp.max()))
    
    ax = plt.subplot2grid((2,2), (0,1))
    ax.imshow(img_.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
    ax.scatter(src_pts[:,0,1],src_pts[:,0,0],marker='o',s=80,facecolors='none',edgecolors='r')
    ax.set_title('id {:04d}'.format(id_img))
    ax.set_xlim(0,img_.shape[0])
    ax.set_ylim(0,img_.shape[1])

    ax = plt.subplot2grid((2,2), (1,1))
    ax.imshow(img_ref_.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
    ax.scatter(dst_pts[:,0,1],dst_pts[:,0,0],marker='o',s=80,facecolors='none',edgecolors='r')
    ax.set_title('id_ref {:04d}'.format(id_ref))
    ax.set_xlim(0,img_.shape[0])
    ax.set_ylim(0,img_.shape[1])

    plt.draw()
    plt.pause(.01)

    return 0



#################################################
def create_mask_helico_leg(filenames,tmin_bg,tmax_bg):
    
    print('create mask to remove helico legs')
    mask = np.zeros([382, 288])
    for ii, filename in  enumerate(filenames):
        print('\r {:5.2f}'.format(old_div(100.*ii,len(filenames))), end=' ') 
        sys.stdout.flush()
        time_date,time_igni,temp = np.load(filename)

        gray = convert_2_uint8(temp,tmin_bg,tmax_bg)
       
        edges = feature.canny(gray, sigma=6)
        
        mask_ = np.where(edges,np.ones(edges.shape),np.zeros(edges.shape))
        idx = np.where(mask_==1)
        mask[idx] += 1
    
    print('done     ')
    nx,ny = mask.shape
    sbox = 5
    idx = np.where(mask<2)
    for ii,jj in zip(idx[0],idx[1]):
        ii_l = max([0,ii-sbox])
        ii_r = min([nx,ii+sbox])+1
        jj_l = max([0,jj-sbox])
        jj_r = min([ny,jj+sbox])+1

        if jj < 100: 
            continue
            
        if mask[ii_l:ii_r,jj_l:jj_r].max() == 1: 
            mask[ii,jj] = 0
    
    return mask



#################################################
class loadFrame(object):

    def __init__(self, id_file, filenames,  trange=None):

        time_date, time_igni, temp = np.load(filenames[id_file])
       
        if trange is not None:
            tmin_bg,tmax_bg = trange
        else:
            tmin_bg,tmax_bg = temp.min(), temp.max()

        img = convert_2_uint8(temp,tmin_bg,tmax_bg)
       
        edges = feature.canny(img, sigma=6)

        self.id   = id_file
        self.time_igni = time_igni
        self.time_date = time_date
        self.temp = temp
        self.img  = img




#################################################
if __name__ == "__main__":
#################################################

    
    #set env
    ###################################
    parser = argparse.ArgumentParser(description='this is the driver of the FireScene generator algo.')
    parser.add_argument('-i','--input', help='Input simulation name',required=True)
    parser.add_argument('-p','--parallel', help='flag for multiprocessing',required=False)
    args = parser.parse_args()

    #define FireName
    if args.input.isdigit():
        if args.input == '1':
            FireName = 'test'
        elif args.input == '2':
            FireName = 'fireFlux' 
        elif args.input == '3':
            FireName = 'knp14_skukuza6' 
        else:
            print('number not defined')
            sys.exit()
    else:
        FireName = args.input

    #define flag_parallel
    if args.parallel is None:
        flag_parallel = True
    else: 
        if  args.parallel in ['true', 'TRUE' , 'True' , '1', 't', 'y', 'yes', 'yeah', 'yup', 'certainly', 'uh-huh']:
            flag_parallel = True
        else:
            flag_parallel = False


    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('')
    print('run georeferencing OPTRIS ')
    print('         for ', FireName)
    print('         flag_parallel:', flag_parallel)
    print('')
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    inputConfig = importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()
    if 'params_model' in list(inputConfig.__dict__.keys()):
        if (inputConfig.params_model['Atm_model_name'] == 'FDS') & (inputConfig.params_2DFS['root'] == 'na'): 
            inputConfig.params_2DFS['root'] =  inputConfig.params_model['input_dir']

    if socket.gethostname() == 'ubu':
        inputConfig.params_2DFS['root'] = '/media/ronan/2BD009BC1FECD50C/2014_SouthAfrica/'
    
    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] 
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 



    #input
    ###########
    dir_in       = root_data     + 'helicopter_optris/'
    dir_out_lwir = root_postproc + 'LWIR/'
    ensure_dir(dir_out_lwir)
    flag_save_npy  = False
    flag_applyMask = False



    #read ignition time
    ############
    file_ignition_time = root_data + 'ignition_time.dat'
    f = open(file_ignition_time,'r')
    lines = f.readlines()
    ignitionTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[0].rstrip(), "%Y-%m-%d_%H:%M:%S")
    endTime = datetime.datetime.strptime(inputConfig.params_2DFS['fire_date']+'_'+lines[1].rstrip(), "%Y-%m-%d_%H:%M:%S")
    fire_durationTime = (endTime-ignitionTime).total_seconds()



    #read time diff
    ############
    #load time difference 
    delta_t_vis_lwir, delta_t_vis_mir = timeShift.get_time_shift_vis_lwir_mir(FireName,inputConfig)
    delta_t_lwir_mir = delta_t_vis_lwir - delta_t_vis_mir



    dir_out_lwir_png = dir_out_lwir + 'raw_data/png/'
    dir_out_lwir_npy = dir_out_lwir + 'raw_data/npy/'
    ensure_dir(dir_out_lwir_png)
    ensure_dir(dir_out_lwir_npy)
    
    dir_out_lwir_png2 = dir_out_lwir + 'denoised_data/png/'
    dir_out_lwir_npy2 = dir_out_lwir + 'denoised_data/npy/'
    ensure_dir(dir_out_lwir_png2)
    ensure_dir(dir_out_lwir_npy2)

    dir_out_lwir_png3 = dir_out_lwir + 'warp_data/png/'
    dir_out_lwir_npy3 = dir_out_lwir + 'warp_data/npy/'
    ensure_dir(dir_out_lwir_png3)
    ensure_dir(dir_out_lwir_npy3)



    #save npy
    ############
    if flag_save_npy:
        filenames = sorted(glob.glob(dir_in+'*.csv'))
        for filename in filenames:
            
            #load_file
            if not(os.path.isfile(dir_out_lwir_npy+os.path.basename(filename).split('.')[0]+'.npy')):
                time_date, optris_temp = read_optris(filename)
                time_igni = (time_date-ignitionTime).total_seconds() - delta_t_lwir_mir
        
                if time_igni < - 180: 
                    continue
                print(filename)
             

                #save
                np.save(dir_out_lwir_npy+os.path.basename(filename).split('.')[0],[time_date,time_igni,optris_temp])


                #plot
                plot_optris(optris_temp,dir_out_lwir_png,filename)


    
    #get mask of faulty pixel
    ##############
    if not(os.path.isfile(dir_out_lwir_npy+'stack_diff_with_mean_nb_temp_preburn_frame.npy')):
        filenames = sorted(glob.glob(dir_out_lwir_npy+'*.npy'))
        for i_file, filename in enumerate(filenames):
            
            #open file
            time_date,time_igni,optris_temp = np.load(dir_out_lwir_npy+os.path.basename(filename).split('.')[0]+'.npy')
            
            #create mask
            if i_file == 0: 
                stack_diff_with_mean_nb_temp = np.zeros(list(optris_temp.shape)+[len(filenames)])-999
            print(time_igni)
            if time_igni < 0:
                neighbor_temp = running_mean_neighbor(optris_temp)
                stack_diff_with_mean_nb_temp[:,:,i_file] = optris_temp - neighbor_temp
            else:
                break
        stack_diff_with_mean_nb_temp = stack_diff_with_mean_nb_temp[:,:,:i_file]
        np.save(dir_out_lwir_npy+'stack_diff_with_mean_nb_temp_preburn_frame',stack_diff_with_mean_nb_temp)
    else:
        stack_diff_with_mean_nb_temp = np.load(dir_out_lwir_npy+'stack_diff_with_mean_nb_temp_preburn_frame.npy')

    mean = np.mean(stack_diff_with_mean_nb_temp,axis=2)
    std  = np.std(stack_diff_with_mean_nb_temp,axis=2)

    mask = np.where( (std<10.) & ((mean<-3)|(mean>3)), mean*np.ones(mean.shape), np.zeros(mean.shape) ) 
   


    #apply mask
    ##############
    if flag_applyMask:
        #consider other denoise algo like: http://docs.opencv.org/trunk/d5/d69/tutorial_py_non_local_means.html
        filenames = sorted(glob.glob(dir_out_lwir_npy+'*.npy'))
        #plt.ion()
        #plt.figure(figsize=(16,8))
        for i_file, filename in enumerate(filenames):
            
            if os.path.basename(filename) == 'stack_diff_with_mean_nb_temp_preburn_frame.npy': 
                continue

            #open file
            time_date,time_igni,optris_temp = np.load(dir_out_lwir_npy+os.path.basename(filename).split('.')[0]+'.npy')

            #apply filter
            optris_temp_corr = optris_temp + -1 * mask

            #ax = plt.subplot(121)
            #ax.imshow(optris_temp.T,origin='lower',interpolation='nearest',vmin=-5,vmax=150)
            #ax = plt.subplot(122)
            #ax.imshow(optris_temp_corr.T,origin='lower',interpolation='nearest',vmin=-5,vmax=150)
            #plt.draw()
            #plt.pause(0.01)
                  
            if time_igni >= 0:
                #save
                np.save(dir_out_lwir_npy2+os.path.basename(filename).split('.')[0],[time_date,time_igni,optris_temp_corr])

                #plot
                plot_optris(optris_temp_corr,dir_out_lwir_png2,filename)

        #plt.ioff()



    #test sift 
    ##############
    filenames = sorted(glob.glob(dir_out_lwir_npy2+'*.npy'))
   
    tmin_bg = 20
    tmax_bg = 50
    trange = [tmin_bg, tmax_bg]
    if not(os.path.isfile(dir_out_lwir_npy2+'mask_helico.npy')):
        mask_helico = create_mask_helico_leg(filenames,20,tmax_bg)
        np.save(dir_out_lwir_npy2+'mask_helico',mask_helico)
    else:
        mask_helico = np.load(dir_out_lwir_npy2+'mask_helico.npy')


    #init
    frame_ref = loadFrame(0, filenames, trange)

    plt.ion()
    fig = plt.figure(figsize=(14,8))
    
    frame_refs = [frame_ref]
    M_refs    = [np.identity(3)]
    id_refs   = [frame_ref.id]
    id_route_2_1st_refs = [[]]
    
    count_id_refs = np.zeros(len(filenames),dtype=np.int)
    count_id_refs[0] = 1

    i_warp = 0
    for i_file, filename in enumerate(filenames[1:]):
   
        #time_date,time_igni,temp = np.load(filename)
        #img = convert_2_uint8(temp,tmin_bg,tmax_bg) 
        #id_img = i_file + 1
        
        frame = loadFrame(i_file+1, filenames, trange)

        flag_while          = True
        flag_while_first_go = True
        while flag_while:
            #print np.argsort(count_id_refs)[::-1][:8], 

            id_ref   = id_refs[i_warp] 
            M_ref    = M_refs[i_warp]
            id_route_2_1st_ref = id_route_2_1st_refs[i_warp] 
           
            frame_ref = frame_refs[i_warp]

            M, src_pts, dst_pts,    \
               temp_warp, flag_warp, metrics = \
                              warp_and_metrics(frame, frame_ref, id_route_2_1st_ref,         \
                                               M_refs, id_refs, mask_helico, tmin_bg, tmax_bg,verbose=True )
          
            metric1 = metrics[0] # correlation
            metric2 = metrics[1] # ssim 
            
            metric1_good = .7 ; metric1_good4ref = .72
            metric2_good = .6

            print('{:5.3f} {:5.3f} | '.format(*metrics), end=' ') 
            sys.stdout.flush()
            update_plot(frame.id, frame_ref.id, temp_warp, frame.img, frame_ref.img, src_pts, dst_pts, metric1, metric2)
            if (metric1 >= metric1_good) & (metric2 >= metric2_good):
                
                print('ok', end=' ')
                fig.savefig(dir_out_lwir_png3+'imgWarp_{:04d}_{:04d}.png'.format(frame.id,frame_ref.id))
                
                #save
                np.save(dir_out_lwir_npy3+os.path.basename(filename).split('.')[0],[frame.time_date,frame.time_igni,temp_warp,metric1,metric2])

                if metric1 >= metric1_good4ref:
                    print(' *', end=' ') 
                    id_refs.append(frame.id)
                    M_refs.append(M)
                    id_route_2_1st_refs.append(id_route_2_1st_ref + [frame_ref.id])

                    i_warp = np.where(np.array(id_refs) == frame_ref.id )[0][0]
                    count_id_refs[frame_ref.id] += 1
                print('')
                break
            
            else:
                #run on all available ref
                print('\r                                                              \r', end=' ')               
                print('img {:04d}'.format(frame.id), end=' ')
                args = []
                args_stat = []
                for frame_ref, id_route_2_1st_ref in zip(frame_refs, id_route_2_1st_refs):
                    args.append( (frame, frame_ref, id_route_2_1st_ref,  \
                                  M_refs, id_refs, mask_helico, tmin_bg, tmax_bg                                  ),)
                    args_stat.append(count_id_refs[id_ref])

                flag_ref_found = False
                cpus = multiprocessing.cpu_count()

                bunch_of_id_ref = np.array_split( np.argsort(np.array(args_stat))[::-1], max([1,old_div(np.array(args_stat).shape[0],(2*cpus))]))
                results = []
                for i_bunch, id_ref_guess in enumerate(bunch_of_id_ref):

                    args_here = []
                    frame_refs_here = []
                    id_refs_here = []
                    for ii in id_ref_guess:
                        args_here.append(args[ii])
                        id_refs_here.append(args[ii][1].id)
                        frame_refs_here.append(args[ii][1])

                    if flag_parallel: 
                        # set up a pool to run the parallel processin_g
                        pool = multiprocessing.Pool(processes=cpus)
                       
                        # then the map method of pool actually does the parallelisation  
                        results_here = pool.map(star_warp_and_metrics, args_here)
                        pool.close()
                        pool.join()
                       
                    else:     
                        results_here = []
                        for arg in args_here:
                            results_here.append(star_warp_and_metrics(arg))
                    
                    metric1_all = []; metric2_all = []
                    for i_res,result in enumerate(results_here):
                        M, src_pts, dst_pts, temp_warp, flag_warp, metrics =  result
                        metric1_all.append(metrics[0])
                        metric2_all.append(metrics[1])
                   
                    idx_best_match_ = np.where( (np.array(metric1_all)>.5) & (np.array(metric2_all)>.5) )
                    if len(idx_best_match_[0]) != 0 : 

                        idx = np.array(metric1_all)[idx_best_match_].argmax()
                        idx_best_match = idx_best_match_[0][idx]

                        M, src_pts, dst_pts, temp_warp, flag_warp, metrics =  results_here[idx_best_match]
                    
                        print('img_ref {:04d} |                      | '.format(id_refs_here[idx_best_match]), end=' ')
                        metric1      = metrics[0]
                        metric2      = metrics[1]
                        print('{:5.3f} {:5.3f} | '.format(*metrics), end=' ') 
              
                        if metric1 >= metric1_good: 
                            break
                        
                    print('\r                                                              \r', end=' ')               
                    print('img {:04d}'.format(frame.id), end=' ')
                    for res in results_here:
                        results.append(res)

                if metric1 >= metric1_good:
                    update_plot(frame.id, id_refs_here[idx_best_match], temp_warp, frame.img, frame_refs_here[idx_best_match].img, \
                                src_pts, dst_pts, metric1, metric2)
                    fig.savefig(dir_out_lwir_png3+'imgWarp_{:04d}_{:04d}.png'.format(frame.id,id_refs_here[idx_best_match]))
                    
                    #save
                    np.save(dir_out_lwir_npy3+os.path.basename(filename).split('.')[0],[frame.time_date,frame.time_igni,temp_warp,metric1,metric2])

                    #save good image
                    print('ok', end=' ')
                    if metric1 >= metric1_good4ref:
                        print(' *', end=' ') 
                        id_refs.append(frame.id)
                        M_refs.append(M)
                        id_route_2_1st_refs.append(id_route_2_1st_ref + [id_refs_here[idx_best_match]] )
            
                        i_warp = np.where( np.array(id_refs) == id_refs_here[idx_best_match])[0][0]
                        count_id_refs[id_refs_here[idx_best_match]] += 1

                    print('')
                    break
                
                else:

                    metric1_alls = []; metric2_alls = []
                    for i_res,result in enumerate(results):
                        M, src_pts, dst_pts, temp_warp, flag_warp, metrics =  result
                        metric1_alls.append(metrics[0])
                        metric2_alls.append(metrics[1])
                    
                    idx_best_match_ = np.where( (np.array(metric1_alls)>.5) & (np.array(metric2_alls)>.5) )
                    if len(idx_best_match_[0]) != 0 : 

                        idx = np.array(metric1_alls)[idx_best_match_].argmax()
                        idx_best_match = idx_best_match_[0][idx]

                        M, src_pts, dst_pts, temp_warp, flag_warp, metrics =  results[idx_best_match]
                        
                        print('img_ref {:04d} |                      | '.format(id_refs[idx_best_match]), end=' ')
                        metric1      = metrics[0]
                        metric2      = metrics[1]
                        
                        update_plot(frame.id, id_refs[idx_best_match], temp_warp, frame.img, frame_refs_here[idx_best_match].img, \
                                    src_pts, dst_pts, metric1, metric2)
                        fig.savefig(dir_out_lwir_png3+'imgWarp_{:04d}_{:04d}.png'.format(frame.id,id_refs[idx_best_match]))
                        
                        #save
                        np.save(dir_out_lwir_npy3+os.path.basename(filename).split('.')[0],[frame.time_date,frame.time_igni,temp_warp,metric1,metric2])
                        print('{:5.3f} {:5.3f} | '.format(*metrics), end=' ') 
                        
                        print('least worst')
                        i_warp = 0
                        flag_while = False
                    
                    else:
                        print('pass')
                        i_warp = 0
                        flag_while = False

