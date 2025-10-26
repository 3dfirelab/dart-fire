from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from builtins import object
from past.utils import old_div
import numpy as np
import cv2
import img_scale
import glob 
import matplotlib as mpl
#mpl.use('Agg')
import matplotlib.pyplot as plt 
import sys
from skimage import feature, measure
import fireScene2D as fS2D
import os 
import pdb 
import scipy
import transformation 
import multiprocessing
import pandas 



#################################################
def get_cam_loc_angle(rvec,tvec):
    
    rotM_cam = cv2.Rodrigues(rvec)[0]
    cameraPosition = np.array(-(np.matrix(rotM_cam).T * np.matrix(tvec)))
   
    tmp = transformation.euler_from_matrix(rotM_cam,'rzyz')
    cameraAngle = [180 + 180/3.14*tmp[1], -tmp[2]*180/3.14, (tmp[0]*180/3.14)-90]
    
    return cameraPosition, cameraAngle



#################################################
def get_camera_intrinsec_distortion_matrix(cameraDimension, cameraLens ):

    # Focal length, sensor size (mm and px)
    pix_width  = cameraDimension[0]  # sensor width
    pix_height = cameraDimension[1]  # sensor height
    sensor_width  = 10.                  # mm
    sensor_height = sensor_width * 3./4  # mm

    f = old_div((.5*sensor_width),np.tan(old_div((3.14/180) * cameraLens,2)))
    #print 'focal', f, 

    # set center pixel
    u0 = int(pix_width / 2.0)
    v0 = int(pix_height / 2.0)

    # determine values of camera-matrix
    mu = old_div(pix_width, sensor_width) # px/mm
    alpha_u = f * mu # px

    mv = old_div(pix_height, sensor_height) # px/mm
    alpha_v = f * mv # px

    # Distortion coefs 
    D = np.array([[0.0, 0.0, 0.0, 0.0, 0.e0]])

    # Camera matrix
    K = np.array([[alpha_u, 0.0, u0],
                  [0.0, alpha_v, v0],
                  [0.0, 0.0, 1.0]])

    return K, D



###################################################
def homography_2_pause(H,K,D,img):

    nx,ny = img.shape

    cam_ = np.mgrid[0:nx,0:ny].T.reshape(-1,2)
    coord_pts_in_raw = np.array(np.dstack([cam_[:,0],ny-1-cam_[:,1]]),dtype= np.float32).reshape(-1,1,2)
    
    #apply undistortion
    coord_pts_in = cv2.undistortPoints(coord_pts_in_raw, K, D, P=K)
  
    #apply homography
    coord_pts_out = cv2.perspectiveTransform(coord_pts_in,H)
    coord_pts_out = coord_pts_out.reshape(-1,2)
    
    #set array for solvePnp
    cam_2   = np.array(coord_pts_in_raw[:,0,:],dtype=np.float32)
    world_2 = np.zeros([cam_2.shape[0],cam_2.shape[1]+1],dtype=np.float32)
    world_2[:,:2] = coord_pts_out
    flag, rvec, tvec = cv2.solvePnP(world_2, cam_2, K, D)


    return [rvec,tvec]
 



#############################################
def get_energy(img_warp,img_ref):

    idx_ref  = np.where( (img_ref>0)  & (img_ref<=100) )
    mask_ref = np.zeros(img_ref.shape); mask_ref[idx_ref] = 1
    
    idx_warp = np.where( (img_warp>0) & (img_warp<100) )
    mask_warp = np.zeros(img_warp.shape); mask_warp[idx_warp] = 1
    
    residual = (mask_ref-mask_warp)**2

    return residual.sum(), residual, mask_ref, mask_warp




#############################################
def get_residual(coeffs,*params):
 
    tvec,frame,K,D,frame_ref,trange,coeff_m,coeff_p,flag_plot = params

    rvec0,rvec1,rvec2 = coeff_m*coeffs + coeff_p

    pause = [ np.array([[rvec0,rvec1,rvec2]]).T, tvec ] 
    img_warp = warp_from_pause(pause,frame.img,K,D)

    energy, residual, mask_ref, mask_warp  = get_energy(img_warp,frame_ref.img)

    if flag_plot:
        plt.clf()
        plt.imshow( (mask_ref-mask_warp).T,origin='lower',interpolation='nearest')
        plt.draw()
        plt.pause(0.001)

    print(coeffs[:], energy)

    return energy




#############################################
def warp_from_pause(pause,img,K,D):

    nx,ny = img.shape

    rvec = pause[0]
    tvec = pause[1]

    grid = np.mgrid[0:nx,0:ny].T.reshape(-1,2)
    world = np.zeros([grid.shape[0],grid.shape[1]+1],dtype=np.float32)
    world[:,:2] = grid
    world = np.dstack((world[:,0],world[:,1],world[:,2]))
    
    cam ,_ = cv2.projectPoints(world, rvec, tvec, K, D)

    src_pts_in = np.array(cam[:,0,:].T,dtype=np.float32)
    dst_pts_in = np.array(world.T,dtype=np.float32)

    src_pts = np.dstack((src_pts_in[0,:],src_pts_in[1,:]))
    src_pts = np.array(src_pts,dtype= np.float32).reshape(-1,1,2)
    
    dst_pts = np.dstack((dst_pts_in[0,:],dst_pts_in[1,:]))
    dst_pts = np.array(dst_pts,dtype= np.float32).reshape(-1,1,2)
    
    M, mask = cv2.findHomography(src_pts,dst_pts, cv2.RANSAC,5.0)
    img_geo = cv2.warpPerspective(img, M, (img.shape[1],img.shape[0]),\
                              borderValue=0,flags=cv2.INTER_NEAREST)
    
    return img_geo


#################################################
def convert_2_uint8(x,xrange_):
    xmin, xmax = xrange_
    m = xmax-xmin
    p = xmin
    x_01 = img_scale.sqrt( old_div((x-p),m)  , scale_min=0, scale_max=1)
    return np.array(np.round(x_01*255,0),dtype=np.uint8)
  


#################################################
def get_feature(frame,trange):
    gray = frame.img
    temp = frame.temp
    tmin_bg,tmax_bg = trange 

    p00 = cv2.goodFeaturesToTrack(gray, mask = None, **feature_params)
    
    #only kepp point in good tempreature range
    idx = np.array(p00[:,0,:],dtype=np.int64)
    temp_ = temp[(idx[:,1],idx[:,0])]
    idx_temp_ok = np.where( (temp_>=tmin_bg) & (temp_<=tmax_bg) )[0]
    nbrept_remove_badTemp = p00.shape[0]-len(idx_temp_ok)
    #print 'remove bad temp pts :', p00.shape[0]-len(idx_temp_ok)
    p00 = p00[idx_temp_ok,:,:]

    #remove point to close from the helico legs
    nbrept_remove_helico = 0
    idx_helico = np.where(frame.edges==1)
    if len(idx_helico[0]) != 0: 
        tree_neighbour    = scipy.spatial.cKDTree(list(zip(idx_helico[1],idx_helico[0]))) # all point tree
        flag_pt_ok = np.zeros(p00.shape[0])
        for i_pt in range(p00.shape[0]):
            pt = p00[i_pt,0,:]
            d_, inds_ = tree_neighbour.query(pt, k = 3)
            if min(d_) < 10:
                flag_pt_ok[i_pt] = 1

        idx_helico_ok = np.where(flag_pt_ok==0)[0]
        nbrept_remove_helico = p00.shape[0]-len(idx_helico_ok)
        #print 'remove pts near helico legs:',p00.shape[0]-len(idx_helico_ok)
        p00 = p00[idx_helico_ok,:,:]

    return p00, nbrept_remove_badTemp, nbrept_remove_helico



#################################################
def create_mask_helico_leg(filenames,trange,trangeLowContrast):
    
    print('create mask to remove helico legs')
    mask = np.zeros(loadFrame(00,filenames,trange, trangeLowContrast).imgLowContrast.shape)
    for ii, filename in  enumerate(filenames):
        print('\r {:5.2f}'.format(old_div(100.*ii,len(filenames))), end=' ') 
        sys.stdout.flush()
        frame = loadFrame(ii,filenames,trange,trangeLowContrast) 

        edges = feature.canny(frame.imgLowContrast, sigma=6)
        
        mask_ = np.where(edges,np.ones(edges.shape),np.zeros(edges.shape))
        idx = np.where(mask_==1)
        mask[idx] += 1

        #plt.imshow(edges.T,origin='lower')
        #plt.draw()
        #plt.pause(0.001)
    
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


#####################################################
def idx_ssim_ok(mask_data_combined,winsize):

    def test_func(values):
        if 0 in values:
            return 0
        else:
            return 1 

    def padwithzeros(vector, pad_width, iaxis, kwargs):
        vector[:pad_width[0]] = 0
        vector[-pad_width[1]:] = 0
        return vector

    footprint = np.ones([winsize,winsize])


    x_padded = np.lib.pad(mask_data_combined, winsize, padwithzeros)

    return  np.array( scipy.ndimage.generic_filter(x_padded, test_func, footprint=footprint)[winsize:-winsize,winsize:-winsize], dtype=bool )



#################################################
class loadFrame(object):

    def __init__(self, id_file, filenames,  trange, trangeLowContrast, mask_helico=None, res_factor=1):

        time_date, time_igni, temp_raw = np.load(filenames[id_file])
       
        temp = np.zeros([temp_raw.shape[0]+100,temp_raw.shape[1]+100])
        temp[50:-50,50:-50] = temp_raw
        nx,ny = temp.shape
      
        if mask_helico is not None: 
            mask_data = np.zeros_like(temp)
            mask_data[50:-50,50:-50] = 1

        img             = convert_2_uint8(temp,trange)
        imgLowContrast  = convert_2_uint8(temp_raw,trangeLowContrast)
       
        self.id   = id_file
        self.time_igni = time_igni
        self.time_date = time_date

         # change min dist in get_feature if res is changed here
        self.temp            = fS2D.downgrade_resolution_4nadir(temp          , np.zeros([old_div(nx,res_factor),old_div(ny,res_factor)]) , flag_interpolation='max' )  
        self.img             = fS2D.downgrade_resolution_4nadir(img           , np.zeros([old_div(nx,res_factor),old_div(ny,res_factor)]) , flag_interpolation='max' )
        self.imgLowContrast  = imgLowContrast
      
        if mask_helico is not None: 
            #find edge of the helico leg
            edges_ = feature.canny(imgLowContrast, sigma=6)
            edges = np.zeros_like(edges_)
            idx = np.where( (edges_==1) & (mask_helico>=1) )
            edges[idx] = 1
            edges_big = np.zeros_like(temp)
            edges_big[50:-50,50:-50] = edges
            self.edges = edges_big

            #set mask no data
            idx_helico = np.where(self.edges==1)
            if len(idx_helico[0])>0:
                tree_neighbour    = scipy.spatial.cKDTree(list(zip(idx_helico[0],idx_helico[1]))) # all point tree
                mask_low_temp = np.where(self.img<=5,np.ones_like(self.img),np.zeros_like(self.img))
                s = [[1,1,1], \
                     [1,1,1], \
                     [1,1,1]] # for diagonal
                labeled, num_cluster = scipy.ndimage.label(mask_low_temp, structure=s )
                mask_low_temp_no_small_cluster = np.zeros_like(mask_low_temp)
                for i_cluster in range(num_cluster):
                    idx = np.where(labeled==i_cluster+1)
                    if len(idx[0])>100:
                        mask_low_temp_no_small_cluster[idx] = 1
                idx = np.where(mask_low_temp_no_small_cluster==1)
                for ii,jj in zip(idx[0],idx[1]):
                    pt = [ii,jj]
                    d_, inds_ = tree_neighbour.query(pt, k = 3)
                    if min(d_) < 15:
                        mask_data[ii,jj] = 0

                labeled, num_cluster = scipy.ndimage.label(mask_data, structure=s )
                for i_cluster in range(num_cluster):
                    idx = np.where(labeled==i_cluster+1)
                    if len(idx[0])<100:
                        mask_data[idx] = 0

                #idx_high_temp = np.where(temp>trange[1])
                #mask_data[idx_high_temp] = 0

                #plt.clf()
                #plt.imshow(mask_data.T, origin='lower')
                #plt.imshow(np.ma.masked_where(self.edges!=1,self.edges).T, origin='lower', cmap=mpl.cm.Greys_r)
                #plt.draw()
                #pdb.set_trace()

            self.mask_data = mask_data


    def set_feature(self,trange):
        self.feature, self.nbrept_badTemp, self.nbrept_helico = get_feature(self,trange)


    def set_warp(self,input_):
        self.warp = input_

    def set_homography_to_ref(self,input_):
        self.H2Ref = input_



dir_out_lwir_npy2 = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/LWIR/denoised_data/npy/'
#dir_out_lwir_npy2 = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/LWIR/warp_data/npy/'

plt.ion()
if not(plt.fignum_exists(1)):
    fig = plt.figure(figsize=(16,8))
else:
    fig = plt.figure(1)

filenames = sorted(glob.glob(dir_out_lwir_npy2+'*.npy'))
tmin_bg = 25
tmax_bg = 50
trange        = [tmin_bg,tmax_bg]
trange_lowContrast = [tmin_bg-5,tmax_bg]

if not(os.path.isfile(dir_out_lwir_npy2+'mask_helico.npy')):
    mask_helico = create_mask_helico_leg(filenames, trange, trange_lowContrast)
    np.save(dir_out_lwir_npy2+'mask_helico',mask_helico)
else:
    mask_helico = np.load(dir_out_lwir_npy2+'mask_helico.npy')

# params for ShiTomasi corner detection
feature_params = dict( maxCorners = 150,
                       qualityLevel = 0.3,
                       minDistance = 7,
                       blockSize = 11 )

# Parameters for lucas kanade optical flow
lk_params = dict( winSize  = (31,31),
                  maxLevel = 7,
                  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))


# Create some random colors
color = np.random.randint(0,255,(500,3))

# Take first frame and find corners in it
frame_ref00 = loadFrame(0,filenames, trange, trange_lowContrast, mask_helico)
frame_ref00.set_warp(frame_ref00.img)
frame_ref00.set_homography_to_ref(np.identity(3))

i_file = 1
nx, ny = frame_ref00.img.shape
frames_ref = [frame_ref00]
while(1):
    
    frame = loadFrame(i_file, filenames, trange, trange_lowContrast, mask_helico)
    frame.set_feature(trange)
    p0 = frame.feature
    print(frame.id, end=' ')  
    #good_new = []
    #good_old = []
    good_new = np.copy(p0)
    good_old = np.zeros(list(p0.shape)+[len(frames_ref)]) - 999
    nbrept_badLoc= 0; nbrept_badTemp2 = 0
    for i_frame_ref, frame_ref in  enumerate(frames_ref):

        # calculate optical flow
        p1,  st, err = cv2.calcOpticalFlowPyrLK(frame.img     , frame_ref.img, p0, None, **lk_params)
        p0r, st, err = cv2.calcOpticalFlowPyrLK(frame_ref.img, frame.img     , p1, None, **lk_params)
        d = np.sqrt( ((p0[:,0,:]-p0r[:,0,:])**2).sum(-1) )

        good = np.where( (d < 1)                          &\
                         (p1[:,0,0]>=0) & (p1[:,0,0]<=ny) &\
                         (p1[:,0,1]>=0) & (p1[:,0,1]<=nx), \
                         np.ones(d.shape,dtype=bool), np.zeros(d.shape,dtype=bool) )
        nbrept_badLoc += len(np.where( good == False)[0])

        #average temperature at each good point on both side
        sbox=5
        idx_t1 = (np.array(np.round(p1[good,0,1],0),dtype=int),np.array(np.round(p1[good,0,0],0,),dtype=int))
        for i,j in zip(idx_t1[0],idx_t1[1]):
            i_l = max([0,i-sbox]); i_r = min([i+sbox,nx])
            j_l = max([0,j-sbox]); j_r = min([j+sbox,nx])
            t1 = frame_ref.temp[i_l:i_r,j_l:j_r].mean()

        idx_t0 = (np.array(np.round(p0[good,0,1],0),dtype=int),np.array(np.round(p0[good,0,0],0,),dtype=int))
        for i,j in zip(idx_t0[0],idx_t0[1]):
            i_l = max([0,i-sbox]); i_r = min([i+sbox,nx])
            j_l = max([0,j-sbox]); j_r = min([j+sbox,nx])
            t0 = frame.temp[i_l:i_r,j_l:j_r].mean()

        idx_temp_diff = np.where( abs( old_div((t0-t1),t0) ) > .1 )
        nbrept_badTemp2 += len(idx_temp_diff[0])
        good[idx_temp_diff] = False

        # Select good points
        p1_good = p1[good,:,:] 
        p0_good = p0[good,:,:] 

        # convert point from ref to ref00
        p1_good_on_ref00 = cv2.perspectiveTransform(p1_good,frame_ref.H2Ref)

        good_old[good,:,:,i_frame_ref] = p1_good_on_ref00[:,:,:] 
        
        '''
        print i_frame_ref,  len(good_old),len(good_new),len(np.where(good)[0]) 
       
        plt.clf()
        ax = plt.subplot2grid((2,2), (0,1))
        ax.imshow(frame.img.T,origin='lower',cmap=mpl.cm.Greys_r)
        ax.scatter(frame.feature[good][:,1],frame.feature[good][:,0],marker='o',s=80,facecolors='none',edgecolors='r')
        ax.set_title('{:04d}'.format(frame.id))
        
        ax = plt.subplot2grid((2,2), (1,1))
        ax.imshow(frame_ref.warp.T,origin='lower',cmap=mpl.cm.Greys_r)
        ax.scatter(p1[good][:,1],p1[good][:,0],marker='o',s=80,facecolors='none',edgecolors='r')
        ax.set_title('{:04d}'.format(frame_ref.id))

        plt.draw()
        plt.pause(0.001)
        pdb.set_trace()
        '''
    good_new = np.array(good_new[:,0,:])

    good_old = good_old[:,0,:,:]
    good_old_tmp = np.array( np.zeros_like(good_new)- 999, dtype=np.dtype([('Mean',np.float32),('Std',float)]))
    good_old_tmp = good_old_tmp.view(np.recarray)
    for ipt in range(good_old.shape[0]):
        
        good_old_ipt_all = good_old[ipt,:,:].reshape(2,-1)
        idx_ok = np.where( (good_old_ipt_all[0,:]>=0) & (good_old_ipt_all[1,:]>=0) )[0]
        if len(idx_ok) > 0:
            good_old_tmp.Mean[ipt,:] = good_old_ipt_all[:,idx_ok].mean(axis=1)
            good_old_tmp.Std[ipt,:] = good_old_ipt_all[:,idx_ok].std(axis=1)

    idx = np.where( (good_old_tmp.Mean[:,0] > 0) & (good_old_tmp.Mean[:,1] > 0) )[0]
    good_new = good_new[idx,:]
    good_old_final = good_old_tmp.Mean[idx,:]
    
    good_new_4plot = np.copy(good_new) #pandas.DataFrame( good_new).drop_duplicates().values

    H_new, _ = cv2.findHomography(good_new, good_old_final, cv2.RANSAC,5.0)
    if H_new is None: 
        i_file += 1
        print('')
        continue
    img_warp = cv2.warpPerspective(frame.img, H_new, \
                                     (ny,nx),\
                                     borderValue=0,flags=cv2.INTER_NEAREST)
    
    mask_data_warp = cv2.warpPerspective(frame.mask_data, H_new, \
                                     (ny,nx),\
                                     borderValue=0,flags=cv2.INTER_NEAREST)

    idx_ssim = np.where( (frames_ref[-1].mask_data==1) & (mask_data_warp==1) )
    mask_ssim = np.zeros_like(frame.temp); mask_ssim[idx_ssim] = 1
    img_ssim_ref = np.zeros_like(frames_ref[-1].img); img_ssim_ref[idx_ssim]=frames_ref[-1].warp[idx_ssim]
    img_ssim     = np.zeros_like(frame.img)      ; img_ssim[idx_ssim]    =img_warp[idx_ssim]
   
    win_size = 21
    _, ssim_2d = measure.compare_ssim(img_ssim_ref, img_ssim, win_size=win_size, data_rang= 150, full=True)


    #energy, residual, mask_ref, mask_warp =  get_energy(img_warp,frame_ref.img)
    energy = ssim_2d[idx_ssim_ok(mask_ssim,win_size)].mean()
    
    print('{:5d} {:5d} {:5d} {:5d} | {:6d} | {:5.3f}'.format(frame.nbrept_badTemp, frame.nbrept_helico, nbrept_badLoc, nbrept_badTemp2, good_old.shape[0], energy), end=' ') 

    frame.set_warp(img_warp)
    frame.set_homography_to_ref(H_new)
    
    
    '''
    pause_prior = homography_2_pause(MM_new,K,D,frame.temp)
    rvec_prior  =  pause_prior[0][:,0]
    tvec        = pause_prior[1]

    param_range = [[.8*rvec_prior[0],1.2*rvec_prior[0]],\
                   [.8*rvec_prior[1],1.2*rvec_prior[1]],\
                   [.8*rvec_prior[2],1.2*rvec_prior[2]]]
    coeff_p = np.array([ param_range[0][0],\
                         param_range[1][0],\
                         param_range[2][0], ])
    coeff_m = np.array([ param_range[0][1]-param_range[0][0],\
                         param_range[1][1]-param_range[1][0],\
                         param_range[2][1]-param_range[2][0], ])
    step  = 1./20
    coeff_slice = (slice(0, 1, step),\
                   slice(0, 1, step),\
                   slice(0, 1, step))
    args = (tvec, frame, K, D, frame_ref, trange, coeff_m, coeff_p, False,)

    #scipy brute
    res = scipy.optimize.brute(get_residual, coeff_slice ,args=args)#, finish=None, full_output=True)   

    print res
    
    rvec = coeff_m*res + coeff_p

    pause_best = [ rvec, tvec ] 
    img_warp2 = warp_from_pause(pause_best,frame.img,K,D)


    energy, residual, mask_ref, mask_warp =  get_energy(img_warp2,frame_ref.img)
    '''

    '''
    # draw the tracks
    for i,(new,old) in enumerate(zip(good_new,good_old)):
        a,b = new.ravel()
        c,d = old.ravel()
        mask = cv2.line(mask, (a,b),(c,d), color[i].tolist(), 2)
        img2show = cv2.circle(frame.img,(a,b),5,color[i].tolist(),-1)
    img2show = cv2.add(img2show,mask)
    '''

    #cv2.imshow('frame',img)
    plt.clf()
    ax = plt.subplot2grid((2,2), (0,0))#, rowspan=2)
    ax.imshow(img_warp.T,origin='lower',cmap=mpl.cm.Greys_r)#,vmin=tmin_bg,vmax=tmax_bg)#np.transpose(img,[1,0,2]),origin='lower')
    #plt.imshow( (np.array(img_warp2,dtype=np.float)-np.array(img_warp,dtype=np.float)).T,origin='lower',cmap=mpl.cm.Greys_r,interpolation='nearest')
    #plt.imshow(  np.ma.masked_where(mask_warp==0,mask_warp).T,origin='lower', interpolation='nearest', cmap=mpl.cm.Greys_r, alpha=.5)
    #plt.imshow(  np.ma.masked_where(mask_ref==0,mask_ref).T,  origin='lower', interpolation='nearest', cmap=mpl.cm.OrRd_r,   alpha=.5)
    #plt.contour(frame_ref00.temp.T,[35],origin='lower',colors='r',alpha=.2, linewidths=2.)
    #ax.imshow(mask_corr.T,origin='lower',interpolation='nearest',alpha=.2)
    ax.set_title('{:04d}'.format(frame.id))
   

    ax = plt.subplot2grid((2,2), (1,0))#, rowspan=2)
    ax.imshow(np.ma.masked_where(np.logical_not(idx_ssim_ok(mask_ssim,win_size)),ssim_2d).T,origin='lower')
    ax.set_title('similarity {:4.2f}'.format(energy))

    ax = plt.subplot2grid((2,2), (0,1))
    #ax.imshow(img_ssim.T,origin='lower',cmap=mpl.cm.Greys_r)
    ax.imshow(frame.img.T,origin='lower',cmap=mpl.cm.Greys_r)
    ax.scatter(good_new_4plot[:,1],good_new_4plot[:,0],marker='o',s=20,facecolors='none',edgecolors='r')
    ax.set_title('{:04d}'.format(frame.id))
    
    ax = plt.subplot2grid((2,2), (1,1))
    #ax.imshow(img_ssim_ref.T,origin='lower',cmap=mpl.cm.Greys_r)
    ax.imshow(frames_ref[-1].warp.T,origin='lower',cmap=mpl.cm.Greys_r)
    ax.scatter(good_old_final[:,1],good_old_final[:,0],marker='o',s=5,facecolors='none',edgecolors='r',alpha=1./len(frames_ref))
    ax.set_title('{:04d}'.format(frames_ref[-1].id))

    plt.draw()
    plt.pause(.001)


    fig.savefig('MERDE/{:04d}.png'.format(frame.id))

    # Now update the previous frame and previous points
    #p0 = good_new.reshape(-1,1,2)
    
    #MM = np.copy(MM_new)
    #frame_ref = frame
    #p0 = get_feature(frame_ref,trange)
    
    if energy >= .4:
        frames_ref.append(frame)
        print('*', end=' ')

    i_file += 1
    print('')



