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
import shapefile
from osgeo import gdal,osr,ogr
import asciitable
import multiprocessing
import pickle
import matplotlib.path as mpath
from matplotlib.path import Path as mpPath
import matplotlib.patches as mpatches
import shapely
from shapely.geometry import Polygon
import itertools
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mytools

#################################################
def get_cam_loc_angle(rvec,tvec):
    
    rotM_cam = cv2.Rodrigues(rvec)[0]
    cameraPosition = np.array(-(np.matrix(rotM_cam).T * np.matrix(tvec)))
   
    tmp = transformation.euler_from_matrix(rotM_cam,'rzyz')
    cameraAngle = [180 + 180/3.14*tmp[1], -tmp[2]*180/3.14, 180+(tmp[0]*180/3.14)]
    
    return cameraPosition, cameraAngle



#################################################
def get_camera_intrinsec_distortion_matrix(cameraDimension, cameraLens ):

    # Focal length, sensor size (mm and px)
    pix_width  = cameraDimension[0]  # sensor width
    pix_height = cameraDimension[1]  # sensor height
    '''
    #see http://www.optris.com/thermal-imager-pi400?gclid=Cj0KEQiAl4TGBRDhgvmikdHPsdABEiQAtBcc8J70k04WC7a3DJmwXeHsyKJkRAtZtLN0OKLh5rmcpFUaAvGh8P8HAQ
    sensor_width  = 9.55 # mm =  25 mu * 382 
    sensor_height = 7.2  #  mm =  25 mu * 288

    f = (.5*sensor_width)/np.tan((3.14/180) * cameraLens/2)
    print 'focal', f 
    '''

    f = 10.5
    aspect_ratio = old_div(1.*cameraLens[0],cameraLens[1])
    sensor_width = 2 * f * np.tan( .5*cameraLens[0] * 3.14/180) 
    sensor_height = old_div(sensor_width, aspect_ratio)

    print(sensor_width, sensor_height)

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
    K = np.array([[alpha_v, 0.0, v0],
                  [0.0, alpha_u, u0],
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
        plt.pause(0.01)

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
def convert_2_uint8(x,trange=None):
    if  trange is None: 
        xmin, xmax = x.min(), x.max()
    else:
        xmin, xmax = trange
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
def idx_ssim_ok(mask_data_combined,winsize,plotMask):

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

    mask_without_winsize =  np.array( scipy.ndimage.generic_filter(x_padded, test_func, footprint=footprint)[winsize:-winsize,winsize:-winsize], dtype=bool )

    return np.where( (mask_without_winsize) & (plotMask!=2), np.ones(plotMask.shape,dtype=np.bool), np.zeros(plotMask.shape,dtype=np.bool)) 


######################################################
def load_loc_cornerFire(root_postproc,dir_gps,cf_file):
    
    #get first the name of the cf. it must match the order of the cf in the cornerFireLocator
    cf_gps_ll = np.zeros([3,4])
    cf_gps_utm = np.zeros([3,4])
    f = open(root_postproc+ dir_gps + 'cornerFire_Name.txt','r')
    cf_name = np.array([line.rstrip() for line in f.readlines()])
    f.close()

    ctr = shapefile.Reader(root_postproc+dir_gps+cf_file)
    fields_name = np.array([ctr.fields[i][0] for i in range(len(ctr.fields))])
    idx_name   = np.where(fields_name == 'Comment')[0][0]    - 1  # remove the tuple at the start
    idx_heihgt = np.where(fields_name == 'GNSS_Heigh')[0][0] - 1
    
    records = ctr.shapeRecords() #will store the geometry separately
    found_cf_name = 0
    for record in records:
        pts        = record.shape.points #will show you the points of the polygon
        attributes = record.record       #will show you the attributes
     
        idx = np.where( cf_name == attributes[idx_name])
        if len(idx[0]) == 1:
            cf_gps_ll[:2,idx[0][0]] =  pts[0]
            cf_gps_ll[2,idx[0][0]]  = attributes[idx_heihgt]
            found_cf_name += 1
    if found_cf_name < 4:
        print('shape file for cf location is not well set up.')
        pdb.set_trace()
    
    wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
    wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
    utm = osr.SpatialReference()
    utm.SetWellKnownGeogCS( 'WGS84' )
    utm.SetUTM(fS2D.UTMZone(  *cf_gps_ll[:2,0] ))
    conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
    conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)
    
    #conversion to utm
    for i in range(cf_gps_ll.shape[1]):
        cf_gps_utm[:,i] = conv_ll2utm.TransformPoint(*cf_gps_ll[:,i])
    

    return cf_gps_utm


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

            self.mask_img = mask_data


    def set_feature(self,trange):
        self.feature, self.nbrept_badTemp, self.nbrept_helico = get_feature(self,trange)


    def set_warp(self,input_):
        self.warp = input_

    def set_homography_to_ref(self,input_):
        self.H2Ref = input_

    def set_plotMask(self,input_):
        self.plotMask = input_

    def set_maskWarp(self,input_):
        self.mask_warp = input_

    def set_energy(self,energy_):
        self.energy = energy_

    def set_id_best_ref(self, input_):
        self.id_best_ref = input_

    def set_similarity_info(self,ssim_2d,mask_ssim):
        self.ssim_2d = ssim_2d
        self.mask_ssim = mask_ssim

    def save_feature_old_new(self, good_new_4plot,good_new,good_old):
        self.good_new_4plot = good_new_4plot
        self.good_new = good_new
        self.good_old = good_old
    
    def save_number_ref_frames_used(self, input_):
        self.number_ref_frames_used = input_


###################################################
def star_get_matching_feature(param):
    return get_matching_feature(*param)
    


###################################################
def get_matching_feature(frame,frame_ref):

    p0 = frame.feature
    nx,ny = frame.img.shape

    # calculate optical flow
    p1,  st, err = cv2.calcOpticalFlowPyrLK(frame.img     , frame_ref.img, p0, None, **lk_params)
    p0r, st, err = cv2.calcOpticalFlowPyrLK(frame_ref.img, frame.img     , p1, None, **lk_params)
    d = np.sqrt( ((p0[:,0,:]-p0r[:,0,:])**2).sum(-1) )

    good = np.where( (d < 1)                          &\
                     (p1[:,0,0]>=50) & (p1[:,0,0]<=ny-50) &\
                     (p1[:,0,1]>=50) & (p1[:,0,1]<=nx-50), \
                     np.ones(d.shape,dtype=bool), np.zeros(d.shape,dtype=bool) )
    nbrept_badLoc = len(np.where( good == False)[0])

    #average temperature at each good point on both side
    sbox=5
    idx_t1 = (np.array(np.round(p1[good,0,1],0),dtype=int),np.array(np.round(p1[good,0,0],0,),dtype=int))
    t1 = []
    for i,j in zip(idx_t1[0],idx_t1[1]):
        i_l = max([0,i-sbox]); i_r = min([i+sbox,nx])
        j_l = max([0,j-sbox]); j_r = min([j+sbox,nx])
        t1.append(frame_ref.temp[i_l:i_r,j_l:j_r].mean())

    idx_t0 = (np.array(np.round(p0[good,0,1],0),dtype=int),np.array(np.round(p0[good,0,0],0,),dtype=int))
    for i,j in zip(idx_t0[0],idx_t0[1]):
        i_l = max([0,i-sbox]); i_r = min([i+sbox,nx])
        j_l = max([0,j-sbox]); j_r = min([j+sbox,nx])
        t0.append(frame.temp[i_l:i_r,j_l:j_r].mean())

    idx_temp_diff = np.where( abs( old_div((t0-t1),t0) ) > .1 )
    nbrept_badTemp2 = len(idx_temp_diff[0])
    good[idx_temp_diff] = False

    # Select good points
    p1_good = p1[good,:,:] 
    p0_good = p0[good,:,:] 

    # convert point from ref to ref00
    p1_good_on_ref00 = cv2.perspectiveTransform(p1_good,frame_ref.H2Ref)

    
    return p0_good[:,0,:], p1_good_on_ref00[:,0,:], nbrept_badLoc, nbrept_badTemp2



#############################################3
def star_get_ssim(param):
    return get_ssim(*param)



#############################################3
def get_ssim(frame, frame_ref, img_warp, win_size=21):
    
    idx_ssim = np.where( (frame_ref.mask_warp==1) & (frame.mask_warp==1) )
    mask_ssim = np.zeros_like(frame.temp); mask_ssim[idx_ssim] = 1

    #idx_plot = np.where(frame_ref00.plotMask == 2)
    img_ssim_ref = np.zeros_like(frame_ref.img); img_ssim_ref[idx_ssim] = frame_ref.warp[idx_ssim] #; img_ssim_ref[idx_plot] = 0
    img_ssim     = np.zeros_like(frame.img)         ; img_ssim[idx_ssim]     = img_warp[idx_ssim]            #; img_ssim[idx_plot]     = 0
   
    _, ssim_2d = measure.compare_ssim(img_ssim_ref, img_ssim, win_size=win_size, data_rang= 150, full=True)

    energy = ssim_2d[idx_ssim_ok(mask_ssim,win_size,frame_ref00.plotMask)].mean()

    return mask_ssim, ssim_2d, energy




#############################################
def init_frame(i_file, filenames, trange, trange_lowContrast, mask_helico):
    frame = loadFrame(i_file, filenames, trange, trange_lowContrast, mask_helico)
    frame.set_feature(trange)
    
    return frame



#############################################
def warp_frame(frame, frames_ref, flag_parallel, win_size_ssim):

    
    params = []
    for i_frame_ref, frame_ref in  enumerate(frames_ref):
        params.append([frame,frame_ref])

    if flag_parallel: 
        # set up a pool to run the parallel processing
        cpus = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cpus)

        # then the map method of pool actually does the parallelisation  
        results_matching_feature = pool.map(star_get_matching_feature, params)
        pool.close()
        pool.join()
       
    else:
        results_matching_feature = []
        for param in params:
            results_matching_feature.append(get_matching_feature(*param))

    good_new = []
    good_old = []
    nbrept_badLoc= 0; nbrept_badTemp2 = 0
    for res in results_matching_feature:
        p0_good, p1_good_on_ref00, nbrept_badLoc_, nbrept_badTemp2_ = res
        nbrept_badLoc   += nbrept_badLoc_
        nbrept_badTemp2 += nbrept_badTemp2_
        for ii in range(p0_good.shape[0]):
            good_new.append(p0_good[ii,:]) 
            good_old.append(p1_good_on_ref00[ii,:]) 

        
    good_old_ = np.copy(good_old)
    good_new_ = np.copy(good_new)
    
    df_new = pandas.DataFrame({'x':good_new_[:,0],'y':good_new_[:,1]})
    df_old = pandas.DataFrame({'x':good_old_[:,0],'y':good_old_[:,1]})
    gg = df_new.groupby(['x','y'])
    group_indices = gg.indices
    nbre_pt_too_sparse = 0
    idx_df_2_rm = []
    replacement_4df_new = []
    replacement_4df_old = []
    for pts in group_indices:
        if df_new.iloc[group_indices[pts]].shape[0]>3:
            std_pts = np.std(df_old.iloc[group_indices[pts]],axis=0)
            
            if (std_pts['x']<.5) & (std_pts['y']<.5):
                continue

            pt_new = np.array(df_new.iloc[group_indices[pts]])
            pt_old = np.array(df_old.iloc[group_indices[pts]])
            
            kde = scipy.stats.kde.gaussian_kde(pt_old.T)
            
            m1, m2 = pt_old[:,0], pt_old[:,1]
            xmin = m1.min()
            xmax = m1.max()+0.0001
            ymin = m2.min()
            ymax = m2.max()+0.0001

            X, Y = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]
            dX, dY = X[1,1]-X[0,0], Y[1,1]-Y[0,0] 
            positions = np.vstack([X.ravel(), Y.ravel()])
            values = np.vstack([m1, m2])
            kernel = scipy.stats.gaussian_kde(values)
            Z = np.reshape(kernel(positions).T, X.shape)

            zone_ok = np.where( Z>.66*Z.max(), np.ones_like(X), np.zeros_like(X) )
            pt_new2 = []
            pt_old2 = []
            pt_2_indices_df = []
            for i_pt, [pt,pt_index_df] in enumerate(zip(pt_old,group_indices[pts])):
                idx_pt = np.where( (pt[0]>=X[:-1,:-1]) & (pt[0]<X[1:,1:]) & (pt[1]>=Y[:-1,:-1]) & (pt[1]<Y[1:,1:]) )
                if len(idx_pt[0])!=1: pdb.set_trace()
                if zone_ok[idx_pt] == 0:
                    idx_df_2_rm.append(pt_index_df) 
                    nbre_pt_too_sparse += len(idx[0])
                else:
                    pt_new2.append(pt_new[i_pt])
                    pt_old2.append(pt)
                    pt_2_indices_df.append(pt_index_df)

            #plt.clf()
            #plt.imshow(Z.T,extent=[xmin, xmax, ymin, ymax],origin='lower')
            #[plt.plot(mm1, mm2, 'k.', markersize=20) for mm1,mm2 in pt_2_plot ]
            #pdb.set_trace()
            
            '''
            idx = np.where(Z==Z.max())
   
            df_new2add = pandas.DataFrame({'x':pt_new[0,0],'y':pt_new[0,1], 'index': [df_old.iloc[group_indices[pt]].index[0]]  } )  
            df_new2add = df_new2add.set_index('index')
            df_old2add = pandas.DataFrame({'x':X[idx]     ,'y':Y[idx]     , 'index': [df_new.iloc[group_indices[pt]].index[0]]  } ) 
            df_old2add = df_old2add.set_index('index')
        
            replacement_4df_new.append(df_new2add)
            replacement_4df_old.append(df_old2add)
            '''
            
            pt_new2 = np.array(pt_new2)
            pt_old2 = np.array(pt_old2)
          
            if pt_old2.shape[0] <= 2: 
                [idx_df_2_rm.append(idx_) for idx_ in pt_2_indices_df ]
                nbre_pt_too_sparse += len(pt_2_indices_df)
                continue

            dist_between_pts = scipy.spatial.distance.pdist(pt_old2)
            median_dist = np.median(dist_between_pts)

            if median_dist>2:
                [idx_df_2_rm.append(idx_) for idx_ in pt_2_indices_df ]
                nbre_pt_too_sparse += len(pt_2_indices_df)

    if len(idx_df_2_rm) > 0:
        df_new = df_new.drop(idx_df_2_rm)
        df_old = df_old.drop(idx_df_2_rm)

        #for df in replacement_4df_new:
        #    df_new = df_new.append(df) 
        #for df in replacement_4df_old:
        #    df_old = df_old.append(df) 

    good_new_4plot = df_new.drop_duplicates().values

    good_old = np.array(df_old)
    good_new = np.array(df_new)

    H_new, _ = cv2.findHomography(good_new, good_old, cv2.RANSAC,5.0)
    if H_new is None: 
        i_file += 1
        print('')
        return None

    nx,ny = frame.img.shape
    img_warp = cv2.warpPerspective(frame.img, H_new, \
                                     (ny,nx),\
                                     borderValue=0,flags=cv2.INTER_NEAREST)
    
    frame.set_maskWarp( cv2.warpPerspective(frame.mask_img, H_new, \
                                     (ny,nx),\
                                     borderValue=0,flags=cv2.INTER_NEAREST) )
   
    #compute ssim with all ref image
    params = []
    for i_frame_ref, frame_ref in  enumerate(frames_ref):
        params.append([frame, frame_ref, img_warp, win_size_ssim])
    
    if flag_parallel: 
        # set up a pool to run the parallel processing
        cpus = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cpus)

        # then the map method of pool actually does the parallelisation  
        result_ssim = pool.map(star_get_ssim, params)
        pool.close()
        pool.join()
       
    else:
        result_ssim = []
        for param in params:
            result_ssim.append(get_ssim(*param))
    
    energy_arr = np.zeros(len(frames_ref))
    ssim_2d_arr = []
    mask_ssim_arr = []
    for i_frame_ref, res in enumerate(result_ssim):
        mask_ssim, ssim_2d, energy = res
        
        mask_ssim_arr.append(mask_ssim)
        ssim_2d_arr.append(ssim_2d)
        energy_arr[i_frame_ref] = energy

    idx_energgy = energy_arr.argmax()
    energy = energy_arr[idx_energgy]
    ssim_2d = ssim_2d_arr[idx_energgy]
    mask_ssim = mask_ssim_arr[idx_energgy]

    print('{:5d} {:5d} {:5d} {:5d} {:5d} | {:6d} {:6d} {:6d} | {:5.3f} {:04d}'.format(frame.nbrept_badTemp, 
                                                                   frame.nbrept_helico, 
                                                                   nbrept_badLoc, 
                                                                   nbrept_badTemp2,
                                                                   nbre_pt_too_sparse, 
                                                                   good_old.shape[0], good_new_4plot.shape[0], len(frames_ref),
                                                                    
                                                                   energy,idx_energgy), end=' ') 

    frame.set_warp(img_warp)
    frame.set_homography_to_ref(H_new)
    frame.set_energy(energy)
    frame.set_id_best_ref(frames_ref[idx_energgy].id)
    frame.set_similarity_info(ssim_2d,mask_ssim)
    frame.save_feature_old_new(good_new_4plot,good_new,good_old)

    return frame


########################################
def create_linear_path(pts):
    Path = mpath.Path
    path_data = [ (Path.MOVETO,tuple( pts[0] )) ]
    for pt in pts[1:]:
        path_data.append( (Path.LINETO,tuple( pt )) )
    path_data.append( (Path.CLOSEPOLY,tuple( pts[0] )) ) 
    codes, verts = list(zip(*path_data))
    return mpath.Path(verts, codes)



########################################
def to_planar_coord(pts_xy):
    xx = pts_xy[1] - pts_xy[0]
    xx = old_div(xx,np.linalg.norm(xx))
    zz = np.cross(xx,pts_xy[2] - pts_xy[0])
    zz = old_div(zz,np.linalg.norm(zz))
    yy = np.cross(zz,xx)
    return pts_xy, np.array( [ [np.dot(xx,pts_xy[i]-pts_xy[0]), np.dot(yy,pts_xy[i]-pts_xy[0])] for i in range(pts_xy.shape[0])]), (xx,yy,zz,pts_xy[0])


########################################
def to_3d_coord(pts2d,xx,yy,zz,x0):
    return np.array([x0 + pts2d[i,0]*xx + pts2d[i,1]*yy   for i in range(pts2d.shape[0])])


########################################
def star_triangle_img_pixel_intersection(param):
    return triangle_img_pixel_intersection(*param)


########################################
def triangle_img_pixel_intersection( i_tri,pts_xy,rvec, tvec, K, D, ni, nj, cam_loc, img_polygons):
    
    out = []

    pts_xy3D, pts_xy2D, tri_coord = to_planar_coord(np.array(pts_xy))

    tri_center = pts_xy3D[:3,:].mean(axis=0)

    view_direction = cam_loc.T-tri_center

    pts_ij_, _ = cv2.projectPoints(np.array(pts_xy), rvec, tvec, K, D)
    pts_ij = np.fliplr(pts_ij_[:,0,:])

    ii_img_polygon_l = max([0, int(np.round(pts_ij[:,0].min())) -1])
    ii_img_polygon_u = min([ni,int(np.round(pts_ij[:,0].max())) +1])
    jj_img_polygon_l = max([0, int(np.round(pts_ij[:,1].min())) -1])
    jj_img_polygon_u = min([nj,int(np.round(pts_ij[:,1].max())) +1])

    if ((ii_img_polygon_l>=ni) & (ii_img_polygon_u>=ni)) |\
       ((ii_img_polygon_l<=0   ) & (ii_img_polygon_u<=0   )) |\
       ((jj_img_polygon_l>=nj) & (jj_img_polygon_u>=nj)) |\
       ((jj_img_polygon_l<=0   ) & (jj_img_polygon_u<=0   )) : 
        return out

    grid_H, mask = cv2.findHomography(pts_ij, pts_xy2D, cv2.RANSAC,5.0)
    
    grid_polygon = Polygon(pts_ij[:3])#.convex_hull
    grid_area       = grid_polygon.area
    if grid_area < 5.e-3 : #for point on the edge where distortion is big due to the bad distortion model
                           #for now we neglect those points. To be removed when the distortion is better estimated ##MERDE
        return out

    grid_area_m2    = .5*np.linalg.norm(np.cross( (pts_xy2D[1]-pts_xy2D[0]), (pts_xy2D[0]-pts_xy2D[2]) ))

    idxi = np.arange(ii_img_polygon_l,ii_img_polygon_u)
    idxj = np.arange(jj_img_polygon_l,jj_img_polygon_u)
    for iii,jjj in itertools.product(idxi, idxj):
        intersection = grid_polygon.intersection(img_polygons[iii,jjj])
        if intersection.area!=0:
            intersect_ij = np.array(intersection.exterior.coords.xy,dtype=np.float32).T.reshape(-1,1,2)
            intersect_xy = cv2.perspectiveTransform(intersect_ij,grid_H).reshape(-1,2)
            intersect_xyz = to_3d_coord(intersect_xy,*tri_coord)
            grid_img_intersection_area_m2 = Polygon( intersect_xy).area
           
            if old_div((grid_img_intersection_area_m2- grid_area_m2),grid_area_m2) > 1.e-3 :
                plt.clf()
                ax = plt.subplot(121)
                ax.scatter(intersect_xy[:,0],intersect_xy[:,1],c='m',s=100)
                ax.scatter(pts_xy2D[:3,0],pts_xy2D[:3,1],s=10)
                ax = plt.subplot(122)
                imgi,imgj = img_polygons[iii,jjj].exterior.coords.xy
                ax.scatter(imgi,imgj,c='r',s=100)
                ax.scatter(intersect_ij[:,0,0],intersect_ij[:,0,1],c='m',s=100)
                ax.scatter(pts_ij[:3,0],pts_ij[:3,1],s=10)
                pdb.set_trace()

            out.append([iii,jjj,i_tri,grid_img_intersection_area_m2])

    return out

########################################
def triangle_img_pixel_match(id_img, triangles, img_dimension, rvec, tvec, K, D, wkdir, flag_parallel=False):

    ni,nj = img_dimension

    #project triangle in image plan
    #-----------
    #print 'project triangles on images plan'
    #triangles_img = []
    #for triangle in triangles:
    #    triangle_img, _ = cv2.projectPoints(np.array(triangle), rvec, tvec, K, D)
    #    triangles_img.append(np.fliplr(triangle_img[:,0,:]))

    img_cam_j, img_cam_i = np.meshgrid(np.arange(nj+1),np.arange(ni+1))
    img_polygons = []
    for ii,jj in itertools.product(list(range(ni)), list(range(nj))):
        pts = [ [ img_cam_i[ii,  jj  ],img_cam_j[ii,  jj  ] ], \
                [ img_cam_i[ii+1,jj  ],img_cam_j[ii+1,jj  ] ], \
                [ img_cam_i[ii+1,jj+1],img_cam_j[ii+1,jj+1] ], \
                [ img_cam_i[ii  ,jj+1],img_cam_j[ii  ,jj+1] ], \
              ]
        img_polygons.append(Polygon(pts))
    img_polygons = np.array(img_polygons).reshape(ni,nj)
    
    cam_loc, cam_angle = get_cam_loc_angle(rvec,tvec)
    print('----')
    print(cam_loc, cam_angle)
    print('----')
    
    img_grid_list = np.empty((ni*nj, 0)).tolist()
    grid_img_list = np.empty((len(triangles), 0)).tolist()

    #match triangles and image pixels
    #-----------
    if not os.path.isfile(wkdir+'frame{:04d}_grid_img_lookuptable.p'.format(id_img)):
        print('match triangles and image pixels')
       
        params = []
        for i_tri, pts_xy in enumerate(triangles):
            params.append([i_tri,pts_xy, rvec, tvec, K, D, ni, nj, cam_loc, img_polygons]) 

        if flag_parallel:
            # set up a pool to run the parallel processing
            cpus = multiprocessing.cpu_count()
            pool = multiprocessing.Pool(processes=cpus)

            # then the map method of pool actually does the parallelisation  
            results = pool.map(star_triangle_img_pixel_intersection, params)
            pool.close()
            pool.join()
           
        else:
            results = []
            for param in params:
                print('{:5.2f}\r'.format(old_div(100.*param[0],len(triangles))), end=' ')
                sys.stdout.flush()
                results.append(triangle_img_pixel_intersection(*param))

        for out in results:
            for iii,jjj,i_tri,grid_img_intersection_area_m2 in out:
                idx_img_pixel = np.ravel_multi_index([[iii],[jjj]],(ni,nj))[0]
                img_grid_list[idx_img_pixel].append([i_tri,grid_img_intersection_area_m2])

                grid_img_list[i_tri].append([(iii,jjj),grid_img_intersection_area_m2])

        pickle.dump([img_grid_list,grid_img_list], open( wkdir+'frame{:04d}_grid_img_lookuptable.p'.format(id_img), "wb" ) )
    
    
    else:
        print('load triangle img pixel lookup table')
        img_grid_list,grid_img_list = pickle.load(open( wkdir+'frame{:04d}_grid_img_lookuptable.p'.format(id_img), 'rb'))


    return img_grid_list,grid_img_list



#########################################################
if __name__ == '__main__':
#########################################################



    flag_parallel = True
    flag_restart  = True # True then it uses existing data
    flag_plot     = False
    flag_georef   = True
    #flag_ref2grid = 'rvectvec'

    root_postproc = '/mnt/data/2014_SouthAfrica/Postproc/Skukuza6/'
    dir_out_lwir  = root_postproc + 'LWIR/'
    dir_out_lwir_npy2 = dir_out_lwir + '/denoised_data/npy/'
    dir_gps           = 'Instruments_Location/'
    cf_file           = 'R082610A/Point_ge'

    if flag_plot:
        plt.ion()
        if not(plt.fignum_exists(1)):
            mpl.rcParams['text.usetex'] = True
            mpl.rcParams['font.family'] = 'Comic Sans MS'
            mpl.rcParams['font.size'] = 14.
            mpl.rcParams['axes.linewidth'] = 1
            mpl.rcParams['axes.labelsize'] = 14.
            mpl.rcParams['xtick.labelsize'] = 14.
            mpl.rcParams['ytick.labelsize'] = 14.
            mpl.rcParams['figure.subplot.left'] = .1
            mpl.rcParams['figure.subplot.right'] = .9
            mpl.rcParams['figure.subplot.top'] = .9
            mpl.rcParams['figure.subplot.bottom'] = .1
            mpl.rcParams['figure.subplot.hspace'] = 0.05
            mpl.rcParams['figure.subplot.wspace'] = 0.05
            #mpl.rcParams['figure.dpi'] *= 2
            fig = plt.figure(figsize=(18,10))
        else:
            fig = plt.figure(1)
            plt.clf()

    if flag_georef:
        plt.ion()
        if not(plt.fignum_exists(1)):
            #mpl.rcParams['figure.dpi'] *= 2
            fig = plt.figure(figsize=(16,8))
        else:
            fig = plt.figure(1)
            plt.clf()
            plt.pause(0.01)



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
    feature_params = dict( maxCorners = 500,
                           qualityLevel = 0.3,
                           minDistance = 7,
                           blockSize = 11 )

    # Parameters for lucas kanade optical flow
    lk_params = dict( winSize  = (31,31),
                      maxLevel = 7,
                      criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))


    # Create some random colors
    color = np.random.randint(0,255,(500,3))



    #load grid and gcp
    gcps_world = load_loc_cornerFire(root_postproc,dir_gps,cf_file)
    grid_e, grid_n, plotMask = np.load(root_postproc+'plotMask_skukuza6.npy')
    terrain = np.load(root_postproc+'DEM/knp14_skukuza6_dem.npy')
   
    '''# activate for testing
    nx, ny = grid_e.shape
    grid_e   = fS2D.downgrade_resolution_4nadir(grid_e, np.zeros([nx/8,ny/8]) , flag_interpolation='min' )
    grid_n   = fS2D.downgrade_resolution_4nadir(grid_n, np.zeros([nx/8,ny/8]) , flag_interpolation='min' ) 
    plotMask = fS2D.downgrade_resolution_4nadir(plotMask, np.zeros([nx/8,ny/8]) , flag_interpolation='min' )
    terrain  = fS2D.downgrade_resolution_4nadir(terrain, np.zeros([nx/8,ny/8]) , flag_interpolation='average' )
    '''

    dx, dy = grid_e[1,1]- grid_e[0,0], grid_n[1,1]- grid_n[0,0]
    nx, ny = grid_e.shape

    burnplot = np.zeros(grid_e.shape, dtype=np.dtype([('grid_e',float),('grid_n',float),('terrain',float),('mask',float)]) )
    burnplot = burnplot.view(np.recarray)
    burnplot.grid_e  = grid_e
    burnplot.grid_n  = grid_n
    burnplot.mask    = plotMask
    burnplot.terrain = terrain

    ax = fig.add_subplot(111, projection='3d')

    if not(os.path.isfile('tri_angles.p')):
        print('triangulation of the terrain')
        idx = np.where(burnplot.mask>=0) #all points
        #idx = np.where((burnplot.grid_e<burnplot.grid_e[10,0]) & (burnplot.grid_n<burnplot.grid_n[0,10]) ) 

        points = np.dstack((burnplot.grid_e[idx],burnplot.grid_n[idx],burnplot.terrain[idx])).reshape(-1,3)
       
        points_shify = points.mean(axis=0) # centered data for qhull in delaunay triangulation
        points -= points_shify 

        tess = scipy.spatial.Delaunay(points[:,:2])
        
        points += points_shify 
        
        tri = mtri.Triangulation(points[:,0],points[:,1],triangles=tess.vertices)

        pickle.dump([ tri, points], open( 'tri_angles.p', "wb" ) )
    
    else:
        print('load triangulation of the terrain')
        tri, points = pickle.load(open('tri_angles.p', 'rb'))
        
       
    print('map triangles') 
    triangles = []
    triangles_grid = []
    triangles_area = []
    for simplex in tri.triangles:
        pts_xy = list(zip( points[simplex,0], points[simplex,1], points[simplex,2] ))
        #pts_xy3D, pts_xy2D, tri_coord = to_planar_coord(np.array(pts_xy))
        extra_points = [np.array(pts_xy[0]) + (np.array(pts_xy[1])-np.array(pts_xy[0])) + (np.array(pts_xy[2])-np.array(pts_xy[0])) ] 
        triangles.append( pts_xy +  [tuple(extra_point_) for extra_point_ in extra_points] )
        
        #idx_grid = np.where( (points[simplex,0].mean() >= burnplot.grid_e[:-1,:-1]) & (points[simplex,0].mean() < burnplot.grid_e[1:,1:]) & \
        #                     (points[simplex,1].mean() >= burnplot.grid_n[:-1,:-1]) & (points[simplex,1].mean() < burnplot.grid_n[1:,1:])   )
        idx_grid = ([np.unravel_index(simplex,(nx,ny))[0].min()],[np.unravel_index(simplex,(nx,ny))[1].min()])

        if len(idx_grid[0])!=1:
            print('issue in finding grid idx')
            pdb.set_trace()

        triangles_grid.append(idx_grid)
    
        pts_xy = np.array(triangles[-1][:-1])
        grid_area_m2    = .5*np.linalg.norm(np.cross( (pts_xy[1] -pts_xy[0]), (pts_xy[0] -pts_xy[2]) ))
        triangles_area.append(grid_area_m2)


    # Take first frame and find corners in it
    i_ref = 0
    frame_ref00 = loadFrame(i_ref,filenames, trange, trange_lowContrast, mask_helico)
    ni, nj = frame_ref00.imgLowContrast.shape
    K, D = np.load('Optris_10mm_cameraMatrix_DistortionCoeff.npy')
    D = np.zeros(5) # MERDE

    #load gcp_cam
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = ' '
    reader.data.splitter.process_line = None
    data = reader.read(dir_out_lwir+'gcp_ref00.pts')
    gcps_cam = np.zeros([4,2])
    gcps_cam[:,1] = np.array(data['col1'][:])
    gcps_cam[:,0] = data['col2']


    #warp to grid
    #if flag_ref2grid == 'homography':
    #    H_ref2Grid, _ = cv2.findHomography(gcps_cam, gcps_world_px, cv2.RANSAC,5.0)
    #    
    #    plotMask_onref00 = cv2.warpPerspective(burnplot.mask,np.linalg.inv(H_ref2Grid),            \
    #                                           (frame_ref00.img.shape[1],frame_ref00.img.shape[0]),\
    #                                           borderValue=0,flags=cv2.INTER_NEAREST               )
  

    #get camera pause
    print('get camera pause')
    flag, rvec, tvec = cv2.solvePnP(gcps_world.T, gcps_cam-50, K, D)
  

    #find match between triangles and image pixels
    wkdir = './grid_img_lookuptable/'
    mytools.ensure_dir(wkdir)
    img_grid_list,grid_img_list = triangle_img_pixel_match(i_ref, triangles, (ni, nj), rvec, tvec, K, D, wkdir, flag_parallel=flag_parallel) 


    #mask plot countour on ref Image 
    input_array = burnplot.mask
    plotMask_onref00 = np.zeros((ni,nj))
    for ii in range(ni*nj):
        idx_img = np.unravel_index(ii,(ni,nj))
        total_img_pixel_area = 0.
        for tri_idx, area_intersect in img_grid_list[ii]:
            total_img_pixel_area += area_intersect 
            plotMask_onref00[idx_img] += area_intersect * input_array[ triangles_grid[tri_idx] ]
        if total_img_pixel_area!=0: 
            plotMask_onref00[idx_img] /= total_img_pixel_area
    plotMask_onref00 = np.round(plotMask_onref00,0).reshape(ni,nj)

   
    #georef ref image 
    input_array = np.copy(frame_ref00.temp[50:-50,50:-50])
    georef_frame_ref00 = np.zeros((nx,ny))
    for i_tri in range(len(triangles)):
        total_grid_pixel_area = 0.
        for img_idx, area_intersect in grid_img_list[i_tri]:
            total_grid_pixel_area += area_intersect 
            georef_frame_ref00[triangles_grid[i_tri]] += area_intersect * input_array[ img_idx ]
        if total_img_pixel_area!=0: 
            georef_frame_ref00[triangles_grid[i_tri]]  /= total_grid_pixel_area

    ax = plt.subplot(121)
    ax.imshow(georef_frame_ref00.T,origin='lower')
    ax = plt.subplot(122)
    img = frame_ref00.temp[50:-50,50:-50]
    ax.imshow(img.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
    ax.imshow(np.ma.masked_where(plotMask_onref00==0,plotMask_onref00).T,origin='lower',interpolation='nearest',alpha=.5)
    plt.draw()
    plt.pause(0.01)

    fig.savefig('MERDE_GEOREF/{:04d}.png'.format(frame_ref00.id))

    '''
    #plot test
    ax = plt.subplot(121)
    img = frame_ref00.temp[50:-50,50:-50]
    ax.imshow(img.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
    ax.imshow(np.ma.masked_where(plotMask_onref00==0,plotMask_onref00).T,origin='lower',interpolation='nearest',alpha=.5)
    ax.set_title('raw ref')

    ax = plt.subplot(122)
    ax.imshow(georef_frame_ref00.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
    ax.imshow(np.ma.masked_where(burnplot.mask==0,burnplot.mask).T,origin='lower',interpolation='nearest',alpha=.2)
    ax.set_title('georef ref')
    '''

    frame_ref00.set_warp(frame_ref00.img)
    frame_ref00.set_homography_to_ref(np.identity(3))
    frame_ref00.set_plotMask(plotMask_onref00)
    frame_ref00.set_maskWarp(frame_ref00.mask_img)
    pickle.dump( frame_ref00, open( 'FRAME/frame{:04d}.p'.format(frame_ref00.id), "wb" ) )


    i_file = i_ref+1
    frames_ref = [frame_ref00]
    nbre_consecutive_frame_above_35  = 0
    win_size_ssim = 21
    while(1):
      
        # warp frame on ref frame
        #------------------------
        flag_loaded = False
        if (flag_restart) & (os.path.isfile('FRAME/frame{:04d}.p'.format(i_file))):
            frame = pickle.load(open('FRAME/frame{:04d}.p'.format(i_file), 'rb'))
            print('{:4d} loaded'.format(frame.id), end=' ') 
            flag_loaded = True

        else:
            frame = init_frame(i_file, filenames, trange, trange_lowContrast, mask_helico)
            print('{:4d}'.format(frame.id), end=' ') 
            
            #loop on number of ref
            energy_is_not_ok = True
            frames_ref_number = min([20,len(frames_ref)])
            while (energy_is_not_ok) & (frames_ref_number<=len(frames_ref)):
                frame = warp_frame(frame, frames_ref[-1*frames_ref_number:], flag_parallel, win_size_ssim  )
                if frame.energy > .45: 
                    energy_is_not_ok = False
                    break
                #elif (frames_ref_number+20<len(frames_ref)): 
                #    print 'ref frame # up'
                #    print '    ',
                #    frames_ref_number += 20
                elif frames_ref_number < len(frames_ref):
                    print('ref frame # up')
                    print('    ', end=' ')
                    frames_ref_number = len(frames_ref)
                else:
                    break
            
            frame.save_number_ref_frames_used(frames_ref_number) 
            pickle.dump( frame , open( 'FRAME/frame{:04d}.p'.format(frame.id), "wb" ) )
       
        if frame is None: continue


        # plot frame 
        #------------------------
        if (flag_plot):
            #cv2.imshow('frame',img)
            plt.clf()
            fig.text(.04,.96,r'filename: {:s}'.format(os.path.basename(filenames[i_file]).split('.')[0].replace('_','\_')))
            
            temp_warp = cv2.warpPerspective(frame.temp, frame.H2Ref, \
                                     (nj+100,ni+100),\
                                     borderValue=0,flags=cv2.INTER_NEAREST)

            
            ax = plt.subplot2grid((2,2), (0,0))#, rowspan=2)
            im=ax.imshow(temp_warp.T,origin='lower',vmin=0,vmax=150,cmap=mpl.cm.inferno)
            ax.set_title('warped img{:04d} - t={:5.1f}s'.format(frame.id,frame.time_igni))
            ax.set_axis_off()
            #colorbar
            cbaxes = fig.add_axes([0.02, 0.55, 0.02, 0.3])
            cbar = fig.colorbar(im,orientation='vertical',cax = cbaxes)
            fig.text(.025,.88, '$T(K)$')

            ax = plt.subplot2grid((2,2), (1,0))#, rowspan=2)
            im = ax.imshow(np.ma.masked_where(np.logical_not(idx_ssim_ok(frame.mask_ssim,win_size_ssim,frame_ref00.plotMask)),frame.ssim_2d).T,origin='lower')
            ax.set_title('$\overline{ssim}'+'= {:4.2f}$ with img{:04d}'.format(frame.energy,frame.id_best_ref))
            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])
            #colorbar
            cbaxes = fig.add_axes([0.02, 0.15, 0.02, 0.3])
            cbar = fig.colorbar(im,orientation='vertical',cax = cbaxes)
            fig.text(.02,.47, '$ssim$')

            ax = plt.subplot2grid((2,2), (0,1))
            #ax.imshow(img_ssim.T,origin='lower',cmap=mpl.cm.Greys_r)
            ax.imshow(frame.img.T,origin='lower',cmap=mpl.cm.Greys_r)
            ax.scatter(frame.good_new_4plot[:,1],frame.good_new_4plot[:,0],marker='o',s=20,facecolors='none',edgecolors='r')
            ax.set_title('raw img{:04d}'.format(frame.id))
            ax.set_xlim(50,frame.img.shape[0]-50)
            ax.set_ylim(50,frame.img.shape[1]-50)
            ax.set_axis_off()
            
            ax = plt.subplot2grid((2,2), (1,1))
            #ax.imshow(img_ssim_ref.T,origin='lower',cmap=mpl.cm.Greys_r)
            frame_best_ref = pickle.load(open('FRAME/frame{:04d}.p'.format(frame.id_best_ref), 'rb'))
            ax.imshow(frame_best_ref.warp.T,origin='lower',cmap=mpl.cm.Greys_r)
            ax.scatter(frame.good_old[:,1],frame.good_old[:,0],marker='o',s=15,facecolors='none',edgecolors='r',alpha=1./min([frame.number_ref_frames_used,20]))
            ax.set_title('img{:04d} with gcp from {:4d} frames '.format(frame.id_best_ref, frame.number_ref_frames_used))
            ax.set_axis_off()
            ax.set_xlim(0,frame.img.shape[0])
            ax.set_ylim(0,frame.img.shape[1])

            plt.draw()
            plt.pause(.01)

            fig.savefig('MERDE/{:04d}.png'.format(frame.id))

        
        # georef frame and compute camera pause
        #------------------------
        if flag_georef:
          
            #get cf location on raw frame
            gcps_frame = cv2.perspectiveTransform(gcps_cam.reshape(-1,1,2),np.linalg.inv(frame.H2Ref))
              
            #get camera pause
            print('get camera pause')
            flag, rvec, tvec = cv2.solvePnP(gcps_world.T, gcps_frame[:,0,:]-50, K, D)
          

            #find match between triangles and image pixels
            wkdir = './grid_img_lookuptable/'
            mytools.ensure_dir(wkdir)
            img_grid_list, grid_img_list = triangle_img_pixel_match(i_file, triangles, (ni, nj), rvec, tvec, K, D, wkdir, flag_parallel=flag_parallel) 
        
            
            temp_warp = cv2.warpPerspective(frame.temp, frame.H2Ref,             \
                                            (nj+100,ni+100),                             \
                                            borderValue=0,flags=cv2.INTER_NEAREST)
           
            #georef ref image 
            input_array = np.copy(frame.temp[50:-50,50:-50])
            georef_frame = np.zeros((nx,ny))
            for i_tri in range(len(triangles)):
                total_grid_pixel_area = 0.
                for img_idx, area_intersect in grid_img_list[i_tri]:
                    total_grid_pixel_area += area_intersect 
                    georef_frame[triangles_grid[i_tri]] += area_intersect * input_array[ img_idx ]
                if total_img_pixel_area!=0: 
                    georef_frame[triangles_grid[i_tri]]  /= total_grid_pixel_area

            ax = plt.subplot(121)
            ax.imshow(georef_frame.T,origin='lower')
            ax = plt.subplot(122)
            img = temp_warp[50:-50,50:-50]
            ax.imshow(img.T,origin='lower',interpolation='nearest',cmap=mpl.cm.Greys_r)
            ax.imshow(np.ma.masked_where(plotMask_onref00==0,plotMask_onref00).T,origin='lower',interpolation='nearest',alpha=.5)
            plt.draw()
            plt.pause(0.01)

            fig.savefig('MERDE_GEOREF/{:04d}.png'.format(frame.id))

        # set next loop
        #------------------------
        if (frame.energy >= .45) | ((nbre_consecutive_frame_above_35>2) & (frame.energy >= .4) ):
            frames_ref.append(frame)
            print('*', end=' ')
            nbre_consecutive_frame_above_35 = 0
            
            i_file += 1
            print('')
            
            continue

        if frame.energy >= .4:
            nbre_consecutive_frame_above_35 +=1
        else:
            nbre_consecutive_frame_above_35 = 0

        i_file += 1
        print('')
        


