'''
Track corner fire in Mir image
to be tested for LWIR
'''
from __future__ import print_function
from __future__ import division
from future import standard_library
standard_library.install_aliases()
from builtins import range
from past.utils import old_div
from builtins import object
import numpy as np
import cv2
import matplotlib as mpl
#mpl.use('GTKAgg')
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
from scipy import io 
from scipy import ndimage
from scipy import stats
from scipy import interpolate
from tkinter import *
import tkinter.messagebox
import time
import multiprocessing
from matplotlib.widgets import Button
from PIL import Image, ImageDraw
import socket 
#import imp
import importlib 

#homebrewed
sys.path.append('./Optris_tools/')
import read_optris
import cornerFirePicker as cFP

importlib.reload(cFP)

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  


#####################################################
def askyesorno(question): 
    root = Tk()
    root.title("tkMessageBox Demo Widget")
    root["padx"] = 20
    root["pady"] = 20    
    tkinterLabel = Label(root)
    tkinterLabel["text"] = "tkMessageBox demo running...."
    tkinterLabel.pack()

    answer = tkinter.messagebox.askyesno(title='cf question', \
        message=question )
    tkinterLabel.destroy()
    root.destroy()
    return answer


#####################################################
def add_askyesorno(fig,question):

    fig.text(0.51 - .01*len(question),0.062,question)

    if question == "Is cF selction ok?":
        callback = Index()
        axyes   = plt.axes([0.51, 0.03, 0.1, 0.07])
        axno    = plt.axes([0.61, 0.03, 0.1, 0.07])
        axReset = plt.axes([0.71, 0.03, 0.1, 0.07])
      
        byes = Button(axyes, 'yes')
        byes.on_clicked(callback.yes)

        bno = Button(axno, 'no')
        bno.on_clicked(callback.no)
        
        breset = Button(axReset, 'reset')
        breset.on_clicked(callback.reset)
        
        return callback, byes, bno,breset


    callback = Index()
    axyes   = plt.axes([0.51, 0.03, 0.1, 0.07])
    axno    = plt.axes([0.61, 0.03, 0.1, 0.07])
  
    byes = Button(axyes, 'yes')
    byes.on_clicked(callback.yes)

    bno = Button(axno, 'no')
    bno.on_clicked(callback.no)
        
    return callback, byes, bno

######################################################
class Index(object):
    ind = ''
    def yes(self, event):
        self.ind = 'yes'
        if self.ind == 'yes' :
            plt.close()

    def no(self, event):
        self.ind = 'no'
        if self.ind == 'no' :
            plt.close()
    
    def reset(self, event):
        self.ind = 'reset'
        if self.ind == 'reset' :
            plt.close()



######################################################
def warp_img(img2,img1,M): 
    idx = np.where(img2 > 0)
    coord_pts_in = np.dstack((idx[0],idx[1]))
    coord_pts_in = np.array(coord_pts_in,dtype= np.float32).reshape(-1,1,2)
    coord_pts_out = cv2.perspectiveTransform(coord_pts_in,M)

    grid_i, grid_j = np.mgrid[0:img1.shape[0], 0:img1.shape[1]]
    img2_coreg = interpolate.griddata(coord_pts_out.reshape(-1,2) , img2[idx], (grid_i, grid_j), fill_value=-999, method='nearest' )

    return img2_coreg


#####################################################
def loopOverCF(nx, ny, i_loop, img1,img2,plot_hist,fig2, T_threshold,hist_bin_w, w, h, cf_pts,cf_Hist,\
               numberPixelThreshold, distanceThreshold, tempThreshold,similarity_hist_clusterThreshold,possible_cf):
    if possible_cf is None :
        possible_cf = [[],[],[],[]]

    #start with img2
    ###############
    idx = np.where(img2 > T_threshold)
    mask2 = np.zeros(img2.shape)
    mask2[idx] = 1
    s = [[0,1,0], \
         [1,1,1], \
         [0,1,0]] # for diagonal
    labeled2, num_cluster2 = ndimage.label(mask2, structure=s )

    for i_cf in range(4):
        #print '   icf*****', i_cf
        if plot_hist :
            aax = fig2.add_subplot(2,2,i_cf+1)
            aax.set_title ('cf {:02d}'.format(i_cf))
        
        cf_pts[:2,i_cf] = np.array(np.round(cf_pts[:2,i_cf],0),dtype=np.int)
        
        temp_cf = cf_pts[2,i_cf]
        numberPixel_cf = cf_pts[3,i_cf]
        hist_roi = cf_Hist[i_cf]

        label_cluster           = np.zeros(num_cluster2)
        temp_cluster            = np.zeros(num_cluster2)
        similarity_hist_cluster = np.zeros(num_cluster2)
        numberPixel_cluster     = np.zeros(num_cluster2)
        numberPixel_cluster2     = np.zeros(num_cluster2)
        distane_PreviouscF      = np.zeros(num_cluster2)
        for i in range(num_cluster2):
            label_cluster[i] = i+1 
            idx = np.where(labeled2 == i+1)
            
            if len(idx[0]) > 30 :
                numberPixel_cluster[i] = -999
                continue

            x_cluster = idx[0].mean()
            y_cluster = idx[1].mean()

            distane_PreviouscF[i] = np.sqrt( (cf_pts[0,i_cf]-x_cluster)**2 + (cf_pts[1,i_cf]-y_cluster)**2)

            temp_cluster[i]        = np.abs(img2[idx].mean()-temp_cf)
            numberPixel_cluster[i] = np.abs(len(idx[0])-numberPixel_cf)
            numberPixel_cluster2[i] = len(idx[0])

            xmin = max([x_cluster-w,0])
            xmax = min([x_cluster+w+1,nx-1])
            ymin = max([y_cluster-h,0])
            ymax = min([y_cluster+h+1,ny-1])
            roi2 = img2[xmin:xmax,ymin:ymax]
            #hist_roi2 = np.histogram(roi2.flatten(),bins=np.arange(T_threshold,max([hist_roi[1].max(),T_threshold+2*hist_bin_w])+hist_bin_w,hist_bin_w))
            hist_roi2 = np.histogram(roi2.flatten(),bins=hist_roi[1])
            similarity_hist_cluster[i] = np.sum( (hist_roi2[0] - hist_roi[0])**2)

            #if i_loop == 0:
            #print '   all ({:.1f}-{:.1f}) {:.3f} {:.3f} {:.3f} {:.3f}'.format (x_cluster,y_cluster, numberPixel_cluster[i],distane_PreviouscF[i],temp_cluster[i], similarity_hist_cluster[i])

        idx = np.where(numberPixel_cluster != -999)
        label_cluster           = label_cluster[idx] 
        temp_cluster            = temp_cluster[idx]
        similarity_hist_cluster = similarity_hist_cluster[idx]
        numberPixel_cluster     = numberPixel_cluster[idx]
        numberPixel_cluster2    = numberPixel_cluster2[idx]
        distane_PreviouscF      = distane_PreviouscF[idx]

        #stop with this cf if we did not find cf
        if len(similarity_hist_cluster) == 0:
            continue 
        
        idx = np.where(                                               \
                        (numberPixel_cluster2 > 1)                   &\
                        (numberPixel_cluster< numberPixelThreshold)  &\
                        (distane_PreviouscF < distanceThreshold)     &\
                        (temp_cluster < tempThreshold)               &\
                        (similarity_hist_cluster < similarity_hist_clusterThreshold) )

        temp_cluster            = temp_cluster[idx]
        numberPixel_cluster     = numberPixel_cluster[idx]
        numberPixel_cluster2     = numberPixel_cluster2[idx]
        similarity_hist_cluster = similarity_hist_cluster[idx]
        label_cluster           = label_cluster[idx]
        distane_PreviouscF      = distane_PreviouscF[idx]
        
        #if i_loop == 0:
        #for i in range(temp_cluster.shape[0]):
        #    idx_ = np.where(labeled2 == label_cluster[i])
        #    x_cluster = idx_[0].mean()
        #    y_cluster = idx_[1].mean()
        #    print '   filtered ({:.1f}-{:.1f}) {:.3f} {:.3f} {:.3f} {:.3f}'.format (x_cluster,y_cluster, numberPixel_cluster[i],distane_PreviouscF[i],temp_cluster[i], similarity_hist_cluster[i])

        #print similarity_hist_cluster
        #same, stop if we did not find cf after the filtering
        if len(similarity_hist_cluster) == 0:
            continue


        # store info
        for ii in range(temp_cluster.shape[0]): 
            
            idx = np.where(labeled2 == label_cluster[ii])
            old_pts = possible_cf[i_cf]
            flag_addPt = True
            new_pt  = [idx[0].mean(),idx[1].mean(),T_threshold,label_cluster[ii]]
            #pdb.set_trace()
            for pt in old_pts:
                if (abs(new_pt[0]-pt[0]) < 2 ) & (abs(new_pt[1]-pt[1]) < 2):
                    flag_addPt = False
            if flag_addPt:
                #print '   saved ({:.1f}-{:.1f})'.format (idx[0].mean(),idx[1].mean())
                possible_cf[i_cf].append(new_pt)
        
    return possible_cf

#####################################################
def compute_similarity(src_pts_, dst_pts_in_, img1_, mask_img1_, img2_, T_threshold_ ):
    
    src_pts_in = np.dstack((src_pts_[0,:],src_pts_[1,:]))
    src_pts_in = np.array(src_pts_in,dtype= np.float32).reshape(-1,1,2)

    M, mask = cv2.findHomography(src_pts_in,dst_pts_in_, cv2.RANSAC,5.0)
    img2_coreg = warp_img(img2_,img1_,M)

    idx2_fire = np.where(img2_coreg >= T_threshold_)
    mask_img2_coreg = np.zeros(img2_coreg.shape); mask_img2_coreg[idx2_fire]=1

    idx_match = np.where( (img2_coreg>= T_threshold_ ))
    normDotProduct_ = old_div(np.abs(mask_img2_coreg[idx_match]-mask_img1_[idx_match]).sum(),len(idx_match[0])) 

    return normDotProduct_, M 

    #correlation:
    #slope, intercept, r_value, p_value, std_err = stats.linregress(img2_coreg[idx].flatten(),img1[idx].flatten())
    #correlation[ii] = r_value

#############################################################################
def func_star(args__):
    """Function to split input arguments,    
    """
    return compute_similarity(*args__) 


#####################################################
def displayCfInfo(ax,img,T_threshold,w,h,
                                   numberPixelThreshold_max,
                                   distanceThreshold_max,
                                   tempThreshold_max,
                                   similarity_hist_clusterThreshold_max,
                                   cf_pts,cf_Hist):

    #label cluster
    nx,ny = img.shape
    idx = np.where(img > T_threshold)
    mask2 = np.zeros(img.shape)
    mask2[idx] = 1
    s = [[0,1,0], \
         [1,1,1], \
         [0,1,0]] # for diagonal
    labeled, num_cluster = ndimage.label(mask2, structure=s )
   
    #loop over cf and over cf, only display the one within the limit distance
    for i_cf in range(4):
        
        hist_roi = cf_Hist[i_cf]

        for i in range(num_cluster):
            idx = np.where(labeled == i+1)
        
            if len(idx[0]) > 25 :
                continue

            x_cluster = idx[0].mean()
            y_cluster = idx[1].mean()

            distane_PreviouscF = np.sqrt( (cf_pts[0,i_cf]-x_cluster)**2 + (cf_pts[1,i_cf]-y_cluster)**2)
            
            if distane_PreviouscF > distanceThreshold_max: 
                continue

            temp_cluster        = np.abs(img[idx].mean()-cf_pts[2,i_cf])
            numberPixel_cluster = np.abs(len(idx[0])-cf_pts[3,i_cf])
            numberPixel_cluster2 = len(idx[0])

            xmin = max([x_cluster-w,0])
            xmax = min([x_cluster+w+1,nx-1])
            ymin = max([y_cluster-h,0])
            ymax = min([y_cluster+h+1,ny-1])
            roi2 = img[xmin:xmax,ymin:ymax]
        
            hist_roi2 = np.histogram(roi2.flatten(),bins=hist_roi[1])
            similarity_hist_cluster = np.sum( (hist_roi2[0] - hist_roi[0])**2)

            if similarity_hist_cluster > similarity_hist_clusterThreshold_max:
                continue

            info_Cf = 'cf {:1d}\nnbrePixel:{:3d}\ndiffnbrePixel:{:3d}\ndiffT:{:.2f}\nDistPrev:{:.2f}\ndiffHist{:.2f}'.format(i_cf,int(numberPixel_cluster2), int(numberPixel_cluster),temp_cluster,distane_PreviouscF,similarity_hist_cluster)

            ax.annotate(info_Cf, xy=(x_cluster,y_cluster), xytext=(-29,29),\
                textcoords='offset points', ha='center', va='bottom',\
                bbox=dict(boxstyle='round,pad=0.1', fc='yellow', alpha=0.3),\
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.5', color='red'))

    return ax


#####################################################
def set_upNextLoopParameter(possible_cf,loop_while_cf,numberPixelThreshold,     distanceThreshold,     tempThreshold,     similarity_hist_clusterThreshold,     T_threshold,
                                                      numberPixelThreshold_max, distanceThreshold_max, tempThreshold_max, similarity_hist_clusterThreshold_max, 
                                                      numberPixelThreshold_init,distanceThreshold_init,tempThreshold_init,similarity_hist_clusterThreshold_init,
                                                      flag_loopOverCF,flag_missingCF):

    d_numberPixelThreshold  = (old_div(numberPixelThreshold_max,numberPixelThreshold_init))**(1./(4-1))
    d_distanceThreshold     = (old_div(distanceThreshold_max,distanceThreshold_init))**(1./(4-1))
    d_tempThreshold         = (old_div(tempThreshold_max,tempThreshold_init))**(1./(4-1))
    d_similarity_hist_clusterThreshold = (old_div(similarity_hist_clusterThreshold_max,similarity_hist_clusterThreshold_init))**(1./(4-1))

    if loop_while_cf < 4:
        numberPixelThreshold             = min([numberPixelThreshold             * d_numberPixelThreshold            ,numberPixelThreshold_max            ])
        distanceThreshold                = min([distanceThreshold                * d_distanceThreshold               ,distanceThreshold_max               ])
        tempThreshold                    = min([tempThreshold                    * d_tempThreshold                   ,tempThreshold_max                   ])
        similarity_hist_clusterThreshold = min([similarity_hist_clusterThreshold * d_similarity_hist_clusterThreshold,similarity_hist_clusterThreshold_max])
    else:
        #numberPixelThreshold = min([numberPixelThreshold*d_numberPixelThreshold,numberPixelThreshold_max])
        #distanceThreshold    = min([distanceThreshold_max,distanceThreshold*3])
        #tempThreshold        = min([30,tempThreshold*1.3])
        #similarity_hist_clusterThreshold = similarity_hist_clusterThreshold* 1.5   
        numberPixelThreshold             = min([numberPixelThreshold             * d_numberPixelThreshold            ,numberPixelThreshold_max            ])
        distanceThreshold                = min([distanceThreshold                * d_distanceThreshold               ,distanceThreshold_max               ])
        tempThreshold                    = min([tempThreshold                    * d_tempThreshold                   ,tempThreshold_max                   ])
        similarity_hist_clusterThreshold = min([similarity_hist_clusterThreshold * d_similarity_hist_clusterThreshold,similarity_hist_clusterThreshold_max])
    if loop_while_cf == 4:  #limit the number of loop
        #another loop
        T_threshold = T_threshold + 2
        numberPixelThreshold = numberPixelThreshold_init
        distanceThreshold    = distanceThreshold_init
        tempThreshold        = tempThreshold_init
        similarity_hist_clusterThreshold = similarity_hist_clusterThreshold_init   
    
    if loop_while_cf == 8:  #limit the number of loop
        flag_loopOverCF = False 
        if len(possible_cf[0])*len(possible_cf[1])*len(possible_cf[2])*len(possible_cf[3]) == 0:
            flag_missingCF = True

    return numberPixelThreshold,distanceThreshold,tempThreshold,similarity_hist_clusterThreshold,T_threshold,flag_loopOverCF,flag_missingCF


#####################################################
def cornerFireLocator(root_data, root_postproc, path_mir, inputConfig, flag_parallel=False):


    cameraName                            = inputConfig.params_2DFS['cameraName']

    number_start, number_end              = inputConfig.params_cornerFireLocator['number_start'], inputConfig.params_cornerFireLocator['number_end']
    numberPixelThreshold_init             = inputConfig.params_cornerFireLocator['numberPixelThreshold_init']
    distanceThreshold_init                = inputConfig.params_cornerFireLocator['distanceThreshold_init']
    tempThreshold_init                    = inputConfig.params_cornerFireLocator['tempThreshold_init']
    similarity_hist_clusterThreshold_init = inputConfig.params_cornerFireLocator['similarity_hist_clusterThreshold_init']
    numberPixelThreshold_max              = inputConfig.params_cornerFireLocator['numberPixelThreshold_max']
    distanceThreshold_max                 = inputConfig.params_cornerFireLocator['distanceThreshold_max']
    tempThreshold_max                     = inputConfig.params_cornerFireLocator['tempThreshold_max']
    similarity_hist_clusterThreshold_max  = inputConfig.params_cornerFireLocator['similarity_hist_clusterThreshold_max']
    T_threshold_init                      = inputConfig.params_cornerFireLocator['T_threshold_init']
    hist_bin_w                            = inputConfig.params_cornerFireLocator['hist_bin_w']
    roi_w                                 = inputConfig.params_cornerFireLocator['roi_w'] 
    roi_h                                 = inputConfig.params_cornerFireLocator['roi_h']
    normDotProduct_limit_good             = inputConfig.params_cornerFireLocator['normDotProduct_limit_good']
    normDotProduct_limit_good_ask         = inputConfig.params_cornerFireLocator['normDotProduct_limit_good_ask']
    nbre_consecutice_bad_frame_limit      = inputConfig.params_cornerFireLocator['nbre_consecutice_bad_frame_limit']
    diff_nbrePixelOut_limit               = inputConfig.params_cornerFireLocator['diff_nbrePixelOut_limit']
    flag_reset_start                      = inputConfig.params_cornerFireLocator['flag_reset_start']
    flag_displayCfInfo                    = inputConfig.params_cornerFireLocator['flag_displayCfInfo']
    plot_hist                             = inputConfig.params_cornerFireLocator['plot_hist']


    i_start = 0
    i_end = -2
    mat_file = sorted(glob.glob(path_mir+'*.MAT'))
    for ifile, file_ in  enumerate(mat_file):
        if number_start in file_:
            i_start = ifile
        if number_end in file_:
            i_end = ifile

    mat_file = np.array(mat_file[i_start:i_end+1])

    similarity_image = []
    out_dir  = root_postproc + 'MIR/cfPixel_'+cameraName+'/'
    ensure_dir(out_dir)

    mpl.rcParams['text.usetex'] = False
    mpl.rcParams['font.family'] = 'Comic Sans MS'
    mpl.rcParams['axes.linewidth'] = 1
    mpl.rcParams['axes.labelsize'] = 14.
    mpl.rcParams['xtick.labelsize'] = 12.
    mpl.rcParams['ytick.labelsize'] = 12.
    mpl.rcParams['figure.subplot.left'] = .05
    mpl.rcParams['figure.subplot.right'] = .95
    mpl.rcParams['figure.subplot.top'] = .9
    mpl.rcParams['figure.subplot.bottom'] = .12
    mpl.rcParams['figure.subplot.hspace'] = 0.05
    mpl.rcParams['figure.subplot.wspace'] = 0.05   

    nbre_consecutice_bad_frame = 0
    graph_on=False
    for i_file, filename in enumerate(mat_file[:-1]):
            
        fileCfPicxel = 'cfPixel_'+cameraName+'_'+os.path.basename(filename).split('.')[0]+'.npy'
        fileCfHist   = 'cfHist__'+cameraName+'_'+os.path.basename(filename).split('.')[0]+'.npy'


        if (i_file == 0) & ((flag_reset_start) | (not os.path.isfile(out_dir+fileCfPicxel)) ):
            image1_name = filename
            res = io.loadmat(image1_name)
            idx_key_datetime = np.where(['DateTime' in list(res.keys())[ii] for ii in range(len(list(res.keys())))])
            key_datetime = list(res.keys())[idx_key_datetime[0][0]]
            img1_time = datetime.datetime(*np.array(res[key_datetime][0],dtype=np.int))
            img1 = res[key_datetime.split('_')[0]][::-1].T
            nx,ny = img1.shape[:2]
            
            fig = plt.figure(figsize=(15,10))
            ax = fig.add_subplot(111)
            ax.set_title('click to build line segments')
            ima = ax.imshow(img1.T,origin='lower',interpolation='nearest',vmin=T_threshold_init,vmax=T_threshold_init+10)
            line, = ax.plot([0],[0],linestyle='None', marker='+', color='w', markersize=20)
            temperature = []; nbrePixel = []; hist_roi = []
            ax.set_xlim(0,nx-1)
            ax.set_ylim(0,ny-1)
            #line, = ax.plot([0], [0])  # empty line
            #linebuilder = cFP.cornerFirePicker(line,cameraName,image1_name,temperatue,nbrePixel, hist_roi, label, flag='pixel',outdir=out_dir)
            linebuilder = cFP.cornerFirePicker_Info(line, cameraName, image1_name, img1,   \
                                               temperature, nbrePixel, hist_roi, \
                                               roi_w, roi_h ,T_threshold_init, hist_bin_w,                \
                                               outdir=out_dir)

            plt.show()
            cf_pts  = np.load(out_dir+fileCfPicxel)
            cf_Hist = np.load(out_dir+fileCfHist)

            



        elif ( not flag_reset_start) & ( os.path.isfile(out_dir+fileCfPicxel)):
            cf_pts_new = np.load(out_dir+fileCfPicxel)
            cf_Hist_new = np.load(out_dir+fileCfHist)
             
            res = io.loadmat(filename)
            idx_key_datetime = np.where(['DateTime' in list(res.keys())[ii] for ii in range(len(list(res.keys())))])
            key_datetime = list(res.keys())[idx_key_datetime[0][0]]
            
            time_new = datetime.datetime(*np.array(res[key_datetime][0],dtype=np.int))
            img_new = res[key_datetime.split('_')[0]][::-1].T
            nx,ny = img_new.shape[:2]  
            imgag_name_new =  filename

            continue


        else:
            cf_pts = np.array(cf_pts_new)
            cf_Hist = np.array(cf_Hist_new)
            
            cf_pts_new = np.zeros(cf_pts.shape)
            cf_Hist_new = []
            
            img1 = np.array(img_new)
            image1_name = imgag_name_new
            img1_time   = time_new

        if not graph_on :
            plt.ion()
            fig1 = plt.figure(figsize=(18,9))
            if plot_hist:
                fig2 = plt.figure()
            else:
                fig2 = None
            graph_on = True    

        print('')
        print(i_file, os.path.basename(filename), img1_time)
        print('-----------')
        print(cf_pts)
        print('-----------')


        #conver to nearest int
        #cf_pts = np.array(np.round(cf_pts,0),dtype=np.int)
        
        #open new image
        image2_name = mat_file[i_file+1]
        res = io.loadmat(image2_name)
        idx_key_datetime = np.where(['DateTime' in list(res.keys())[ii] for ii in range(len(list(res.keys())))])
        key_datetime = list(res.keys())[idx_key_datetime[0][0]]
        img2_time = datetime.datetime(*np.array(res[key_datetime][0],dtype=np.int))
        img2 = res[key_datetime.split('_')[0]][::-1].T 

        numberPixelThreshold = numberPixelThreshold_init
        distanceThreshold    = distanceThreshold_init
        tempThreshold        = tempThreshold_init
        similarity_hist_clusterThreshold = similarity_hist_clusterThreshold_init
        flag_loopOverCF = True
        loop_while_cf = 0
        flag_missingCF = False
        T_threshold = T_threshold_init
        possible_cf = None
        normDotProduct = None
        diff_nbrePixelOut = None
        while (flag_loopOverCF):

            print('loop over cf: iter ', loop_while_cf)
            #print '---------------'
            #print 'nbrePixel: ', numberPixelThreshold
            #print 'distance: ', distanceThreshold
            #print 'temp: ', tempThreshold
            #print 'hist diff: ', similarity_hist_clusterThreshold
            if plot_hist:
                fig2.clear() 
            possible_cf = loopOverCF(nx,ny,loop_while_cf,img1,img2,plot_hist,fig2,T_threshold,hist_bin_w,roi_w, roi_h, cf_pts,cf_Hist,
                                                         numberPixelThreshold,distanceThreshold,tempThreshold,similarity_hist_clusterThreshold,
                                                         possible_cf)
            if plot_hist:
                fig2.canvas.draw()

            print('# possible cf =', len(possible_cf[0]), len(possible_cf[1]), len(possible_cf[2]), len(possible_cf[3]))

            if len(possible_cf[0])*len(possible_cf[1])*len(possible_cf[2])*len(possible_cf[3]) == 0: # we are missing one cf 
                loop_while_cf += 1
                numberPixelThreshold,distanceThreshold,tempThreshold,similarity_hist_clusterThreshold,\
                T_threshold,flag_loopOverCF,flag_missingCF  =   \
                                 set_upNextLoopParameter (possible_cf,loop_while_cf,
                                                          numberPixelThreshold,     distanceThreshold,     tempThreshold,     similarity_hist_clusterThreshold,     T_threshold,
                                                          numberPixelThreshold_max, distanceThreshold_max, tempThreshold_max, similarity_hist_clusterThreshold_max, 
                                                          numberPixelThreshold_init,distanceThreshold_init,tempThreshold_init,similarity_hist_clusterThreshold_init,
                                                          flag_loopOverCF,flag_missingCF)
                                 #set_upNextLoopParameter(possible_cf,
                                 #                        loop_while_cf,numberPixelThreshold,distanceThreshold,\
                                 #                        tempThreshold,similarity_hist_clusterThreshold,T_threshold,\
                                 #                        distanceThreshold_max,numberPixelThreshold_init,distanceThreshold_init,\
                                 #                        tempThreshold_init,similarity_hist_clusterThreshold_init,flag_loopOverCF,flag_missingCF)
                continue

            #select the write selection of cf by warping all possible set of cf
            ####################################################################    
            idx_fire = np.where(img1 >= T_threshold_init)
            mask_img1 = np.zeros(img1.shape); mask_img1[idx_fire]=1
            
            #first get the result from the best cf selection
            dst_pts_in = np.dstack((cf_pts[0,:],cf_pts[1,:]))
            dst_pts_in = np.array(dst_pts_in,dtype= np.float32).reshape(-1,1,2)
           
            nbre_set_init = len(possible_cf[0])*len(possible_cf[1])*len(possible_cf[2])*len(possible_cf[3])
            print('nbre set of cfs init', nbre_set_init) 

            if nbre_set_init > 1000: # going nowhere 
                loop_while_cf += 1
                numberPixelThreshold,distanceThreshold,tempThreshold,similarity_hist_clusterThreshold,\
                T_threshold,flag_loopOverCF,flag_missingCF  =   \
                                 set_upNextLoopParameter (possible_cf,loop_while_cf,
                                                          numberPixelThreshold,     distanceThreshold,     tempThreshold,     similarity_hist_clusterThreshold,     T_threshold,
                                                          numberPixelThreshold_max, distanceThreshold_max, tempThreshold_max, similarity_hist_clusterThreshold_max, 
                                                          numberPixelThreshold_init,distanceThreshold_init,tempThreshold_init,similarity_hist_clusterThreshold_init,
                                                          flag_loopOverCF,flag_missingCF)

                continue

            possible_cf_saved = np.zeros([4,4,nbre_set_init])
            ii = 0
            for cf1 in possible_cf[0]:
                for cf2 in possible_cf[1]:
                    for cf3 in possible_cf[2]:
                        for cf4 in possible_cf[3]:

                            flag_possible_cf = True
                            tmp = np.array([[cf1[0],cf2[0],cf3[0],cf4[0]],[cf1[1],cf2[1],cf3[1],cf4[1]]])
                            for i_ in range(4):
                                j_range = list(range(4))
                                j_range.remove(i_)
                                for j_ in j_range:
                                    if (tmp[:,i_]-tmp[:,j_]).sum() == 0:
                                        flag_possible_cf = False

                            if flag_possible_cf:
                                idx = np.where(possible_cf_saved[0,0,:]>0)[0]
                                for i_idx in idx:
                                    if (tmp[0,:] - possible_cf_saved[0,:,i_idx]).sum() + (tmp[1,:] - possible_cf_saved[1,:,i_idx]).sum()== 0 :
                                        flag_possible_cf = False

                            if flag_possible_cf:
                                possible_cf_saved[0,:,ii] = tmp[0,:]
                                possible_cf_saved[1,:,ii] = tmp[1,:]
                                possible_cf_saved[2,:,ii] = [cf1[2],cf2[2],cf3[2],cf4[2]]
                                possible_cf_saved[3,:,ii] = [cf1[3],cf2[3],cf3[3],cf4[3]]


                            else:
                                possible_cf_saved[0,:,ii] = np.zeros([1,4]) - 999
                                possible_cf_saved[1,:,ii] = np.zeros([1,4]) - 999
                                possible_cf_saved[2,:,ii] = np.zeros([1,4]) - 999
                                possible_cf_saved[3,:,ii] = np.zeros([1,4]) - 999
            
                            ii += 1

            idx = np.where (possible_cf_saved[0,0,:]>=0)[0]
            nbre_set = len(idx)
            possible_cf_saved = possible_cf_saved[:,:,idx]
            print('nbre set of cfs ', nbre_set) 
            
            if nbre_set == 0:
                loop_while_cf += 1
                numberPixelThreshold,distanceThreshold,tempThreshold,similarity_hist_clusterThreshold,\
                T_threshold,flag_loopOverCF,flag_missingCF  =   \
                                 set_upNextLoopParameter (possible_cf,loop_while_cf,
                                                          numberPixelThreshold,     distanceThreshold,     tempThreshold,     similarity_hist_clusterThreshold,     T_threshold,
                                                          numberPixelThreshold_max, distanceThreshold_max, tempThreshold_max, similarity_hist_clusterThreshold_max, 
                                                          numberPixelThreshold_init,distanceThreshold_init,tempThreshold_init,similarity_hist_clusterThreshold_init,
                                                          flag_loopOverCF,flag_missingCF)
                continue
            
            if (nbre_set > 200) & (loop_while_cf > 5) :
                flag_loopOverCF = False
                flag_missingCF = True     # exit loop we are going nowhere 
                break 

            normDotProduct = np.zeros(nbre_set)
            homo_matrix = []
            #correlation = np.zeros(nbre_set)
            
            #warp the different possible cf on all the core of the machine
            args_here = []
            for ii in range(possible_cf_saved.shape[2]):
                src_pts = possible_cf_saved[:,:,ii]
                args_here.append([src_pts, dst_pts_in, img1, mask_img1, img2, T_threshold_init])

            if flag_parallel:
                # set up a pool to run the parallel processing
                cpus = multiprocessing.cpu_count()
                pool = multiprocessing.Pool(processes=cpus)

                # then the map method of pool actually does the parallelisation  
                results = pool.map(func_star, args_here)
                pool.close()
                pool.join()
                for i, res in enumerate(results):
                    normDotProduct[i] = np.array(res[0])
                    homo_matrix.append(res[1])

            else:
                for ii in range(possible_cf_saved.shape[2]):      
                    normDotProduct[ii], homo = func_star(args_here[ii])
                    homo_matrix.append(homo)

            #print 'dotP = ', normDotProduct
            #print 'corr = ', correlation
           
            #select cf  
            ##########
            ii_selected = [normDotProduct.argmin()]
            if len(ii_selected)>1:
                ii_selected = [ii_selected[0]]
            
          

            #get cf Info, and update next possible candidate 
            ###############################
            for i_cf in range(4):
                
                hist_roi = cf_Hist[i_cf]
                
                x_cluster = possible_cf_saved[0,i_cf,ii_selected]
                y_cluster = possible_cf_saved[1,i_cf,ii_selected]

                idx = np.where(img2 > possible_cf_saved[2,i_cf,ii_selected]) #use same threshodl
                mask2 = np.zeros(img2.shape)
                mask2[idx] = 1
                s = [[0,1,0], \
                     [1,1,1], \
                     [0,1,0]] # for diagonal
                labeled2, num_cluster2 = ndimage.label(mask2, structure=s )
                idx = np.where(labeled2 == possible_cf_saved[3,i_cf,ii_selected]) # get label index 

                temp_cluster           =img2[idx].mean()
                numberPixel_cluster    = len(idx[0])

                xmin = max([x_cluster-roi_w,0])
                xmax = min([x_cluster+roi_w+1,nx-1])
                ymin = max([y_cluster-roi_h,0])
                ymax = min([y_cluster+roi_h+1,ny-1])
                roi2 = img2[xmin:xmax,ymin:ymax]

                hist_roi2 = np.histogram(roi2.flatten(),bins=hist_roi[1])
              
                cf_pts_new[0,i_cf] = x_cluster           # x 
                cf_pts_new[1,i_cf] = y_cluster           # y 
                cf_pts_new[2,i_cf] = temp_cluster        # T
                cf_pts_new[3,i_cf] = numberPixel_cluster # Nbre Pixel

                cf_Hist_new.append(hist_roi2)                        # histogram
     
            #nbre pf pixel out of the plot (plot is here the cf contour)
            ###############################
            plotmask = np.zeros(img1.shape) 

            # polygon = [(x1,y1),(x2,y2),...] or [x1,y1,x2,y2,...]
            width, height = plotmask.shape
            polygon =[ tuple( np.array(np.round(cf_pts[0:2,i_cf],0) ,dtype=np.int) ) for i_cf in range(4) ]

            imgMask = Image.new('L', (width, height), 0)
            ImageDraw.Draw(imgMask).polygon(polygon, outline=1, fill=1)
            mask = np.array(imgMask).T
            idx=np.where(mask != 0)
            plotmask[idx] = mask[idx]
        
            img2_coreg = warp_img(img2,img1,homo_matrix[ii_selected[0]])
            
            idx_out = np.where(plotmask !=1 )
            diff_nbrePixelOut = old_div(abs(1.*len(np.where(img1[idx_out]>T_threshold_init)[0]) - 1.*len(np.where(img2_coreg[idx_out]>T_threshold_init)[0])), \
                                    (1.*len(np.where(img1[idx_out]>T_threshold_init)[0])))

            print('normDotProduct_selected', normDotProduct[ii_selected][0],diff_nbrePixelOut)

            # discussion to know if we keep the cf  
            ######################################

            if normDotProduct[ii_selected][0] < normDotProduct_limit_good:
                flag_loopOverCF = False
            else:
                if loop_while_cf < 8:  #limit the number of loop
                    loop_while_cf += 1
                    numberPixelThreshold,distanceThreshold,tempThreshold,similarity_hist_clusterThreshold,\
                    T_threshold,flag_loopOverCF,flag_missingCF  =   \
                                 set_upNextLoopParameter (possible_cf,loop_while_cf,
                                                          numberPixelThreshold,     distanceThreshold,     tempThreshold,     similarity_hist_clusterThreshold,     T_threshold,
                                                          numberPixelThreshold_max, distanceThreshold_max, tempThreshold_max, similarity_hist_clusterThreshold_max, 
                                                          numberPixelThreshold_init,distanceThreshold_init,tempThreshold_init,similarity_hist_clusterThreshold_init,
                                                          flag_loopOverCF,flag_missingCF)

        #######################
        #end while loop over cf   

        if normDotProduct is None:
            flag_missingCF = True # never create a possible_cf_saved

        if not flag_missingCF:

            fig1.clear()    
            ax = fig1.add_subplot(121)
            ax.imshow(np.ma.masked_where(img1<T_threshold_init,img1).T,interpolation='nearest',origin='lower',vmin=T_threshold_init,vmax=500)
            ax.set_title(os.path.basename(image1_name))
            bx = fig1.add_subplot(122)
            bx.imshow(np.ma.masked_where(img2<T_threshold_init,img2).T,interpolation='nearest',origin='lower',vmin=T_threshold_init,vmax=500)
            bx.set_title(os.path.basename(image2_name)+'  similarity = {:.3f}'.format(normDotProduct[ii_selected][0]))

            if flag_displayCfInfo :
                bx = displayCfInfo(bx,img2,T_threshold_init,roi_w, roi_h,\
                                           numberPixelThreshold_init,
                                           distanceThreshold_init,
                                           tempThreshold_init,
                                           similarity_hist_clusterThreshold_init,
                                           cf_pts,cf_Hist)


            for i_cf in range(4):
                ii_idx = np.arange(normDotProduct.shape[0])
                idx = np.where(ii_idx!=ii_selected[0])
                
                for ii in ii_idx[idx]:
                    bx.scatter(possible_cf_saved[0,i_cf,ii],possible_cf_saved[1,i_cf,ii],c='None',edgecolors='k',s=100)
                
                ii = ii_selected[0]
                if (diff_nbrePixelOut<diff_nbrePixelOut_limit):
                    bx.scatter(possible_cf_saved[0,i_cf,ii],possible_cf_saved[1,i_cf,ii],c='None',s=100,edgecolors='r',alpha=1.)

                ax.scatter(cf_pts[0,i_cf],cf_pts[1,i_cf],c='None',edgecolors='r')
            
            ax.set_xlim(0,nx-1)
            ax.set_ylim(0,ny-1)
            bx.set_xlim(0,nx-1)
            bx.set_ylim(0,ny-1)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            bx.set_xticklabels([])
            bx.set_yticklabels([])
            fig1.canvas.draw()
            plt.show(block=False)
        
            #decide if the selection is good
            #################################
            if diff_nbrePixelOut > diff_nbrePixelOut_limit : 
                answerok = 'no'
            else: 
                if normDotProduct[ii_selected][0] > .5:
                    answerok = 'no'

                if normDotProduct[ii_selected][0] > normDotProduct_limit_good_ask:
                    callback,byes,bno,breset = add_askyesorno(fig1, "Is cF selction ok?")
                    plt.show(block=True)
                    answerok = callback.ind
                    fig1 = plt.figure(figsize=(18,9))
                
                else:
                    answerok = 'yes'

        else: 
            answerok = 'no' # could not find cf: ie low temperature or out of the frame 
          
        if answerok == 'yes':
            #write file 
            np.save(out_dir + 'cfPixel_'+cameraName+'_'+os.path.basename(image2_name).split('.')[0]+'.npy',cf_pts_new)
            np.save(out_dir + 'cfHist__'+cameraName+'_'+os.path.basename(image2_name).split('.')[0]+'.npy',cf_Hist_new)
            
            img_new    = img2
            imgag_name_new = image2_name
            time_new = img2_time
            similarity_image.append(normDotProduct[ii_selected][0])
            nbre_consecutice_bad_frame = 0

        elif answerok == 'no' :
            
            nbre_consecutice_bad_frame += 1
            #if last good frame was more than 10 frames ago we ask
            #user if he wants to rest manually otherwise skip the frame
            if nbre_consecutice_bad_frame <= nbre_consecutice_bad_frame_limit :
                cf_pts_new = cf_pts
                cf_Hist_new = cf_Hist
                img_new    = img1
                imgag_name_new = image1_name
                time_new = img1_time

            else:
            
                if plot_hist:
                    plt.close(fig2)
                fig1.clear()    
                ax = fig1.add_subplot(121)
                ax.imshow(np.ma.masked_where(img1<T_threshold_init,img1).T,interpolation='nearest',origin='lower',vmin=T_threshold_init,vmax=480)
                ax.set_title(os.path.basename(image1_name))
                bx = fig1.add_subplot(122)
                bx.imshow(np.ma.masked_where(img2<T_threshold_init,img2).T,interpolation='nearest',origin='lower',vmin=T_threshold_init,vmax=480)
                bx.set_title(os.path.basename(image2_name))
                #if best_cf is not None: 
                #    for cf in best_cf:
                #        bx.scatter(cf[0],cf[1],color='r',marker='+',s=80)
                
                if flag_displayCfInfo :
                    bx = displayCfInfo(bx,img2,T_threshold_init,roi_w, roi_h,
                                   numberPixelThreshold_init,
                                   distanceThreshold_init,
                                   tempThreshold_init,
                                   similarity_hist_clusterThreshold_init,
                                   cf_pts,cf_Hist)
                
                if possible_cf is not None: 
                    for i_cf in range(4):
                        for cf in possible_cf[i_cf]:
                            bx.scatter(cf[0],cf[1],c='None',edgecolors='k',s=100)
                for i_cf in range(4): 
                    ax.scatter(cf_pts[0,i_cf],cf_pts[1,i_cf],c='None',edgecolors='r')
                
                #plt.imshow(roi)
                #plt.scatter(50,50,c='w')
                ax.set_xlim(0,nx-1)
                ax.set_ylim(0,ny-1)
                bx.set_xlim(0,nx-1)
                bx.set_ylim(0,ny-1)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                bx.set_xticklabels([])
                bx.set_yticklabels([])
            

                fig1.canvas.draw()
                plt.show(block=False)

                #answerok = askyesorno("Do you want to reset cF manually?")
                callback,byes,bno = add_askyesorno(fig1, 'Do you want to reset cf in right panel?')
                plt.show(block=True)
                res = callback.ind
                if res == 'yes':
                    answerok = True
                elif res == 'no':
                    answerok = False
                else:
                    pdb.set_trace()

                fig1 = plt.figure(figsize=(18,9))

                if answerok:
                    plt.ioff()
                    plt.close(fig1)
                    fileCfPicxel = 'cfPixel_'+cameraName+'_'+os.path.basename(image2_name).split('.')[0]+'.npy'
                    fileCfHist   = 'cfHist__'+cameraName+'_'+os.path.basename(image1_name).split('.')[0]+'.npy'
                    if os.path.isfile(out_dir+fileCfPicxel):
                        os.remove(out_dir+fileCfPicxel)
                    fig3 = plt.figure(figsize=(15,10))
                    ax = fig3.add_subplot(111)
                    ax.set_title('click to build line segments')
                    ima = ax.imshow(img2.T,origin='lower',interpolation='nearest',vmin=T_threshold_init,vmax=T_threshold_init+10)
                    line, = ax.plot([0],[0],linestyle='None', marker='+', color='w', markersize=20)
                    ax.set_xlim(0,nx-1)
                    ax.set_ylim(0,ny-1)
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])
                    bx.set_xticklabels([])
                    bx.set_yticklabels([])
                    temperature = []; nbrePixel = []; hist_roi = []
                    #line, = ax.plot([0], [0])  # empty line
                    linebuilder = cFP.cornerFirePicker_Info(line, cameraName, image2_name, img2,   \
                                                   temperature, nbrePixel, hist_roi, \
                                                   roi_w, roi_h ,T_threshold_init, hist_bin_w,                \
                                                   outdir=out_dir)
                    plt.show(block=True)
                    if os.path.isfile(out_dir+fileCfPicxel):
                        cf_pts_new  = np.load(out_dir+fileCfPicxel)  
                        cf_Hist_new = np.load(out_dir+fileCfHist)

                        #get ready for next iteration
                        img_new    = img2
                        imgag_name_new = image2_name
                        time_new = img2_time
                        similarity_image.append(-888)
                        nbre_consecutice_bad_frame = 0
                   
                    else: #skip frame
                        cf_pts_new = cf_pts
                        cf_Hist_new = cf_Hist
                        img_new    = img1
                        imgag_name_new = image1_name
                        time_new = img1_time

                    plt.ion()
                    fig1 = plt.figure(figsize=(18,9))

                else: # skip frame
                    cf_pts_new = cf_pts
                    cf_Hist_new = cf_Hist

                    img_new    = img1
                    imgag_name_new = image1_name
                    time_new = img1_time
        elif answerok == 'reset' :
            
            plt.ioff()
            plt.close(fig1)
            fileCfPicxel = 'cfPixel_'+cameraName+'_'+os.path.basename(image2_name).split('.')[0]+'.npy'
            fileCfHist   = 'cfHist__'+cameraName+'_'+os.path.basename(image1_name).split('.')[0]+'.npy'
            if os.path.isfile(out_dir+fileCfPicxel):
                os.remove(out_dir+fileCfPicxel)

            fig3 = plt.figure(figsize=(15,10))
            ax = fig3.add_subplot(111)
            ax.set_title('click to build line segments')
            ima = ax.imshow(img2.T,origin='lower',interpolation='nearest',vmin=T_threshold_init,vmax=T_threshold_init+10)
            line, = ax.plot([0],[0],linestyle='None', marker='+', color='w', markersize=20)
            ax.set_xlim(0,nx-1)
            ax.set_ylim(0,ny-1)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            bx.set_xticklabels([])
            bx.set_yticklabels([])
            temperature = []; nbrePixel = []; hist_roi = []
            #line, = ax.plot([0], [0])  # empty line
            linebuilder = cFP.cornerFirePicker_Info(line, cameraName, image2_name, img2,   \
                                           temperature, nbrePixel, hist_roi, \
                                           roi_w, roi_h ,T_threshold_init, hist_bin_w,                \
                                           outdir=out_dir)
            plt.show(block=True)
            if os.path.isfile(out_dir+fileCfPicxel):
                cf_pts_new  = np.load(out_dir+fileCfPicxel)  
                cf_Hist_new = np.load(out_dir+fileCfHist)

                #get ready for next iteration
                img_new    = img2
                imgag_name_new = image2_name
                time_new = img2_time
                similarity_image.append(-888)
                nbre_consecutice_bad_frame = 0
            else: #skip frame
                cf_pts_new = cf_pts
                cf_Hist_new = cf_Hist
                img_new    = img1
                imgag_name_new = image1_name
                time_new = img1_time
     
            plt.ion()
            fig1 = plt.figure(figsize=(18,9))

    #end of the loop over the frame


###########################################
if __name__ == '__main__':
###########################################

    #pc_name = socket.gethostname()
    #if pc_name == 'ubu':
    #    root = '/mnt/discE/KNP14/'
    #elif pc_name == 'landlord':
    #    root = '/home/paugam/2014_SouthAfrica/'
    #else:
    #    print 'who am I?'
    #    sys.exit()

    FireName = 'test'
    flag_parallel = True

    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print('run cornerFireLocator for ', FireName)
    print('            flag_parallel:', flag_parallel)
    print('>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    inputConfig = importlib.machinery.SourceFileLoader.load_source('input_params_'+FireName,os.getcwd()+'/input_config/input_params_'+FireName+'.py').load_module()

    root_data     = inputConfig.params_2DFS['root'] + inputConfig.params_2DFS['root_data_in'] 
    root_postproc = inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/' 
    path_mir = root_postproc + inputConfig.params_2DFS['dir_MIR']+'/MAT/'


    if inputConfig.params_cornerFireLocator['change_file_name']:
        #change MAT file name to have all the same number of character
        ##############################################################
        mat_file = sorted(glob.glob(path_mir+'*.MAT'))
        for ifile, file_ in  enumerate(mat_file):
            file_here = file_.split('/')[-1]
            nbre_file = int(file_here.split('Q')[1].split('.')[0])
            new_file_name = path_mir + '/SEQ{:06d}.MAT'.format(nbre_file)
            os.rename(file_, new_file_name)


    #start tracking corner Fire
    ###########################
    cornerFireLocator(root_data, root_postproc, path_mir, inputConfig, flag_parallel=flag_parallel )

