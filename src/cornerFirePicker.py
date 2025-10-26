from __future__ import print_function
from builtins import range
from builtins import object
import numpy as np
import os
from scipy import ndimage
import matplotlib.pyplot as plt 
import pdb

class cornerFirePicker_Info(object):
    def __init__(self, line, fireName, filename, img1,  \
                 temperature, nbrePixel, hist_roi,      \
                 w,h,T_threshold, hist_bin_w,                \
                 outdir=''           ):
        self.line = line
        self.imageName = filename
        self.fireName = fireName
        self.xs = list(line.get_xdata())
        self.ys = list(line.get_ydata())
        self.temperature = temperature
        self.nbrePixel = nbrePixel
        self.hist_roi = hist_roi
        self.nbrePt = 0
        self.outdir = outdir
        self.cid = line.figure.canvas.mpl_connect('button_press_event', self)
        self.w = w
        self.h = h
        self.img1 = img1
        self.T_threshold = T_threshold
        self.hist_bin_w = hist_bin_w

    def __call__(self, event):
        print('click', event)
        if event.inaxes!=self.line.axes:
            self.line.figure.canvas.mpl_disconnect(self.cid)
            return
        
        nx,ny = self.img1.shape[:2]

        #get location of the cf
        xs = event.xdata
        ys = event.ydata
        #self.xs.append(event.xdata)
        #self.ys.append(event.ydata)

        #and its temperature, nbrePixel, label, histogram
        track_window_init = (xs,ys,self.w,self.h)
        x,y,w,h = track_window_init
        xmin = max([x-w,0])
        xmax = min([x+w+1,nx-1])
        ymin = max([y-h,0])
        ymax = min([y+h+1,ny-1])
        x_center = min([w,x])
        y_center = min([h,y]) 
        roi = self.img1[xmin:xmax,ymin:ymax] 
        if len(roi.flatten()) == 0: 
            pdb.set_trace()
        #print roi.shape
        hist_roi_ = np.histogram(roi.flatten(),bins=np.arange(self.T_threshold,max([roi.max(),(self.T_threshold+2*self.hist_bin_w)])+self.hist_bin_w,self.hist_bin_w))

        #print roi.min(), self.T_threshold
        #print roi.max(), self.T_threshold+2*self.hist_bin_w
        #print 'hist', hist_roi_
        #plt.figure()
        #plt.imshow(roi.T,interpolation='nearest',vmin=self.T_threshold,vmax=roi.max())
        #plt.show()
        #pdb.set_trace()

        #fig4=plt.figure()
        #plt.imshow(roi,interpolation='nearest')
        #plt.show()

        idx = np.where(roi > self.T_threshold)
        mask = np.zeros(roi.shape)
        mask[idx] = 1
        
        s = [[0,1,0], \
             [1,1,1], \
             [0,1,0]] # for diagonal
        labeled, num_cluster = ndimage.label(mask, structure=s )
        if num_cluster == 0:
            pdb.set_trace()
        loc = np.zeros([2,num_cluster])
        dist2Center = np.zeros(num_cluster) -999
        for i in range(num_cluster):
            idx = np.where(labeled == i+1)
            dist2Center[i] = np.sqrt( (idx[0].mean()-x_center)**2 + (idx[1].mean()-y_center)**2 )
       
        if dist2Center.max() < 0 :
            pdb.set_trace()
        label_cf = dist2Center.argmin()+1
        idx = np.where(labeled == label_cf)
        print(idx)
        temp_cf = roi[idx].mean()
        numberPixel_cf = len(idx[0])

        #update temperature 
        self.xs.append(xmin + idx[0].mean())
        self.ys.append(ymin + idx[1].mean())
        self.temperature.append(temp_cf)
        self.nbrePixel.append(numberPixel_cf)
        self.hist_roi.append([hist_roi_[0],hist_roi_[1]])

        #plot new point
        self.line.set_data(self.xs, self.ys)
        self.line.figure.canvas.draw()
        self.nbrePt += 1
        if self.nbrePt ==4: 
            self.line.figure.canvas.mpl_disconnect(self.cid)
            print('')
            print('done')
            for i_cf in range(4):
                print(self.xs[1+i_cf], self.ys[1+i_cf], self.temperature[i_cf], self.nbrePixel[i_cf])
            
            coords =           [self.xs[1:],     \
                                self.ys[1:],     \
                                self.temperature,\
                                self.nbrePixel,  \
                                self.hist_roi    ]
            plt.close(self.line.figure)
            suffix  = 'cfPixel_'
            suffix2 = 'cfHist__'
            tmp = '_'

            np.save(self.outdir+suffix +self.fireName+tmp+os.path.basename(self.imageName).split('.')[0],coords[:-1] )
            np.save(self.outdir+suffix2+self.fireName+tmp+os.path.basename(self.imageName).split('.')[0],coords[-1] )


class cornerFirePicker(object):
    def __init__(self, line,fireName,filename,suffix='cfCoord',outdir=''):
        self.line = line
        self.imageName = filename
        self.fireName = fireName
        self.suffix = suffix
        self.xs = list(line.get_xdata())
        self.ys = list(line.get_ydata())
        self.nbrePt = 0
        self.outdir = outdir
        self.cid = line.figure.canvas.mpl_connect('button_press_event', self)

    def __call__(self, event):
        print('click', event)
        if event.inaxes!=self.line.axes:
            self.line.figure.canvas.mpl_disconnect(self.cid)
            return
        self.xs.append(event.xdata)
        self.ys.append(event.ydata)
        self.line.set_data(self.xs, self.ys)
        self.line.figure.canvas.draw()
        self.nbrePt += 1
        if self.nbrePt ==4: 
            self.line.figure.canvas.mpl_disconnect(self.cid)
            print('')
            print('done')
            coords = np.array( [self.xs[1:], self.ys[1:]])
            suffix = self.suffix + '_' 
            if len(self.imageName) == 0:
                tmp = '' 
            else:
                tmp = '_'
            print(self.outdir+suffix+self.fireName+tmp+os.path.basename(self.imageName).split('.')[0])
            np.save(self.outdir+suffix+self.fireName+tmp+os.path.basename(self.imageName).split('.')[0],np.array(coords) )

