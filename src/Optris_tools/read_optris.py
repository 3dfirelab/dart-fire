import numpy as np 
import matplotlib as mpl
import matplotlib.pyplot as plt
import asciitable
import sys
import glob
import pdb 
import os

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
    return out

####################################################
def plot_optris(temp,dir_out,filename):
    
    mpl.rcParams['figure.subplot.left'] = 0
    mpl.rcParams['figure.subplot.right'] = .85
    mpl.rcParams['figure.subplot.top'] = 1.
    mpl.rcParams['figure.subplot.bottom'] = .0
    mpl.rcParams['figure.subplot.hspace'] = 0.1
    mpl.rcParams['figure.subplot.wspace'] = 0.1

    vmin = 10.#temp.min()
    vmax = 30.#temp.max() # 600. # min([600,temp.max()])
    fig = plt.figure()
    ax = plt.subplot(111)
    im = ax.imshow(temp.T,interpolation='nearest',vmin = vmin, vmax = vmax)
    ax.set_axis_off()
    cbaxes = fig.add_axes([0.87, 0.08, 0.03, 0.84])
    cbar = fig.colorbar(im,cax = cbaxes,orientation='vertical')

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

#################################################
if __name__ == "__main__":
#################################################

    #dir_data = './'
    #dir_data = '/media/paugam/LaCie/KNP14/22th/optris/'

    #dir_data_in = '/run/user/1000/gvfs/smb-share:server=192.168.1.100,share=data/27th/helicopter_optris/'
    #dir_data_out = '/mnt/discE/KNP14/Postproc/0827_b1/optris/'
       
    #dir_data_in  = '/home/paugam/2014_SouthAfrica/22th/burn1/helicopter_optris/'
    #dir_data_out = '/home/paugam/2014_SouthAfrica/Postproc/Shabeni3/optris/' 
    #dir_data_in  = '/home/paugam/2014_SouthAfrica/27th/burn1/helicopter_optris/'
    #dir_data_out = '/home/paugam/2014_SouthAfrica/Postproc/Napi1/optris/'   
    dir_data_in  = '/mnt/data/2014_SouthAfrica/26th/calibaration_vis_IR/26nextMorning/optris/csv/'
    dir_data_out =  '/mnt/data/2014_SouthAfrica/26th/calibaration_vis_IR/26nextMorning/optris/png/' 
    
    exp_name = 'burn1' 

    dir_in  = dir_data_in  #+ exp_name + '/'
    dir_out = dir_data_out #+ exp_name + '_png/'

    ensure_dir(dir_out)
    filenames = sorted(glob.glob(dir_in+'*.csv'))
    for filename in filenames:
        print filename
        #read
        optris_temp = read_optris(filename)
        
        #plot
        plot_optris(optris_temp,dir_out,filename)

