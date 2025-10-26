import numpy as np 
import matplotlib.pyplot as plt
import math 
import os
import sys
import datetime
import glob
from PIL import Image
import pdb 
import subprocess 
import shutil 
import struct

#home brewed or assimilated
import get_exif


################################################
def get_month_number(string):

    if string == 'june':
        return 6
    else:
        print 'month not define in get_month_number yet'
        sys.exit()


################################################
def ensureDir(f):
    import os
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)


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
def extract_image_from_video(video_in,ignition_time,time_shift):

    ##copy video file localy
    #shutil.copy2(video_in,'./')
    #shutil.copy2(os.path.dirname(video_in)+'/'+os.path.basename(video_in).split('.')[0]+'.MOI' ,'./')
    
    ##extract images every 0.1 second
    rate = 10
    subprocess.call(['avconv', '-i',os.path.basename(video_in),'-vsync','1','-r','{0:d}'.format(rate),'-vf','scale=1120:630','-qscale', '1',\
                     '-f','image2','foo-%06d.JPG'])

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
    for image__ in sorted(image_):
        sec = 1. * int(image__.split('foo-')[1].split('.')[0])/rate
        time_s = (time_first_frame + datetime.timedelta(0,sec) -ignition_time).total_seconds() + time_shift
        line = os.path.basename(image__) + "   {0:13.6f}\n".format(time_s)
        f.write(line)
    f.close()

    #clean directory
    image_ = glob.glob('./*.JPG')
    im_dir_input = '../image_out/'
    ensureDir(im_dir_input)
    for image__ in sorted(image_):
        shutil.move(image__,im_dir_input)
    shutil.move(time_list,im_dir_input)

    #os.remove(os.path.basename(video_in))
    #os.remove(moi_file)
    return im_dir_input


###############################################
if __name__ == '__main__':
###############################################

    dir_root = '/home/paugam/2013_rose/'
    dir_postproc = '/home/paugam/2013_rose/Postproc/'

    #day_Fire = '14_june_2013'
    #day_Fire = '16_june_2013'
    day_Fire = '17_june_2013'

    if day_Fire == '14_june_2013' : 
        run_number = 'RUN1'
        input_dir = 'Tower_Video/'
        video_in = 'MOV002.MOD'
        box_l = 510
        box_r = 290
        box_u = 80
        box_b = 150
        rot   = -1.
        time_shift = 17.  # in second >0 if the nadir camera in advance 

    if day_Fire == '16_june_2013' :
        run_number = 'RUN1'
        input_dir = 'Tower_Video/'
        video_in = 'MOV001.MOD'
        box_l = 510
        box_r = 290
        box_u = 80
        box_b = 150
        rot   = -1.
        time_shift = 00.  # in second >0 if the nadir camera in advance 
    
    if day_Fire == '17_june_2013' :
        run_number = 'RUN2'
        input_dir = 'Tower_Video/'
        video_in = 'MOV006.MOD'
        box_l = 510
        box_r = 200
        box_u = 30
        box_b = 150
        rot   = -1.
        time_shift = 3.74 # in second >0 if the nadir camera in advance 
    
    dir_fire_input  = dir_root     + day_Fire + '/' + run_number + '/'
    dir_fire_output = dir_postproc + day_Fire + '/' + run_number + '/'

    year  = int(day_Fire.split('_')[2])
    month = get_month_number(day_Fire.split('_')[1])
    day   = int(day_Fire.split('_')[0])
    
    im_dir_input = dir_fire_input + input_dir
    im_dir_output = dir_fire_output + 'Photo_Nadir/'
    ensureDir(im_dir_output)

    #ignition time
    time_ignition_file = dir_fire_input  + 'ignition_time.dat'
    f = open(time_ignition_file,'r')
    time_info = f.readlines()
    f.close()
    start_time = time_info[0].rstrip()
    end_time   = time_info[1].rstrip()

    ignition_time = datetime.datetime(year,month,day,               \
                                      int(start_time.split(':')[0]),\
                                      int(start_time.split(':')[1]),\
                                      int(start_time.split(':')[2]),\
                                      )

    # extract image
    ###############
    fire_day = datetime.datetime(year,month,day,0,0,0)
    im_dir_input = extract_image_from_video(im_dir_input+video_in,ignition_time,time_shift)
    #im_dir_input = '../image_out/'
   
    #crop image
    ################
    filenames = glob.glob(im_dir_input+'*.JPG')  

    i = 0 
    i_tot = len(filenames)
    for filename in sorted(filenames):
        print "{0:4d}%\r".format(int(float(i)/i_tot * 100)),
        i+=1
        sys.stdout.flush()

        filename_base = os.path.basename(filename)

        image = Image.open(filename)
        image_rot = image.rotate(rot)
        w,h = image_rot.size
        
        imageC = image_rot.crop((box_l,box_u,w-box_r,h-box_b))
        imageC.save(im_dir_output+filename_base)

    if os.path.exists(im_dir_output+'time_filename.txt'): 
        os.remove(im_dir_output+'time_filename.txt')
    shutil.move(im_dir_input+'time_filename.txt',im_dir_output)

    #clean image_out if populated
    files = glob.glob('../image_out/*')
    if len(files) > 0:
        for file_ in files :
            os.remove(file_)
    os.rmdir('../image_out/')
