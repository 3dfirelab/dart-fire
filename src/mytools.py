from __future__ import division
from past.utils import old_div
import os 

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  

#######################################################################
def UTMZone(lon, lat):
    return int(old_div((lon + 180), 6)) + 1 


