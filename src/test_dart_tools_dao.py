import subprocess
import os 

# Dart parameters
DART_HOME = ""  # set here the default path of your DART folder
DART_HOME = os.path.expanduser(DART_HOME)
if len(DART_HOME) == 0:
    try:
        DART_HOME = os.environ['DART_HOME']
    except KeyError:
        DART_HOME = None
if DART_HOME is None:
    raise EnvironmentError("You need to set your DART_HOME path, either by setting the variable above or through system environment.")

DART_LOCAL = ""  # set here the default path of your DART folder
DART_LOCAL = os.path.expanduser(DART_LOCAL)
if len(DART_LOCAL) == 0:
    try:
        DART_LOCAL = os.environ['DART_LOCAL']
    except KeyError:
        DART_LOCAL = None
if DART_LOCAL is None:
    raise EnvironmentError("You need to set your DART_LOCAL path, either by setting the variable above or through system environment.")



## input param 
#FDS
if False: 
    FireName = 'fdsExample_multiproc'
    dxy =0.04 
    dz  = 0.04
    time= 39.0
#
    root_postproc = '/home/paugam/Data/FDS/test_multiproc/Postproc/'
    dir_3DFS      = '/home/paugam/Data/FDS/test_multiproc/Postproc/3DFire/'
    dir_out       = '/home/paugam/Data/FDS/test_multiproc/Postproc/DART_maket/simulations/' 
#
    fv_thresholds = [1.e-1,  None]
    T_ambient     = 297.15
    flag_extraFDS = False
#

#KNP
FireName = 'knp14_skukuza6'
dxy =2.02 
dz  = 1
time= 599.856
#
root_postproc = '/media/paugam/goulven/data/2014_SouthAfrica_LandLord/Postproc/Skukuza6/'
dir_3DFS      = '/media/paugam/goulven/data/2014_SouthAfrica_LandLord/Postproc/Skukuza6/3DFire/'
dir_out       = '/media/paugam/goulven/data/2014_SouthAfrica_LandLord/Postproc/Skukuza6/DART_maket/simulations/' 
#
fv_thresholds = [1.e-1,  0.03]
T_ambient     = 300.15
flag_extraFDS = False
#

process = subprocess.Popen([DART_HOME+"/bin/python/python3.8", 
                            "dart_tools_dao.py", "-name", FireName, 
                            "-dxy", '{:}'.format(dxy),
                            "-dz",  '{:}'.format(dz), 
                            "-t",  '{:}'.format(time),
                            "-dirPostproc",  root_postproc,
                            "-dir3dFS",  dir_3DFS, 
                            "-dirOut",  dir_out, 
                            "-tempA", '{:}'.format(T_ambient), 
                            "-extraFDS", '{:}'.format(False),
                            "-fv", '{:},{:}'.format(*fv_thresholds)
                            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
output, error = process.communicate()
