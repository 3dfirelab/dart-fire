import numpy as np
import sys, os
from skimage import io
DART_HOME = '/home/paugam/DART581_1217/'
DART_LOCAL = '/home/paugam/DART_user_data/'
sys.path.append(os.path.join(DART_HOME, "bin", "python_script", "DAO"))
import dao
import pdb 
import shutil 


#############################################################
def create_raster_dem(outputDir_simu,nx,ny,nz,dx,dy,dz):

    z0_dart = 0.9*dz
    
    zero_level = 1.0663275133993011e-05
    dem = np.zeros([nx,ny]) + z0_dart
    dem[0,0] = zero_level

    file_dem = outputDir_simu + '/dem_raster.tif'
    io.imsave( file_dem, dem, plugin='tifffile',check_contrast=False)
    
    #file_dem = outputDir_simu + '/dem_raster.img'
    #f = open(file_dem,'wb')
    #for i in range(nx):
    #    for j in range(ny):
    #        f.write(struct.pack('d',dem[i,j]))
    #f.close()
    
    return z0_dart, dem


simulation_name = 'fdsExample_multiproc_039_00_s'
simulation_name2 = 't_039_00_s'
dir_simulation = '/home/paugam/Data/FDS/test_multiproc/Postproc/DART_maket//'
length, width, height = 2.0, 2.0, 1.0
dxy, dz = 0.04, 0.04
nx,ny,nz = 50, 50, 25

dir_current_simulation = dir_simulation+'simulations/'+simulation_name2+'/'

# some aliases on dao types
TriangleProperty = dao.TriangleProperty
Triangle = dao.Triangle
Turbid = dao.Turbid
Fluid = dao.Fluid
Matrix4 = dao.Matrix4
    
    
#lambertian
PHASE_GND_ID = 0
PHASE_SHEET_ID = 4

#Fluid
PHASE_ACETONE_ID = 3
TEMP_FUN_GND_ID = 0


sim = dao.createNewScene(simulation_name, DART_HOME, DART_LOCAL, (length, width, height), (dxy, dz), lux_mode=True)

out = sim.getOutputDAO()
mockup = out.getMockup(dao.Mockup.EMPTY)

dim = mockup.getMockupDimension()
size = mockup.getSceneSize()
cell = mockup.getCellSize()


#set DEM
#-----------------
create_raster_dem(dir_current_simulation+'input/',nx,ny,nz,dxy,dxy,dz)
shutil.copy(dir_current_simulation+'/input/dem_raster.tif', DART_LOCAL + 'simulations/'+simulation_name+'/input/')
zscale = 1.


# load DEM file
dem = dao.DEMloader(DART_LOCAL + 'simulations/'+simulation_name+'/input/dem_raster.tif', size,  cell, repeat=False, scale=True, zscale=zscale)
dem.load()
groundProperty = TriangleProperty(TriangleProperty.GROUND, False, TriangleProperty.LAMBERTIAN, PHASE_GND_ID, TEMP_FUN_GND_ID)

dem.addToMockup(mockup, groundProperty),#False, False, zscale, )

#add fluid
fluid = Fluid(density=1.e-1, fluidOpticalPropertyID=1, temperatureID=0)
mockup.addPatch(fluid, [0.8,0.8,0], [.4,.4,.4])


mockup.save(sceneSize=size, cellSize=cell, centeredCube=False)

