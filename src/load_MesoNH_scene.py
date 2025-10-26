from __future__ import print_function
from __future__ import division
from builtins import zip
from builtins import range
from past.utils import old_div
import sys
import numpy as np
import vtk
import pdb 
import matplotlib.pyplot as plt
from matplotlib import cm
from netCDF4 import Dataset
import scipy.interpolate
import os
import subprocess
from scipy import interpolate
import importlib
from vtk import *
from vtk.util import numpy_support as VN
import asciitable 
import glob 
import math 
from osgeo import gdal,osr,ogr
import f90nml 
import pickle 
import itertools 

#homebrewed
sys.path.append('./3dInterp/')
import interp
import fireScene2D as fS2D
sys.path.append('./tools/')
import myPickle

#####################################################
def ensure_dir(f):
    d = os.path.dirname(f)
    if not os.path.exists(d):
        os.makedirs(d)  


################################################################
def _read_vtk_mesh(reader, file_name):
    '''Uses a vtkReader to return a vtkUnstructuredGrid.
    '''
    reader.SetFileName(file_name)
    reader.Update()
    return reader.GetOutput()


################################################################
def _read_points(vtk_mesh):
    num_points = vtk_mesh.GetNumberOfPoints()
    # construct the points list
    points = np.empty(num_points, np.dtype((float, 3)))
    for k in range(num_points):
        points[k] = np.array(vtk_mesh.GetPoint(k))
    return points
  

################################################################  
def _read_cells_nodes(vtk_mesh):
  
    num_cells = vtk_mesh.GetNumberOfCells()
    # Assume that all cells have the same number of local nodes.
    max_num_local_nodes = vtk_mesh.GetCell(0).GetNumberOfPoints()
    cells_nodes = np.empty(num_cells,
                              dtype=np.dtype((int, max_num_local_nodes))
                              )
  
    for k in range(num_cells):
        cell = vtk_mesh.GetCell(k)
        num_local_nodes = cell.GetNumberOfPoints()
        assert num_local_nodes == max_num_local_nodes, 'Cells not uniform.'
        if num_local_nodes == max_num_local_nodes:
            # Gather up the points.
            for l in range(num_local_nodes):
                cells_nodes[k][l] = cell.GetPointId(l)
  
    return cells_nodes
  

################################################################ 
def _read_point_data(vtk_data):
    '''Extract point data from a VTK data set.
    '''
    arrays = []
    for k in range(vtk_data.GetPointData().GetNumberOfArrays()):
        arrays.append(vtk_data.GetPointData().GetArray(k))
  
    # Go through all arrays, fetch psi and A.
    out = {}
    for array in arrays:
        # read the array
        array_name = array.GetName()
        num_entries = array.GetNumberOfTuples()
        num_components = array.GetNumberOfComponents()
        out[array_name] = np.empty((num_entries, num_components))
        for k in range(num_entries):
            for i in range(num_components):
                out[array_name][k][i] = array.GetComponent(k, i)
  
    return out
  
  
################################################################
def _read_field_data(vtk_data):
    '''Gather field data.
    '''
    vtk_field_data = vtk_data.GetFieldData()
    num_arrays = vtk_field_data.GetNumberOfArrays()
  
    field_data = {}
    for k in range(num_arrays):
        array = vtk_field_data.GetArray(k)
        name = array.GetName()
        num_values = array.GetDataSize()
        # Data type as specified in vtkSetGet.h.
        data_type = array.GetDataType()
        if data_type == 1:
            dtype = np.bool
        elif data_type in [2, 3]:
            dtype = np.str
        elif data_type in [4, 5, 6, 7, 8, 9]:
            dtype = np.int
        elif data_type in [10, 11]:
            dtype = np.float
        else:
            raise TypeError('Unknown VTK data type %d.' % data_type)
        values = np.empty(num_values, dtype=dtype)
        for i in range(num_values):
            values[i] = array.GetValue(i)
        field_data[name] = values
  
    return field_data


####################################################
def read_foreFireOutput(filename):
    reader = vtk.vtkXMLUnstructuredGridReader()
    vtk_mesh = _read_vtk_mesh(reader, filename)

    points = _read_points(vtk_mesh)
    point_data = _read_point_data(vtk_mesh)
    
    tmp = np.array([points[i,:].sum() for i in range(points.shape[0])])
    index_goodPt = np.where(tmp != 0)[0]

    out = np.zeros(len(index_goodPt),dtype=np.dtype([('x',float),('y',float),('z',float),\
                                                     ('u',float),('v',float),('w',float),('vmod',float),('normal_x',float),('normal_y',float)]))   
    out = out.view(np.recarray)
    
    out.x = points[index_goodPt,0]
    out.y = points[index_goodPt,1]
    out.z = points[index_goodPt,2]

    for i,index in enumerate(index_goodPt):
        out.u[i]    = point_data['velocity'][index][0]
        out.v[i]    = point_data['velocity'][index][1]
        out.w[i]    = point_data['velocity'][index][2]
        out.vmod[i] = point_data['vmod'][index]
        
        out.normal_x[i] = old_div(out.u[i], out.vmod[i])
        out.normal_y[i] = old_div(out.v[i], out.vmod[i])

    return out 


#####################################################################
def read_mesoNH_time(input_):

    if os.path.isfile(input_):
        reader = asciitable.NoHeader()
        reader.data.splitter.delimiter = ' '
        reader.data.splitter.process_line = None
        data = reader.read(input_)
        item=('mm',0.)
        time = np.array([item]*len(data),dtype=np.dtype([('filename','U100'),('seconds',float)]))
        time = time.view(np.recarray)
        time.filename = data['col1']
        time.seconds = data['col2']

    elif os.path.isdir(input_):
        time_ = []
        filename_ = []
        for file_ in sorted(glob.glob(input_+'*.nc4')):
            if os.path.basename(file_).split('.')[-2] == '000': continue
            #with MESONH official netcdf
            #open file
            ncfile = Dataset(file_,'r')
            nctime = ncfile.variables['DTCUR__TIME']
            #0D var
            time_.append(nctime.getValue().data)
            filename_.append(os.path.basename(file_))
        
        item=('mm',0.)
        time = np.array([item]*len(time_),dtype=np.dtype([('filename','U200'),('seconds',float)]))
        time = time.view(np.recarray)
        time.filename = filename_
        time.seconds  = time_

    else: 
        print ('pb in read_mesoNH_time')
        pdb.set_trace()

    return time


#######################################################################
def UTMZone(lon, lat):
    return int(old_div((lon + 180), 6)) + 1 


#####################################################################
def read_mesoNH(inputConfig, filename, time_all_frame):

    #constant 
    c_p = 1005.   # J  / kg / K
    R   =  287.05 #  J / kg / K
    kappa = old_div(R, c_p)
    pressure_ref = 1.e5 # Pa
    
    #open file
    ncfile = Dataset(filename,'r')
 
    #nctime = ncfile.variables['DTCUR__TIME']

    ncx  = ncfile.variables['XHAT']
    ncy  = ncfile.variables['YHAT']
    ncz  = ncfile.variables['ZHAT']
    ncrhodrefz = ncfile.variables['RHOREFZ']


    nczs  = ncfile.variables['ZS']

    ncTheta      = ncfile.variables['THT']
    ncTke      = ncfile.variables['TKET']

    ncSvm        = ncfile.variables['SVT001']
    ncthw        =  ncfile.variables['THW_FLX']
    ncpressure   = ncfile.variables['PABST']

    ncu   = ncfile.variables['UT']
    ncv   = ncfile.variables['VT']
    ncw   = ncfile.variables['WT']

    ncrvap   = ncfile.variables['RVT']
    try:
        ncrcloud = ncfile.variables['RCT']
        ncrrain = ncfile.variables['RRT']
        ncrice = ncfile.variables['RIT']
    except: 
        ncrcloud = np.zeros_like(ncrvap) 
        ncrrain  = np.zeros_like(ncrvap) 
        ncrice   = np.zeros_like(ncrvap) 

    #0D var
    time = time_all_frame.seconds[np.where(time_all_frame.filename == os.path.basename(filename))[0][0]]

    #1D var
   
    try:
        wgs84 = osr.SpatialReference( ) # Define a SpatialReference object
        wgs84.ImportFromEPSG( 4326 ) # And set it to WGS84 using the EPSG code
        utm = osr.SpatialReference()
        utm.SetWellKnownGeogCS( 'WGS84' )
        x_hatLAT00 = float(ncfile.variables['LAT'][0,0])
        y_hatLON00 = float(ncfile.variables['LON'][0,0])
        centerpt = [y_hatLON00, x_hatLAT00] 
        flag_hemisphere = 1 if centerpt[1] > 0 else  0
        utm.SetUTM( UTMZone( *centerpt) , flag_hemisphere)
        conv_ll2utm = osr.CoordinateTransformation(wgs84, utm)
        conv_utm2ll = osr.CoordinateTransformation(utm,wgs84)
        x_hat00, y_hat00  = conv_ll2utm.TransformPoint(*centerpt[::-1])[:2]  
        flag_whereToapplyShift = 'MNH_done'

    except: 
        #in ideal mode, use shif define in 03_ff config file that is applied to firedata
        x_hat00, y_hat00 = 0,0
        flag_whereToapplyShift = 'fireData_todo'

    #LIMIT DOMAIN for FIREFLUX
    iib=31
    iie=len(ncx)-21
    jjb=100
    jje=160
    
    #conversion to utm
    x_hat = ncx[iib:iie] + x_hat00
    y_hat = ncy[jjb:jje] + y_hat00
    z_hat = ncz[:]
   
    rhodrefz = ncrhodrefz[:]

    #2D var
    zs = nczs[jjb:jje,iib:iie].T

    #3D var
    theta_raw    = ncTheta[:,jjb:jje,iib:iie].T
    tke_raw      = ncTke[:,jjb:jje,iib:iie].T
    svm_raw      = ncSvm[:,jjb:jje,iib:iie].T
    thw_raw      = ncthw[:,jjb:jje,iib:iie].T
    p_raw        = ncpressure[:,jjb:jje,iib:iie].T
    u_raw        = ncu[:,jjb:jje,iib:iie].T
    v_raw        = ncv[:,jjb:jje,iib:iie].T
    w_raw        = ncw[:,jjb:jje,iib:iie].T
    #microphysics
    rvap_raw      = ncrvap[:,jjb:jje,iib:iie].T
    rcloud_raw    = ncrcloud[:,jjb:jje,iib:iie].T
    rrain_raw     = ncrrain[:,jjb:jje,iib:iie].T
    rice_raw      = ncrice[:,jjb:jje,iib:iie].T

    # close file
    ncfile.close()
   
    nx= theta_raw.shape[0]-2
    ny= theta_raw.shape[1]-2
    nz= theta_raw.shape[2]-2
   
    #edge
    xe = x_hat[1:] 
    ye = y_hat[1:] 

    #centered
    xc = x_hat[1:-1] + .5*(x_hat[1]-x_hat[0])
    yc = y_hat[1:-1] + .5*(y_hat[1]-y_hat[0])
   
    z_top = z_hat[-1]
    zb = np.zeros([nx+2,ny+2,nz+2])
    for k in range(nz+2):
        zb[:,:,k] = (old_div(z_hat[k], z_top)) * (z_top - zs[:,:]) + zs[:,:]

    zc = np.zeros([nx,ny,nz])
    for k in range(nz):
        zc[:,:,k] = zb[1:-1,1:-1,k+1] + .5*(zb[1:-1,1:-1,k+2]-zb[1:-1,1:-1,k+1])

    #plt.switch_backend('Qt5Agg')
    #plt.imshow(theta_raw[:,:,0].T, origin='lower')
    #plt.show()
    #pdb.set_trace()

    #grid the data 
    #grid the data 
    dtype_here = [\
                  ('xc',float),('yc',float),('zc',float),\
                  ('u',float),('v',float),('w',float),\
                  ('tracer',float),\
                  ('theta',float),('temp',float),('rhod',float),('tke',float),\
                  ('rvap',float),('rcloud',float),('rrain',float),('rice',float)]
    
    out = np.zeros([nx,ny,nz],dtype=np.dtype(dtype_here))   
    out = out.view(np.recarray)
    out.yc, out.xc, out.zc = np.meshgrid(yc,xc,z_hat[1:-1]) # use fake vertical grid here 
    out.zc = zc                                           # just to fill the horizontal grid

    out.theta = theta_raw[1:-1,1:-1,1:-1]
    out.tke = tke_raw[1:-1,1:-1,1:-1]
    out.temp = theta_raw[1:-1,1:-1,1:-1] * (p_raw[1:-1,1:-1,1:-1]/pressure_ref)**(kappa)  
    
    out.u = u_raw[1:-1,1:-1,1:-1]
    out.v = v_raw[1:-1,1:-1,1:-1]
    out.w = w_raw[1:-1,1:-1,1:-1]
    
    out.rvap    = rvap_raw[1:-1,1:-1,1:-1]
    out.rclound = rcloud_raw[1:-1,1:-1,1:-1]
    out.rrain   = rrain_raw[1:-1,1:-1,1:-1]
    out.rice    = rice_raw[1:-1,1:-1,1:-1]
 
    out.tracer = svm_raw[1:-1,1:-1,1:-1]

    rhodref = np.zeros_like(thw_raw)
    for i,j in list(itertools.product(range(rhodref.shape[0]),range(rhodref.shape[1]))):
        rhodref[i,j,:] = rhodrefz[:]

    out.rhod = p_raw[1:-1,1:-1,1:-1] / (R * out.temp)
    
    '''
    out = np.zeros([nx,ny,nz],dtype=np.dtype([('xc',float),('yc',float),('zc',float),\
                                                     ('theta',float),('tracer',float),('Temp',float)]))   
    out = out.view(np.recarray)
    out.yc, out.xc, out.zc = np.meshgrid(yc,xc,z_hat[1:-1]) # use fake vertical grid here 
    out.zc = zc                                          # just to fill the horizontal grid
    out.theta = theta_raw[1:-1,1:-1,1:-1]
    out.tracer = svm_raw[1:-1,1:-1,1:-1]
    out.Temp = theta_raw[1:-1,1:-1,1:-1] * (old_div(p_raw[1:-1,1:-1,1:-1],pressure_ref))**(kappa)  
    out.u = u_raw[1:-1,1:-1,1:-1]
    out.v = v_raw[1:-1,1:-1,1:-1]
    out.w = w_raw[1:-1,1:-1,1:-1]
    '''

    grid_edge = np.zeros([nx+1,ny+1,nz+1],dtype=np.dtype([('x',float),('y',float),('z',float)]))
    grid_edge = grid_edge.view(np.recarray)
    grid_edge.y, grid_edge.x, grid_edge.z = np.meshgrid(ye,xe,z_hat[1:])
    grid_edge.z = zb[1:,1:,1:]
    
    ground = np.zeros([nx,ny],dtype=np.dtype([('xc',float),('yc',float),('heatFlux',float),('orography',float)]))   
    ground = ground.view(np.recarray)
    ground.yc, ground.xc = np.meshgrid(yc,xc)
    ground.orography = zs[1:-1,1:-1]
    ground.heatFlux  = old_div(old_div((1./inputConfig.params_cte['chf_to_HRR_ratio']) * c_p,R) * p_raw[1:-1,1:-1,1], theta_raw[1:-1,1:-1,1]) * thw_raw[1:-1,1:-1,1] * 1.e-3 # kW/m2

    return  out, grid_edge, time, ground, flag_whereToapplyShift  


######################################################################
def interp_mesonh(MesoNH, grid_edge, ground, dxy, Lz, dz, flag_returnOnlyAtm=False, diag_grid = None, param_grids=None):

    if dxy is not None:
        dx, dy = dxy

        #interpolate MesoNH output on regular grid
        x = np.arange(grid_edge.x.min(),grid_edge.x.max()+dx,dx) 
        y = np.arange(grid_edge.y.min(),grid_edge.y.max()+dy,dy) 
        z = np.arange(0,Lz+dz,dz) 
        xc = .5*(x[1:]+x[:-1])
        yc = .5*(y[1:]+y[:-1])
        zc = .5*(z[1:]+z[:-1])
   
    else: 
        dx = diag_grid.grid_e[1,1,]-diag_grid.grid_e[0,0]
        x= np.array( list(diag_grid.grid_e[:,0]) + [diag_grid.grid_e[-1,0]+dx] )
        
        dy = diag_grid.grid_n[1,1,]-diag_grid.grid_n[0,0]
        y= np.array( list(diag_grid.grid_n[0,:]) + [diag_grid.grid_n[0,-1]+dy] )
       

        xc = .5*(x[1:]+x[:-1])
        yc = .5*(y[1:]+y[:-1])
        
        z = np.arange(0,Lz+dz,dz) 
        zc = .5*(z[1:]+z[:-1])
       
    idx_ =  np.where(  (x>=grid_edge.x.min()) & (x<=grid_edge.x.max()) )
    iib = idx_[0].min()
    iie = idx_[0].max()
   
    idx_ =  np.where(  (y>=grid_edge.y.min()) & (y<=grid_edge.y.max() ) )
    jjb = idx_[0].min()
    jje = idx_[0].max()
    

    nx_raw = x.shape[0]
    ny_raw = y.shape[0]
    if (iib>0) | (iie<x.shape[0]-1) | (jjb>0) | (jje<y.shape[0]-1):

        x  =  x[iib:iie]
        x= np.array( list(x) + [x[-1]+dx] )

        y  =  y[jjb:jje]
        y= np.array( list(y) + [y[-1]+dy] )
        
        xc = .5*(x[1:]+x[:-1])
        yc = .5*(y[1:]+y[:-1])



    #output
    nx = x.shape[0]-1; ny = y.shape[0]-1; nz = z.shape[0]-1
    out = np.zeros([nx,ny,nz],dtype=np.dtype([('xc',float),('yc',float),('zc',float),\
                                              ('theta',float),('tracer',float),('temp',float),
                                              ('u',float),('v',float),('w',float),('flag_grd',float),\
                                              ('H2O',float)]))   
    out = out.view(np.recarray)
    out.yc, out.xc, out.zc = np.meshgrid(yc,xc,zc) 

    #if param_grids is not None: 
    #    out.xc += param_grids['x']
    #    out.yc += param_grids['y']

    if not(flag_returnOnlyAtm):
        out2D = np.zeros([nx,ny],dtype=np.dtype([('xc',float),('yc',float),\
                                                 ('orography',float),('heatFlux',float)]))   
        out2D = out2D.view(np.recarray)
        out2D.yc, out2D.xc = np.meshgrid(yc,xc) 
    else: 
        out2D = None


    ##
    ##3D field
    ##
    #setup input for interpolation
    xin = grid_edge.x[:,0,0]
    yin = grid_edge.y[0,:,0]
    zin = grid_edge.z - grid_edge.z.min() 
    #print zin.shape
    #print xc.shape[0], yc.shape[0], zc.shape[0]
    nxin,nyin,nzin = xin.shape[0], yin.shape[0], zin.shape[2]
    qin = np.zeros([nxin,nyin,nzin,7])
    qin[:-1,:-1,:-1,0] = MesoNH.theta
    qin[:-1,:-1,:-1,1] = MesoNH.tracer
    qin[:-1,:-1,:-1,2] = MesoNH.temp
    qin[:-1,:-1,:-1,3] = MesoNH.u
    qin[:-1,:-1,:-1,4] = MesoNH.v
    qin[:-1,:-1,:-1,5] = MesoNH.w
    try:
        qin[:-1,:-1,:-1,6] = MesoNH.rhod * MesoNH.rvap
    except: 
        qin[:-1,:-1,:-1,6] = MesoNH.H2O

    #run  interpolation
    res = interp.interpolation(xc,yc,zc,xin,yin,zin,qin)
    
    #save in out array 
    out.theta  = res[:,:,:,0]
    out.tracer = res[:,:,:,1]
    out.temp   = res[:,:,:,2]
    out.u      = res[:,:,:,3]
    out.v      = res[:,:,:,4]
    out.w      = res[:,:,:,5]
    out.H2O    = res[:,:,:,6]
   
    # flag ground cell
    idx=np.where(out.theta < 0 )
    for i,j,k in zip(idx[0],idx[1],idx[2]):
        out.flag_grd[i,j,k] = 1

    if ground is not None:
        ##
        ##2D field
        ##
        xin = ground.xc.flatten()
        yin = ground.yc.flatten()
        coord_pts = np.dstack((xin,yin))
     
        if not(flag_returnOnlyAtm):
            #run  interpolation
            out2D.orography = interpolate.griddata(coord_pts.reshape(-1,2) , ground.orography.flatten(), (out2D.xc, out2D.yc),fill_value=0, method='nearest' )
            out2D.heatFlux  = interpolate.griddata(coord_pts.reshape(-1,2) , ground.heatFlux.flatten(),  (out2D.xc, out2D.yc),fill_value=0, method='nearest' )

    '''
    ax = plt.subplot(121)
    ax.imshow(res.T,origin='lower',interpolation='nearest',extent=(out.xc.min()-dx/2,out.xc.max()+dx/2,out.yc.min()-dy/2,out.yc.max()+dy/2))
    ax = plt.subplot(122)
    ax.imshow(ground.heatFlux.T,origin='lower',interpolation='nearest',extent=(grid_edge.x.min(),grid_edge.x.max(),grid_edge.y.min(),grid_edge.y.max()))
    plt.show()

    '''
   
    if (iib>0) | (iie<nx_raw-1) | (jjb>0) | (jje<ny_raw-1):
        out_ = np.zeros([(iie-iin)+1,(jje-jjb)+1,nz],dtype=out.dtype.descr)
        out_ = out_.view(np.recarray)
        out_[iib:iie,jjb:jje,:]=out[:,:,:]
        out = out_
       
        if out2D is not None:
            out2D_ = np.zeros([(iie-iin)+1,(jje-jjb)+1],dtype=out2D.dtype.descr)
            out2D_ = out2D_.view(np.recarray)
            out2D_[iib:iie,jjb:jje]=out2D[:,:]
            out2D = out2D_


    return out, out2D 


#############################################################
def dump_netcdf(outputDir,name_simu,x,y,z,Firescene,time,flag_write='append'):

    filename_out = os.path.join(outputDir,"firescene_"+name_simu+".nc")

    if flag_write == 'init' :
        if os.path.isfile(filename_out):
            os.remove(filename_out)
        ncfile = Dataset(filename_out,'w')
        
        ncfile.description = 'example of 3D Fire scene for a fuelf type of 100% cured matted grass with a moisture content of 11%'
       
        # Global attributes
        setattr(ncfile, 'created', 'R. Paugam') 
        setattr(ncfile, 'company', 'KCL Geog')
        setattr(ncfile, 'title', '3Dfirescene')

        # dimensions
        ncfile.createDimension('x',x.shape[0])
        ncfile.createDimension('y',y.shape[0])
        ncfile.createDimension('z',z.shape[0])
        ncfile.createDimension('time',None)

        # variables
        ncx = ncfile.createVariable('x', 'f8', ('x',))
        setattr(ncx, 'long_name', 'x')
        setattr(ncx, 'standard_name', 'x')
        setattr(ncx, 'units','m')

        ncy = ncfile.createVariable('y', 'f8', ('y',))
        setattr(ncy, 'long_name', 'y')
        setattr(ncy, 'standard_name', 'y')
        setattr(ncy, 'units','m')
        
        ncz = ncfile.createVariable('z', 'f8', ('z',))
        setattr(ncz, 'long_name', 'z')
        setattr(ncz, 'standard_name', 'z')
        setattr(ncz, 'units','m')
            
        ncTime = ncfile.createVariable('time', 'f8', ('time',))
        setattr(ncTime, 'long_name', 'time')
        setattr(ncTime, 'standard_name', 'time')
        setattr(ncTime, 'units','seconds since fire ignition')

        ncTheta    = ncfile.createVariable('Theta',    'f8', ('time','z', 'y', 'x',))
        setattr(ncTheta, 'long_name', 'Potential Temperature') 
        setattr(ncTheta, 'standard_name', 'Theta') 
        setattr(ncTheta, 'units', 'K') 
        setattr(ncTheta, 'valid_min', '{0:6.3f}'.format( Firescene.theta.min())) 
        setattr(ncTheta, 'valid_max', '{0:6.3f}'.format( Firescene.theta.max())) 
        
        ncTracer    = ncfile.createVariable('Tracer',    'f8', ('time','z', 'y', 'x',))
        setattr(ncTracer, 'long_name', 'Passive Tracer') 
        setattr(ncTracer, 'standard_name', 'svm') 
        setattr(ncTracer, 'units', '-') 
        setattr(ncTracer, 'valid_min', '{0:6.3f}'.format( Firescene.tracer.min())) 
        setattr(ncTracer, 'valid_max', '{0:6.3f}'.format( Firescene.tracer.max())) 
        '''
        ncCO2  = ncfile.createVariable('CO2',  'f8', ('time','z', 'y', 'x',))
        setattr(ncCO2, 'long_name', 'CO2 concentration') 
        setattr(ncCO2, 'standard_name', 'CO2') 
        setattr(ncCO2, 'units', '??') 
        #setattr(ncCO2, '_FillValue', '-9999') 
        setattr(ncCO2, 'valid_min', '{0:6.3f}'.format( Firescene.Temp.min())) 
        setattr(ncCO2, 'valid_max', '{0:6.3f}'.format( Firescene.Temp.max())) 

        ncsoot = ncfile.createVariable('soot', 'f8', ('time','z', 'y', 'x',))
        setattr(ncsoot, 'long_name', 'soot volume fraction') 
        setattr(ncsoot, 'standard_name', 'fv') 
        setattr(ncsoot, 'units', 'K') 
        #setattr(ncsoot, '_FillValue', '-9999') 
        setattr(ncsoot, 'valid_min', '{0:6.3f}'.format( Firescene.fv.min())) 
        setattr(ncsoot, 'valid_max', '{0:6.3f}'.format( Firescene.fv.max())) 

        ncCO   = ncfile.createVariable('CO',   'f8', ('time','z', 'y', 'x',))
        setattr(ncCO, 'long_name', 'CO concentration') 
        setattr(ncCO, 'standard_name', 'CO') 
        setattr(ncCO, 'units', '??') 
        #setattr(ncCO, '_FillValue', '-9999') 
        setattr(ncCO, 'valid_min', '{0:6.3f}'.format( Firescene.CO.min())) 
        setattr(ncCO, 'valid_max', '{0:6.3f}'.format( Firescene.CO.max())) 
        
        ncflag   = ncfile.createVariable('flag',   'f8', ('time','z', 'y', 'x',))
        setattr(ncflag, 'long_name', 'location flame') 
        setattr(ncflag, 'standard_name', 'flameLoc') 
        setattr(ncflag, 'units', '-') 
        #setattr(ncflag, '_FillValue', '-9999') 
        setattr(ncflag, 'valid_min', '{0:6.3f}'.format( Firescene.flag.min())) 
        setattr(ncflag, 'valid_max', '{0:6.3f}'.format( Firescene.flag.max())) 
        
        ncflagVeg   = ncfile.createVariable('flag_veg',   'f8', ('time','z', 'y', 'x',))
        setattr(ncflagVeg, 'long_name', 'location vegetation') 
        setattr(ncflagVeg, 'standard_name', 'vegLoc') 
        setattr(ncflagVeg, 'units', '-') 
        #setattr(ncflag, '_FillValue', '-9999') 
        setattr(ncflagVeg, 'valid_min', '{0:6.3f}'.format( Firescene.flag_veg.min())) 
        setattr(ncflagVeg, 'valid_max', '{0:6.3f}'.format( Firescene.flag_veg.max())) 
        
        ncTveg    = ncfile.createVariable('T_veg',    'f8', ('time','z', 'y', 'x',))
        setattr(ncT, 'long_name', 'Temperature vegetation') 
        setattr(ncT, 'standard_name', 'Tveg') 
        setattr(ncT, 'units', 'K') 
        #setattr(ncT, '_FillValue', '-9999') 
        setattr(ncT, 'valid_min', '{0:6.3f}'.format( Firescene.Temp_veg.min())) 
        setattr(ncT, 'valid_max', '{0:6.3f}'.format( Firescene.Temp_veg.max())) 
        '''

        ncx[:] = x
        ncy[:] = y
        ncz[:] = z       
        
        i_time = 0

    elif flag_write == 'append':
        ncfile = Dataset(filename_out,'a')
        
        ncx    = ncfile.variables['x']
        ncy    = ncfile.variables['y']
        ncz    = ncfile.variables['z']
        ncTime = ncfile.variables['time']

        ncTheta       = ncfile.variables['Theta']
        ncTracer      = ncfile.variables['Tracer']
        #ncCO2     = ncfile.variables['CO2']
        #ncsoot    = ncfile.variables['soot']
        #ncCO      = ncfile.variables['CO']
        #ncflag    = ncfile.variables['flag']
        #ncflagVeg = ncfile.variables['flag_veg']
        #ncTveg    = ncfile.variables['T_veg']
        
        i_time = ncT.shape[0]

    else:
        print('issue with flag_write_netcdf')
        pdb.set_trcae()

    print('#################')
    print('i_time, time = ', i_time, time)
    ncTime[i_time] = time

    def for_display_in_netcdf(arr):
        nx,ny,nz = arr.shape
        
        #arr_out = np.zeros([nx,ny,nz])
        #for kk in range(nz):
        #    tmp = arr[:,:,kk]
        #    arr_out[:,:,kk] = tmp.T

        return np.swapaxes(arr,0,2)

    ncTheta[i_time,:,:,:]       = for_display_in_netcdf(Firescene.theta[:,:,:])
    ncTracer[i_time,:,:,:]       = for_display_in_netcdf(Firescene.tracer[:,:,:])
    
    #ncCO2[i_time,:,:,:]     = for_display_in_netcdf(Firescene.CO2[:,:,:])
    #ncCO[i_time,:,:,:]      = for_display_in_netcdf(Firescene.CO[:,:,:])
    #ncsoot[i_time,:,:,:]    = for_display_in_netcdf(Firescene.soot[:,:,:])
    #ncflag[i_time,:,:,:]    = for_display_in_netcdf(Firescene.flag[:,:,:])
    #ncflagVeg[i_time,:,:,:] = for_display_in_netcdf(Firescene.flag_veg[:,:,:])
    #ncTveg[i_time,:,:,:]    = for_display_in_netcdf(Firescene.Temp_veg[:,:,:])

    ncfile.close()
   
    #and copy a version without hdf for paraview
    filename_out_2 = os.path.join(outputDir,"firescene_"+name_simu+"_nohdf.nc")
    subprocess.call(["nccopy", "-k", "1", filename_out, filename_out_2 ])
    
    return 0


######################################################
def add_diag_2_fireScene2D(foreFire,ground,max_bckgrd_H):
    
    out1D = np.zeros(len(foreFire),dtype=np.dtype([('x',float),('y',float),('z',float),\
                                                     ('u',float),('v',float),('w',float),('vmod',float),('normal_x',float),('normal_y',float),('fd',float),('fi',float)]))   
    out1D = out1D.view(np.recarray)
    out1D.x = foreFire.x
    out1D.y = foreFire.y
    out1D.z = foreFire.z
    out1D.u = foreFire.u
    out1D.v = foreFire.v
    out1D.w = foreFire.w
    out1D.vmod = foreFire.vmod
    out1D.normal_x = foreFire.normal_x
    out1D.normal_y = foreFire.normal_y
    
    dx_sample = .5*(ground.xc[1,1] - ground.xc[0,0] )
    dx = ground.xc[1,0] - ground.xc[0,0]
    dy = ground.yc[0,1] - ground.yc[0,0]

    #for 2D map
    out2D = np.zeros(ground.shape,dtype=np.dtype([('xc',float),('yc',float),        \
                                             ('orography',float),('heatFlux',float),\
                                             ('front',float),\
                                             ('flameDepth',float),('fi',float),('fc',float),\
                                             ('ros',float),('normal_x',float),('normal_y',float)]))   
    out2D = out2D.view(np.recarray)
    out2D.xc, out2D.yc = ground.xc, ground.yc
    out2D.orography = ground.orography
    out2D.heatFlux  = ground.heatFlux
    dx_out, dy_out = out2D.xc[1,0]-out2D.xc[0,0], out2D.yc[0,1]-out2D.yc[0,0]

    #loop over the point and compute flameDepth and fi 
    for i_pt, (x,y,normal_x,normal_y) in enumerate(zip(foreFire.x,foreFire.y,foreFire.normal_x,foreFire.normal_y)):
        pt = np.array([x,y])
        normal = np.array([normal_x,normal_y])
        H_trail = []
        dist = []
        pt_along = []
        previous_idx = None
        for i in range(100):
            pt_idx = np.where( (np.abs(ground.xc-pt[0])<=old_div(dx,2)) & (np.abs(ground.yc-pt[1])<=old_div(dy,2)) )
            if len(pt_idx[0])==0: continue 
            
            next_pt = pt - i * dx_sample * normal
            
            next_idx = np.where( (np.abs(ground.xc-next_pt[0])<=old_div(dx,2)) & (np.abs(ground.yc-next_pt[1])<=old_div(dy,2)) )
            if len(next_idx[0])==0: continue

            if len(next_idx[0]) == 0:
                break
            if len(next_idx[0]) >  1:
                next_idx = (np.array([next_idx[0][0]]),np.array([next_idx[1][0]]))
            
            if previous_idx is not None:
                if np.array( [(previous_idx[0][0]-next_idx[0][0])**2, (previous_idx[1][0]-next_idx[1][0])**2 ]).sum() == 0 :
                    continue    
            
            pt_along.append([ground.xc[next_idx][0],ground.yc[next_idx][0]])
            H_trail.append(ground.heatFlux[next_idx][0])
            dist.append(i * dx_sample )

            previous_idx = next_idx

        H_trail = np.array(H_trail)
        dist    = np.array(dist)
        
        if H_trail.shape[0] < 4: 
            out1D.fd[i_pt] = -999
            continue 

        i__ = []
        H_trail_max = 0. #H_trail.max()
        for i_,H in enumerate(H_trail):
            H_trail_max = max([H,H_trail_max])
            i__.append(i_)
            if i_ == 0 :
                continue
            if (H < H_trail[i_-1]) & (H < H_trail[i_-2]) & (H < max_bckgrd_H):
                break

        i_H_max = H_trail[tuple([i__,])].argmax()

        dist_fd_ = 0
        i_fd = 0
        for i_,H in enumerate(H_trail):
            if dist[i_] < dist[i_H_max]:
                continue
            if H < max_bckgrd_H:
                out1D.fd[i_pt] = dist[i_]/2 
                i_fd = i_
                break
        
        if out1D.fd[i_pt] > 100:
            plt.figure()
            plt.plot(dist,H_trail,'-o')
            
            plt.figure()
            plt.imshow(ground.heatFlux.T,origin='lower',interpolation='nearest',extent=(ground.xc.min(),ground.xc.max(),ground.yc.min(),ground.yc.max()))
            [plt.scatter(pt[0],pt[1],c='w') for pt in pt_along]
            plt.scatter(x,y,c='r')
            plt.quiver(x,y,normal_x,normal_y)
            plt.show()
            pdb.set_trace()

        #integrate H_tail over flame depth to get FI
        int_ = 0.
        for i in range(i_fd+1):
            try:
                int_ = int_ + .5*(H_trail[i]+H_trail[i+1]) * (dist[i+1]-dist[i])
            except IndexError:
                plt.imshow(ground.heatFlux.T,origin='lower',extent=(ground.xc.min(),ground.xc.max(),ground.yc.min(),ground.yc.max()))
                [plt.scatter(pt[0],pt[1],c='w') for pt in pt_along]
                plt.show()
                pdb.set_trace()
        out1D.fi[i_pt] = int_

        #with all cooling trail
        #fd_ = 0
        #for i_,H in enumerate(H_trail):
        #    if dist[i_] < dist_max:
        #        continue
        #    if H < max_bckgrd_H:
        #        out.fd[i_pt] = dist[i_]
        #        break
        ##pdb.set_trace()

    #interpolate out1D in out2D
    for i in range(out2D.shape[0]):
        for j in range(out2D.shape[1]):
            idx = np.where( (out1D.x >= out2D.xc[i,j]-old_div(dx_out,2)) & (out1D.x < out2D.xc[i,j]+old_div(dx_out,2)) & \
                            (out1D.y >= out2D.yc[i,j]-old_div(dy_out,2)) & (out1D.y < out2D.yc[i,j]+old_div(dy_out,2))&  \
                            (out1D.fd>0 ) )
            if len(idx[0]) > 0 :
                out2D.front[i,j] = 1
                out2D.flameDepth[i,j] = out1D.fd[idx].mean()
                out2D.fi[i,j] = out1D.fi[idx].sum()
                out2D.ros[i,j] = out1D.vmod[idx].mean()
                out2D.fc[i,j] = old_div(out2D.fi[i,j], (out2D.ros[i,j] * 2.e4))   # FI = H Fc ROS # H: heat of combustuion(=20,000 kJ) ; Fc: fuel load
                out2D.normal_x[i,j] = out1D.normal_x[idx].mean()
                out2D.normal_y[i,j] = out1D.normal_y[idx].mean()

    return out1D, out2D


######################################################################
def extract_fireScene_from_MesoNH(inputConfig, mesonh_filename, forefire_filename, max_bckgrd_H, dxy, Lz, dz, time_all_frame, 
                                  flag_plot=False, flag_returnOnlyAtm=False, diag_grid_input=None, flag_returnOnlyTime=False):

    diag_grid = np.copy(diag_grid_input)
    diag_grid = diag_grid.view(np.recarray)
    
    #load MesoNH Data
    MesoNH_raw, grid_edge, time_frame, ground, flag_whereToApplyShift= read_mesoNH(inputConfig, mesonh_filename, time_all_frame)
    try: 
        if flag_whereToApplyShift == 'fireData_todo':
            #nmls = f90nml.read(os.path.dirname(mesonh_filename)+'/../03_ff/Inputs/ff-param.nam')
            #ronan_param = nmls['FF_RONAN']
            with open(os.path.dirname(mesonh_filename)+'/../03_ff/Inputs/atmosDomainReference2.p', 'rb') as f: 
                param_grids = pickle.load(f, encoding='latin1')
            #diag_grid.grid_e -= param_grids['x'] 
            #diag_grid.grid_n -= param_grids['y']
            time_frame       -= param_grids['time']
            
            #MesoNH_raw.xc -= (diag_grid.grid_e[0,0] + .5*(diag_grid.grid_e[1,1]-diag_grid.grid_e[0,0]))
            #MesoNH_raw.yc -= (diag_grid.grid_n[0,0] + .5*(diag_grid.grid_n[1,1]-diag_grid.grid_n[0,0]))
            
            MesoNH_raw.xc += param_grids['x'] 
            MesoNH_raw.yc += param_grids['y'] 
            grid_edge.x   += param_grids['x']
            grid_edge.y   += param_grids['y']
    except:
        param_grids = None
        pass

    if flag_returnOnlyTime: return time_frame
    
    if flag_returnOnlyAtm: return None, None, MesoNH_raw, time_frame

    FireScene, FireScene2D = interp_mesonh(MesoNH_raw, grid_edge, ground, dxy, Lz, dz, flag_returnOnlyAtm=flag_returnOnlyAtm, diag_grid=diag_grid, param_grids=param_grids)

    if flag_returnOnlyAtm: return None, FireScene, MesoNH_raw,time_frame

    #load ForeFire Data
    foreFire = read_foreFireOutput(forefire_filename)

    #diagnose flame depth, FI, FC, and insert normal and ROS in FireScene2D
    foreFire, FireScene2D  = add_diag_2_fireScene2D(foreFire,FireScene2D,max_bckgrd_H)

    #dump netcdf
    #dump_netcdf('./','fflux',FireScene.xc[:,0,0],FireScene.yc[0,:,0],FireScene.zc[0,0,:], \
    #                          FireScene,time_frame,flag_write='init')

    if flag_plot :
        fig = plt.figure(figsize=(8,8))
        ax = plt.subplot(111)

        tmp = np.ma.masked_where(FireScene2D.heatFlux <= max_bckgrd_H, FireScene2D.heatFlux)
        im = ax.imshow(tmp.T,origin='lower',extent=(FireScene2D.xc.min()-old_div(dxy[0],2),FireScene2D.xc.max()+old_div(dxy[0],2), FireScene2D.yc.min()-old_div(dxy[1],2),FireScene2D.yc.max()+old_div(dxy[1],2)),
                        interpolation='nearest',vmin=0)
        cbar = plt.colorbar(im)
        cbar.set_label('heatFlux (kW/m2)', rotation=270)

        #for i_pt in range(foreFire.shape[0]):
        #    plt.scatter(foreFire.x[i_pt],foreFire.y[i_pt],s=20,color='k')
        #    plt.quiver(foreFire.x[i_pt],foreFire.y[i_pt],foreFire.normal_x[i_pt],foreFire.normal_y[i_pt])
        ax.scatter(foreFire.x,foreFire.y,s=20,color='k')
        ax.quiver(foreFire.x,foreFire.y,foreFire.u,foreFire.v,foreFire.fi)

        fig = plt.figure(figsize=(8,8))
        ax = plt.subplot(111)
        im = ax.imshow(np.ma.masked_where(FireScene2D.flameDepth ==0, FireScene2D.flameDepth ).T,origin='lower',\
                       extent=(FireScene2D.xc.min()-old_div(dxy[0],2),FireScene2D.xc.max()+old_div(dxy[0],2), FireScene2D.yc.min()-old_div(dxy[1],2),FireScene2D.yc.max()+old_div(dxy[1],2)),
                        interpolation='nearest')
        cbar = plt.colorbar(im)
        cbar.set_label('FD (m)', rotation=270)
        
        fig = plt.figure(figsize=(8,8))
        ax = plt.subplot(111)
        im = ax.imshow(np.ma.masked_where(FireScene2D.fc ==0, FireScene2D.fc ).T,origin='lower',\
                       extent=(FireScene2D.xc.min()-old_div(dxy[0],2),FireScene2D.xc.max()+old_div(dxy[0],2), FireScene2D.yc.min()-old_div(dxy[1],2),FireScene2D.yc.max()+old_div(dxy[1],2)),
                        interpolation='nearest')
        cbar = plt.colorbar(im)
        cbar.set_label('FC (kg/m2)', rotation=270)
        #ax.scatter(foreFire.x,foreFire.y,s=20,color='k')

        plt.show()

        #fig.savefig('./MesoNH_ForeFire_Scene.png')
        #plt.close(fig)

    return FireScene2D, FireScene, MesoNH_raw, time_frame


###############################################################
def load_plotmask(inputConfig,gridx,gridy):

    file_name = inputConfig.params_model['input_dir']+inputConfig.params_model['plotmask_file']
    ncfile = Dataset(file_name,'r')
 
    #load size
    nc = ncfile.variables['domain']
    Lx = nc.Lx
    Ly = nc.Ly
    
    #load fuel map
    fuelMask = ncfile.variables['fuel'][:,:,0,0]
    dim = fuelMask.shape

    #grid_fuelMask
    dx = old_div(Lx,dim[0])
    dy = old_div(Ly,dim[1])
    x = np.arange(0,Lx,dx)+old_div(dx,2)
    y = np.arange(0,Ly,dy)+old_div(dy,2)
    gridy_in ,gridx_in = np.meshgrid(y,x)

    idx = np.where((fuelMask == 6) | (fuelMask == 5)) # include fire ignition line
    fuelMask_in = np.zeros(fuelMask.shape)
    fuelMask_in[idx] = 2

    coord_pts = np.dstack((gridx_in.flatten(),gridy_in.flatten()))
    #run  interpolation
    plotMask = interpolate.griddata(coord_pts.reshape(-1,2) , fuelMask_in.flatten(), (gridx, gridy),fill_value=0, method='nearest' )

    #add extra layer ## XX MERDE ## to correct in future
    idx = np.where(plotMask==2)
    imin, imax = idx[0].min(), idx[0].max()
    jmin, jmax = idx[1].min(), idx[1].max()
    plotMask[imin:imax+1,jmax:jmax+3] = 2
    idxj = np.where(plotMask[imin,:]==2)
    plotMask[imin-1,idxj] = 2


    #plt.imshow(plotMask.T,origin='lower'); plt.show()

    return plotMask


#############################################################
def load_arrivalTime(inputConfig,gridx, gridy, plotmask):


    # The source file
    file_name = inputConfig.params_model['input_dir']+inputConfig.params_model['arrivalTime_file']
     
    # Read the source file.
    reader = vtk.vtkStructuredPointsReader()
    reader.SetFileName(file_name)
    reader.ReadAllVectorsOn()
    reader.ReadAllScalarsOn()
    reader.Update() # Needed because of GetScalarRange
    nodes = reader.GetOutput()

    dim = nodes.GetDimensions()
    vec = list(dim)
    vec = [i-1 for i in dim]

    data = VN.vtk_to_numpy(nodes.GetCellData().GetArray('fuel')).reshape([vec[1],vec[0]])

    x = np.zeros(nodes.GetNumberOfPoints())
    y = np.zeros(nodes.GetNumberOfPoints())
    z = np.zeros(nodes.GetNumberOfPoints())
    for i in range(nodes.GetNumberOfPoints()):
            x[i],y[i],z[i] = nodes.GetPoint(i)
    x = np.transpose(x.reshape(dim,order='F'),[1,0,2])
    y = np.transpose(y.reshape(dim,order='F'),[1,0,2])
    z = np.transpose(z.reshape(dim,order='F'),[1,0,2])

    xc = .5*(x[:-1,:-1,0] + x[1:,:-1,0])
    yc = .5*(y[:-1,:-1,0] + y[1:,:-1,0])
    
    coord_pts = np.dstack((xc.flatten(),yc.flatten()))
    #run  interpolation
    arrivalTime = interpolate.griddata(coord_pts.reshape(-1,2) , data.flatten(), (gridx, gridy),fill_value=0, method='nearest' )

    idx = np.where((plotmask==2) & (arrivalTime==0) )
    arrivalTime[idx] = 9.e9

    #plt.imshow(np.ma.masked_where(arrivalTime==0,arrivalTime).T,origin='lower')
    #plt.show()
    #pdb.set_trace()

    return arrivalTime


###############################################################
def interpolate_along_ros_direction(inputConfig, mesonhData_in, mesonh_time, plotmask):
    
    '''
    load all forefire output
    grid ROS, normal_x, normal_y
    use mesoNH output in ff_flow to get Fc at the MesoNH time
    interpolate Fc over all plot (keep cte in between MesoNH time)
    get FI from ROS and Fc
    get Fd rom ROS and the cts residence time
    '''

    Input_dir            = inputConfig.params_model['input_dir']
    Hc = inputConfig.params_cte['heatOfCombustion']
    dx = mesonhData_in.xc[1,0]-mesonhData_in.xc[0,0]
    dy = mesonhData_in.yc[0,1]-mesonhData_in.yc[0,0]

    #load foreFire output
    #####################
    foreFire2D = np.zeros(mesonhData_in.shape,dtype=np.dtype([('arrivalTime',float),('residenceTime',float),('ros',float),    \
                                                              ('normal_x',float),('normal_y',float),  \
                                                              ('fi',float),('fd',float),('fc',float)]))
    foreFire2D[:,:] = -999
    foreFire2D = foreFire2D.view(np.recarray)
    foreFire2D.arrivalTime = mesonhData_in.arrivalTime
    foreFire2D.residenceTime = mesonhData_in.residenceTime

    forefire_filenames = glob.glob(Input_dir + inputConfig.params_model['dir_ForeFire_ff'] + 'outputPoints*vtu')

    print('grid vtu file to ff_flow domain')
    time_foreFire = []
    for forefire_filename in sorted(forefire_filenames):
        time = float(os.path.basename(forefire_filename).split('.')[0].split('Points')[1])
        time_foreFire.append(time)
        foreFire = read_foreFireOutput(forefire_filename)
        print(os.path.basename(forefire_filename) , time, end='\r')
        #interpolate out1D in out2D
        for i in range(foreFire.shape[0]):
            idx = np.where( (foreFire.x[i] >= mesonhData_in.xc-old_div(dx,2)) & (foreFire.x[i] < mesonhData_in.xc+old_div(dx,2)) & \
                            (foreFire.y[i] >= mesonhData_in.yc-old_div(dy,2)) & (foreFire.y[i] < mesonhData_in.yc+old_div(dy,2))   )
            if len(idx[0]) ==1 :
                #foreFire2D.arrivalTime[idx] = time
                foreFire2D.ros[idx] = foreFire.vmod[i]
                foreFire2D.normal_x[idx] = foreFire.normal_x[i]
                foreFire2D.normal_y[idx] = foreFire.normal_y[i]
            else:
                break
                #pdb.set_trace()
    print('done                                       ')
    #interpolate ROS, arrivalTime, normal_x, normal_y on grid
    #########################################################
    #for field in ['arrivalTime', 'residenceTime', 'ros', 'normal_x', 'normal_y']:
    idx = np.where( (foreFire2D.arrivalTime <= time_foreFire[-1]) & (foreFire2D.arrivalTime >= time_foreFire[0]) & (foreFire2D.ros != -999))
    coord_pts = np.vstack((mesonhData_in.xc[idx], mesonhData_in.yc[idx])).T
    for field in ['ros', 'normal_x', 'normal_y']:

        foreFire2D[field] = interpolate.griddata(coord_pts , foreFire2D[field][idx], (mesonhData_in.xc, mesonhData_in.yc), \
                                                 fill_value=0, method='linear'                                            )
        if field == 'arrivalTime':
            idx_out = np.where(plotmask != 2)
            val_out = -999
        else:
            idx_out = np.where( (foreFire2D.arrivalTime >= time_foreFire[-1]) | (foreFire2D.arrivalTime <= time_foreFire[0]) )
            val_out = 0
        foreFire2D[field][idx_out] = val_out


    #get Fc and Fd from Mesonh ouptut
    ##########################
    for time_mesonh in mesonh_time.seconds:
        idx = np.where(mesonhData_in.time == time_mesonh)
        foreFire2D.fc[idx] = old_div(mesonhData_in.fi[idx],(mesonhData_in.ros[idx]*Hc)) 
        foreFire2D.fd[idx] = mesonhData_in.flameDepth[idx]
    #grid it 
    idx = np.where(mesonhData_in.time > 0)
    coord_pts = np.vstack((mesonhData_in.xc[idx], mesonhData_in.yc[idx])).T
    foreFire2D.fc = interpolate.griddata(coord_pts , foreFire2D.fc[idx] , (mesonhData_in.xc, mesonhData_in.yc), \
                                             fill_value=0, method='nearest'                                            )
    foreFire2D.fd = interpolate.griddata(coord_pts , foreFire2D.fd[idx] , (mesonhData_in.xc, mesonhData_in.yc), \
                                             fill_value=0, method='nearest'                                            )

    idx_out = np.where( (foreFire2D.arrivalTime >= time_foreFire[-1]) | (foreFire2D.arrivalTime <= time_foreFire[0]) )
    foreFire2D.fc[idx_out] =0.
    foreFire2D.fd[idx_out] =0.

    #cap fc with the fuel load
    idx = np.where(foreFire2D.fc > inputConfig.params_veg['fuelLoad'])
    foreFire2D.fc[idx] = inputConfig.params_veg['fuelLoad']
    
    #derive fi for all grid
    ########################
    idx = np.where(plotmask == 2)
    foreFire2D.fi[idx] =  foreFire2D.ros[idx] * foreFire2D.fc[idx] * Hc

    #plot
    #plt.imshow(foreFire2D.fi.T,origin='lower')
    #plt.colorbar()
    #
    #plt.figure()
    #plt.imshow(np.ma.masked_where(mesonhData_in.fi==0,mesonhData_in.fi ).T,origin='lower')
    #plt.colorbar()
    #
    #plt.figure()
    #plt.imshow(np.ma.masked_where(foreFire2D.fd <= 0,foreFire2D.fd ).T,origin='lower')
    #plt.colorbar()
    #plt.show()
    #pdb.set_trace()
    
    ff_flow = np.zeros(foreFire2D.shape,dtype=np.dtype([('ros',float),('normal_x',float),('normal_y',float),('flameDepth',float),
                                                        ('fi',float), ('arrivalTime',float), ('residenceTime',float)])) 
    ff_flow = ff_flow.view(np.recarray)
    ff_flow.fi         = foreFire2D.fi
    ff_flow.flameDepth = foreFire2D.fd
    ff_flow.ros        = foreFire2D.ros
    ff_flow.normal_x   = foreFire2D.normal_x
    ff_flow.normal_y   = foreFire2D.normal_y
    ff_flow.arrivalTime   = foreFire2D.arrivalTime
    ff_flow.residenceTime   = foreFire2D.residenceTime

    return ff_flow 
    

###############################################################
def process_modelOutput(inputConfig, flag_plot=False, flag_returnOnlyAtm=False, diag_grid=None):

    #try: 
    #    Input_dir            = inputConfig.params_model['root'] + inputConfig.params_model['input_dir']
    #    Output_dir           = inputConfig.params_model['root'] + inputConfig.params_model['output_dir'] + 'FromModels/'
    #    dxy =  inputConfig.params_model['dxy']
    #except: 
    Input_dir            =  inputConfig.params_2DFS['root'] + 'Postproc/' + inputConfig.params_2DFS['dir_postproc'] + '/'
    Output_dir           =  Input_dir + 'FromModels/'
    dxy                  =  inputConfig.params_model['dxy']

    #only used if flag_returnOnlyAtm==False
    Lz   =  inputConfig.params_3DFS['Lz']
    dz   =  inputConfig.params_3DFS['dz']

    mesonh_dir      = inputConfig.params_model['mesoNH_dir'] 
    
    max_bckgrd_H = inputConfig.params_model['max_bckgrd_H']

    ensure_dir(Output_dir)
    #load time frame form MesoNH output
    try: 
        time_all_frame = read_mesoNH_time(Input_dir + mesonh_dir + inputConfig.params_model['mesoNH_time'])
    except: 
        time_all_frame = read_mesoNH_time(Input_dir + mesonh_dir)

    #LIMIT TIME for FIREFLUX
    #idx=np.where(time_all_frame.seconds<46000)
    #time_all_frame = time_all_frame[idx]

    #time series, for now this is just to save time, as we canot estimate FRP and fire size from Model
    item = (-999.,0.,0., 'mm', 'mm')    
    timeSeries = np.array([item]*time_all_frame.shape[0],dtype=np.dtype([('time',float),('frp',float),('area',float),('filename','U200'),('filenameRaw','U200')]))
    timeSeries = timeSeries.view(np.recarray)
   
    #process all mesoNH frame to output 2D fireScene
    print('process MesoNH output: ')
    for i_time, [mesonh_filename_,time] in enumerate(zip(time_all_frame.filename,time_all_frame.seconds)):

        mesonh_filename = Input_dir + mesonh_dir + mesonh_filename_
        
        forefire_filename = None if flag_returnOnlyAtm else Input_dir + inputConfig.params_model['dir_ForeFire_ff'] + 'outputPoints{:05d}.vtu'.format(int(round(time,0)))

        time_fireScene = \
                     extract_fireScene_from_MesoNH(inputConfig,mesonh_filename,forefire_filename,max_bckgrd_H,dxy,Lz,dz,time_all_frame,
                                                   flag_plot=flag_plot,flag_returnOnlyAtm=flag_returnOnlyAtm, diag_grid_input=diag_grid, flag_returnOnlyTime=True)

        if (flag_returnOnlyAtm) & (time_fireScene<-1.e-6): 
            print('  t = {:6.3f} s  no saving'.format(time_fireScene))
            continue
        else: 
            print('  t = {:6.3f} s'.format(time_fireScene))
        
        FireScene2D, FireScene_Above, FireScene_Above_Raw, time_fireScene = \
                     extract_fireScene_from_MesoNH(inputConfig,mesonh_filename,forefire_filename,max_bckgrd_H,dxy,Lz,dz,time_all_frame,
                                                   flag_plot=flag_plot,flag_returnOnlyAtm=flag_returnOnlyAtm, diag_grid_input=diag_grid)
        
        timeSeries.time[i_time] = time_fireScene
        
       
        atmScene_name2 = 'atmSceneRaw_' + inputConfig.params_2DFS['fire_name'] + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_fireScene,2))*np.array([100,1]),dtype=np.int)[::-1]).replace('.npy','')
        #np.save(Output_dir + atmScene_name2, np.array([time_fireScene,FireScene_Above_Raw],dtype=object)  )
        myPickle.compress( Output_dir + atmScene_name2, [time_fireScene,FireScene_Above_Raw] )
        
        timeSeries.filename[i_time] = None
        timeSeries.filenameRaw[i_time] = atmScene_name2

        if flag_returnOnlyAtm: continue
        
        #save scene
        if FireScene2D is not None: 
            np.save(Output_dir +'fireScene_' + inputConfig.params_2DFS['fire_name']                                                                  \
                               + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_fireScene,2))*np.array([100,1]),dtype=np.int)[::-1] ),\
                               np.array([time_fireScene,FireScene2D], dtype=object)                                                                  )
        
        atmScene_name = 'atmScene_' + inputConfig.params_2DFS['fire_name'] + '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time_fireScene,2))*np.array([100,1]),dtype=np.int)[::-1]).replace('.npy','')
        #np.save(Output_dir + atmScene_name, np.array([time_fireScene,FireScene_Above],dtype=object)  )
        myPickle.compress(Output_dir + atmScene_name, [time_fireScene,FireScene_Above] )
        
        timeSeries.filename[i_time] = atmScene_name

        #fill ff_flow
        if i_time == 0: 
            #as in MIR postprocessing, array ff_flow gather ROS, FI and FD at all time step.
            ff_flow_here = np.zeros(FireScene2D.shape,dtype=np.dtype([('ros',float),('normal_x',float),('normal_y',float),\
                                                                      ('flameDepth',float),('fi',float),                  \
                                                                      ('time',float),('xc',float),('yc',float),('arrivalTime',float),('residenceTime',float)])) 
            ff_flow_here = ff_flow_here.view(np.recarray)
            ff_flow_here.xc = FireScene2D.xc
            ff_flow_here.yc = FireScene2D.yc

        idx = np.where(FireScene2D.front == 1)
        ff_flow_here.ros[idx] =  FireScene2D.ros[idx]
        ff_flow_here.normal_x[idx] =  FireScene2D.normal_x[idx]
        ff_flow_here.normal_y[idx] =  FireScene2D.normal_y[idx]
        ff_flow_here.flameDepth[idx] =  FireScene2D.flameDepth[idx]
        ff_flow_here.fi[idx] =  FireScene2D.fi[idx]
        ff_flow_here.time[idx] =  time
   
    #save time series
    np.save(Output_dir+'timeSeries',timeSeries[np.where(timeSeries.time>=-1.e-6)])
    
    if flag_returnOnlyAtm: return Output_dir

    #load plot mask 
    plotmask = load_plotmask(inputConfig,ff_flow_here.xc,ff_flow_here.yc)

    #plt.imshow(plotmask.T,origin='lower',interpolation='nearest')
    #plt.imshow(np.ma.masked_where(FireScene2D.front==0,FireScene2D.front).T,origin='lower',cmap=cm.Greys,interpolation='nearest')
    #plt.show()
    #pdb.set_trace()

    #load arrivalTime
    arrivalTime = load_arrivalTime(inputConfig,ff_flow_here.xc,ff_flow_here.yc,plotmask)
    ff_flow_here.arrivalTime = arrivalTime
    idx = np.where(plotmask != 2)
    ff_flow_here.arrivalTime[idx] = -999.
    
    ff_flow_here.residenceTime  = np.zeros(ff_flow_here.shape) - 999.
    idx = np.where(plotmask == 2)
    ff_flow_here.residenceTime[idx] = inputConfig.params_model['residenceTime']

    #and output array similat to diag_res_cte with the mesh, plotmask, arrival time and residence time
    dx,dy = inputConfig.params_model['dxy']
    diag_res_cte  = np.zeros(ff_flow_here.shape, \
                             dtype=np.dtype([('grid_e',float),('grid_n',float),('plotMask',float),('arrivalTime',float),('residenceTime',float)]))
    diag_res_cte = diag_res_cte.view(np.recarray) 
    diag_res_cte.grid_e = ff_flow_here.xc-old_div(dx,2)
    diag_res_cte.grid_n = ff_flow_here.yc-old_div(dy,2)
    diag_res_cte.plotMask       = plotmask 
    diag_res_cte.arrivalTime    = arrivalTime
    diag_res_cte.residenceTime  = np.zeros(ff_flow_here.shape)
    
    idx = np.where(diag_res_cte.plotMask == 2)
    diag_res_cte.residenceTime[idx] = inputConfig.params_model['residenceTime']

    np.save(Output_dir+inputConfig.params_2DFS['fire_name']+'_workArray_diag_res_cte',diag_res_cte)
 
    #finally interpolate ff_flow and save it
    ff_flow = interpolate_along_ros_direction(inputConfig, ff_flow_here, time_all_frame,plotmask)
    np.save(Output_dir+'ff_flow', ff_flow)

    #check
    if False:
        for i_time, time in enumerate(time_all_frame):

            time_fireScene,FireScene2D = np.load(Output_dir +'fireScene_' + inputConfig.params_2DFS['fire_name'] + \
                                                             '_t_{:04d}_{:02d}.npy'.format( *np.array(math.modf(round(time,2))*np.array([100,1]),dtype=np.int)[::-1] ) )

            plt.imshow(np.ma.masked_where((diag_res_cte.arrivalTime <= 0)|(diag_res_cte.arrivalTime >= .9*9.e9),diag_res_cte.arrivalTime).T,origin='lower')
            plt.imshow(np.ma.masked_where(FireScene2D.front==0,FireScene2D.front).T,origin='lower',cmap=cm.Greys_r)
            plt.show()
            pdb.set_trace()

    return Output_dir


######################################################################
if __name__ == "__main__":
######################################################################
    
    FireName = 'fireFlux' 
    inputConfig = importlib.machinery.SourceFileLoader('input_params_'+FireName,os.getcwd()+'/input_params_'+FireName+'.py').load_module()

    dir_fireScene2d = process_modelOutput(inputConfig, flag_plot=False)

