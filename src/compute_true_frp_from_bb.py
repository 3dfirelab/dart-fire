from __future__ import print_function
from builtins import range
import numpy as np
import asciitable
import glob 
from xml.dom import minidom


'''
sum up radiative budget of the box set up arounf the domain simiulation to estimate the true FRP
'''

root_dart_simulation = '/home/paugam/DART553/user_data/simulations/'
root_dart_tools      = '/home/paugam/DART553/tools/linux/'


run_name = 'test_-02_00_s_sens_box'

dir_in  =  root_dart_simulation + run_name + '/input/'
dir_out =  root_dart_simulation + run_name + '/output/'


xmldoc = minidom.parse(dir_in+'phase.xml')
bands = xmldoc.getElementsByTagName('SpectralIntervalsProperties')
nbre_band = len(bands)
bands_center=[]; bands_width = []
for i_band, band in enumerate(bands):
    bands_center.append(float(band.attributes['meanLambda'].value))
    bands_width.append(float(band.attributes['deltaLambda'].value))

#load triangle ID, the box is set with ID 103
triangle_file_info = dir_out + 'triangles.txt'
reader = asciitable.NoHeader()
reader.data.splitter.delimiter = ' '
reader.data.splitter.process_line = None
data = reader.read(triangle_file_info)
triangle_ID=np.array(data['col18'])
idx_triangle_box = np.where(triangle_ID == 103)[0]

nbre_band = len(glob.glob(dir_out+'BAND*'))

#for every band of the box simulation, load the radiative budget for the box
exitance = 0
for i_band in range(nbre_band):
    band = 'BAND{:d}/'.format(i_band)
    rb_file = dir_out + band + 'RADIATIVE_BUDGET/ITERX/RadiativeBudgetFigures'
    reader = asciitable.NoHeader()
    reader.data.splitter.delimiter = '\t'
    reader.data.splitter.process_line = None
    reader.data.start_line = 1
    data = reader.read(rb_file)
    intecept_energy = np.array(data['col1'])
    surface_area    = np.array(data['col4'])

    for idx in idx_triangle_box:
        exitance += intecept_energy[idx] * bands_width[i_band] * surface_area[idx]

print('DART     ',  exitance * 1.e-6) # kW

boltzmann_constant = 5.67e-8
print('expected ',  1.e-6*boltzmann_constant * 750**4 * 100)

