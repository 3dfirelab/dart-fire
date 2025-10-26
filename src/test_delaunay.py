from __future__ import print_function
from builtins import zip
from builtins import range
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.tri as mtri
from scipy.spatial import Delaunay
import sys

from matplotlib.path import Path
import matplotlib.patches as patches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.ion()
fig = plt.figure(1)
ax = fig.add_subplot(1, 1, 1, projection='3d')

# u, v are parameterisation variables
u = np.array([0.,0.,0.5,1.,1.,1.,1.5,2.,2.]) 
v = np.array([0.,1.,0.5,0.,1.,1.,0.5,0.,1.]) 

x = u
y = v
z = np.array([0.,0.,1.,0.,0.,0.,1.,0.,0.])

points = np.array([u[:],v[:],z[:]]).T
ax.scatter(points[:,0],points[:,1],zs=points[:,2])
# Triangulate parameter space to determine the triangles
#tri = mtri.Triangulation(u, v)
#tri = Delaunay(points)
triang = mtri.Triangulation(u, v)

print('polyhedron(faces = [')
#for vert in tri.triangles:
for vert in triang.triangles:
    print('[%d,%d,%d],' % (vert[0],vert[1],vert[2]), end=' ')
print('], points = [')
for i in range(x.shape[0]):
    print('[%f,%f,%f],' % (x[i], y[i], z[i]), end=' ')
print(']);')


#fig = plt.figure()

# The triangles in parameter space determine which x, y, z points are
# connected by an edge
#ax.plot_trisurf(x, y, z, triangles=tri.triangles, cmap=plt.cm.Spectral)
ax.plot_trisurf(triang, z )



sys.exit()



colors = ['r','g','b','k','r','g','b','k']

verts = []
for simplex in tri.simplices:
    verts.append([list(zip( tri.points[simplex[1:]][:,0],tri.points[simplex[1:]][:,1],tri.points[simplex[1:]][:,2]))])
    verts.append([list(zip( tri.points[simplex[:-1]][:,0],tri.points[simplex[:-1]][:,1],tri.points[simplex[:-1]][:,2]))])

#for vert,color in zip(verts,colors):
#    ax.add_collection3d(Poly3DCollection(vert,facecolors=color))


plt.show()
