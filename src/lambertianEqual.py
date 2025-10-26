import numpy as np 
import matplotlib.pyplot as plt
import warnings
#warnings.filterwarnings("error")
import pdb 


def plan2Sphere(xx,yy):
    xx2r = np.round(xx**2,6)
    yy2r = np.round(yy**2,6)
    return np.sqrt(1 - np.round((xx2r+yy2r)/4,6)) * xx, np.sqrt(1 - np.round((xx2r+yy2r)/4,6)) * yy, -1 + (xx**2+yy**2)/2

def sphere2Plan(x,y,z):
    return np.sqrt(2/(1-z))*x, np.sqrt(2/(1-z))*y

def pixelViewAngleFromFisheye(nx):
    L = np.sqrt(2)
    dx = L/nx
    xxx = np.linspace(-1*L+dx/2,L-dx/2,nx)

    yy,xx = np.meshgrid(xxx,xxx)
    dx = xx[1,1]-xx[0,0]
    dy = yy[1,1]-yy[0,0]

    pxCoord = np.dstack((xx,yy))
    center = [xx[int(nx/2),int(nx/2)], yy[int(nx/2),int(nx/2)]]
    pixelmask = np.where( np.linalg.norm(pxCoord-center, axis=2)<=L, 1, 0)

    #plt.imshow(pixelmask.T, origin='lower'); plt.show()
   
    cosViewAngle = np.zeros(pixelmask.shape) 
    x = []; y = []; z= []
    for iii, [xxx,yyy] in enumerate(zip(xx.flatten(), yy.flatten())):
        idxpx = np.unravel_index(iii, xx.shape) #np.where( (np.abs(xx-xxx)<dx/2) & (np.abs(yy-yyy)<dx/2) )
        if pixelmask[ idxpx ] == 0: continue
        i,j,k = plan2Sphere(xxx,yyy)
        x.append(i)
        y.append(j)
        z.append(k)

        cosViewAngle[ idxpx ] = -1.* z[-1] / np.sqrt(x[-1]**2+y[-1]**2+z[-1]**2)

    #ax = plt.subplot(111, projection='3d')
    #ax.scatter(x,y,z)
    #plt.show()
    
    return cosViewAngle


##############################
if __name__ == '__main__':
##############################

    nx = 1001
    costheta = pixelViewAngleFromFisheye(nx)

    plt.imshow( costheta.T, origin='lower')
    plt.show()


