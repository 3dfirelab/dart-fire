import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# Create some dummy data
rvs = np.append(stats.norm.rvs(loc=2,scale=1,size=(10000,1)),
                stats.norm.rvs(loc=2,scale=1,size=(10000,1)),
                axis=1)

kde = stats.kde.gaussian_kde(rvs.T)

# Regular grid to evaluate kde upon
x_flat = np.r_[rvs[:,0].min():rvs[:,0].max():128j]
y_flat = np.r_[rvs[:,1].min():rvs[:,1].max():128j]
x,y = np.meshgrid(x_flat,y_flat)
dx, dy = x_flat[1]- x_flat[0], y_flat[1]- y_flat[0]
grid_coords = np.append(x.reshape(-1,1),y.reshape(-1,1),axis=1)

z = kde(grid_coords.T)
z = z.reshape(128,128)

plt.imshow(z,extent=(x_flat.min(),x_flat.max()+dx,y_flat.min(),y_flat.max()+dy))
plt.scatter(rvs[:,0],rvs[:,1],c='k',s=1)
plt.show()
