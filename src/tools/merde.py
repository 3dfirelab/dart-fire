import matplotlib.path as mpath
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import math
import shapely
from shapely.geometry import Point
from pprint import pprint
from shapely.geometry import Polygon
from descartes.patch import PolygonPatch

COLOR = {
    True:  '#6699cc',
    False: '#ff3333'
    }

#a = Point(1, 1).buffer(1.5)
#b = Point(2, 1).buffer(1.5)
#a.symmetric_difference(b)
def v_color(ob):
    return COLOR[ob.is_valid]


ax = plt.subplot(111)

ext = [(0,0),(0,1),(1,1),(1,0),(0,0)]
ext1 = [(-.1,-.1),(.1,-.1),(.1,.1),(-.1,.1),(-.1,-.1)]

polygon = Polygon(ext)
a = Polygon(ext1)


patch = PolygonPatch( polygon.intersection(a), facecolor=v_color(polygon), edgecolor=v_color(polygon), alpha=0.5, zorder=2)
ax.add_patch(patch)


print polygon.intersection(a).area, math.pi/4

plt.show()
