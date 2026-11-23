"""XYZ-only view reconstruction and sensor evidence. Only the saved public XY and static Z enter the grid."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

J = Path(__file__).resolve().parent
sys.path.insert(0,str(J.parent/"panda-depth-pilot-R30"))
from measure import world, table_cells, metric, CAMS

def grid(points):
    # 16 x 16 fixed metric cells. Use every point, including the unoccluded table.
    ix = np.clip(np.floor((points[:,:2]+120)/15).astype(int),0,15)
    cell = ix[:,0]*16+ix[:,1]
    order = cell.argsort()
    cells, start, counts = np.unique(cell[order],return_index=True,return_counts=True)
    z = points[order,2]
    out = np.zeros((5,256),np.float32)
    for c, i, n in zip(cells,start,counts):
        heights = z[i:i+n]
        out[:,c] = [np.log1p(n), heights.min(), np.median(heights), heights.mean(), heights.max()]
    return out.reshape(5,16,16)

def extract(sensor_file,empty_file,goal,z0):
    center = np.r_[np.asarray(goal)*1000,z0]
    clouds, sizes, cells = [], {}, {}
    with np.load(sensor_file) as actual,np.load(empty_file) as empty:
        for cam in CAMS:
            points = world(actual,cam)-center
            valid = actual[cam+"_valid"] & (np.abs(points[:,:,:2]).max(2)<=120) & (points[:,:,2]>=-20) & (points[:,:,2]<=180)
            cloud = points[valid].astype(np.float32)
            clouds.append(cloud)
            sizes[cam] = len(cloud)
            # Independent audit only. The empty render is never used to select input points.
            assert np.array_equal(actual[cam+"_E"],empty[cam+"_E"]) and np.array_equal(actual[cam+"_K"],empty[cam+"_K"])
            surface = empty[cam+"_valid"] & valid & (np.abs(actual[cam+"_depth"]-empty[cam+"_depth"])<=.05)
            cells[cam] = table_cells(points[surface])
    overlaps={}
    for a,b in combinations(CAMS,2):
        overlap = cells[a].keys() & cells[b].keys()
        overlaps[a+"+"+b] = [float(abs(cells[a][k]-cells[b][k])) for k in sorted(overlap)]
    points = np.concatenate(clouds)
    assert len(points) and np.isfinite(points).all()
    return grid(points),sizes,overlaps
