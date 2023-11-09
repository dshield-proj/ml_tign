from utils.saveload import load
from utils.general import load_sys_cfg
from ml.svm import SVM

import matplotlib.pyplot as plt
import matplotlib.colors as colors
import os.path as osp
import numpy as np
import json
import sys
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

if len(sys.argv) != 2:
    logging.error('plot_svm - usage: {} sim_id'.format(sys.argv[0]))
    sys.exit(1)
sim_id = sys.argv[1]
sys_cfg = load_sys_cfg()
sim_path = osp.join(sys_cfg['workspace_path'], sim_id)
if not osp.exists(sim_path):
    logging.error('plot_svm - sim_id {} not found'.format(sim_id))
    sys.exit(1)

job_path = osp.join(sim_path, 'job.json')
data_path = osp.join(sim_path, 'ml_data')
other_path = osp.join(sim_path, 'other_data')
svm_path = osp.join(sim_path, 'svm_model')
tig_path = osp.join(sim_path, 'tign_g')

js = json.load(open(job_path))
bbox = js['bbox']

if osp.exists(data_path):
    X, y, c, _ = load(data_path)
else:
    logging.error('plot_svm - not a valid ml data path {}'.format(data_path))
    sys.exit(1)
if osp.exists(other_path):
    X_, y_, c_, _ = load(other_path)
    X = np.concatenate((X_, X))
    y = np.concatenate((y_, y))
    c = np.concatenate((c_, c))
if osp.exists(svm_path):
    svm = SVM.load_model(svm_path)    
else:
    logging.error('plot_svm - not a valid svm path {}'.format(svm_path))
    sys.exit(1)
if osp.exists(tig_path):
    F = load(tig_path)
else:
    logging.error('plot_svm - not a valid tign path {}'.format(tig_path))
    sys.exit(1)
    
Fx, Fy, Fz = np.array(F[0]), np.array(F[1]), np.array(F[2])
col = [(0, .5, 0), (.5, 0, 0)]
cm_GR = colors.LinearSegmentedColormap.from_list('GrRd', col, N=2)

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
fig.suptitle("Plotting the SVM 3D graph function")

# plotting original data
if 'sample_indices' in svm.__dict__:
    ax.scatter(
        X[svm.sample_indices, 0], X[svm.sample_indices, 1], 
        X[svm.sample_indices, 2], c=y[svm.sample_indices], 
        cmap=cm_GR, s=1., alpha=.5, vmin=y.min(), vmax=y.max()
    )
else:
    ax.scatter(
        X[:,0], X[:,1], X[:,2], c=y, cmap=cm_GR, s=1., 
        alpha=.5, vmin=y.min(), vmax=y.max()
    )
    
# plotting fire arrival time
#ax.plot_wireframe(Fx, Fy, Fz, color='orange', alpha=.5)
ax.plot_surface(Fx, Fy, Fz, color='orange', alpha=.5)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_zlabel("Time (days)")
plt.show()

fig,ax = plt.subplots()
plt.contour(Fx, Fy, Fz, 100, cmap='jet', vmax=Fz[Fz != Fz.max()].max())
ax.scatter(X[y==1., 0], X[y==1., 1], c='r', s=c[y==1]/20.)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
plt.xlim([bbox[0], bbox[1]])
plt.ylim([bbox[2], bbox[3]])
cbar = plt.colorbar()
cbar.set_label("Fire Arrival Time (days)")
plt.show()

fig,ax = plt.subplots()
Fz[Fz == Fz.max()] = np.nan
plt.pcolormesh(Fx, Fy, Fz, cmap='jet')
ax.scatter(X[y==1., 0], X[y==1., 1], c='r', s=c[y==1]/20.)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
plt.xlim([bbox[0], bbox[1]])
plt.ylim([bbox[2], bbox[3]])
cbar = plt.colorbar()
cbar.set_label("Fire Arrival Time (days)")
plt.show()