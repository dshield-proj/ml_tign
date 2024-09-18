from utils.saveload import load, save
from utils.times import str_to_dt
from utils.general import process_arguments, load_sys_cfg, sat2ml, load_json
from ml.integrate_svm import integrate_svm
from ml.svm import SVM

import numpy as np
import os.path as osp
import time
import sys
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

if len(sys.argv) != 2:
    logging.error('run_svm - usage: {} sim_id'.format(sys.argv[0]))
    sys.exit(1)
sim_id = sys.argv[1]
sys_cfg = load_sys_cfg()
sim_path = osp.join(sys_cfg['workspace_path'], sim_id)
if not osp.exists(sim_path):
    logging.error('run_svm - sim_id {} not found'.format(sim_id))
    sys.exit(1)
job_file = osp.join(sim_path, 'job.json')
js = process_arguments(sys_cfg, job_file)

# define necessary SVM parameters
integrate_path = js.get('integrate_path', '')  # path to wrfinput_d03 file to integrate the information
min_conf = js.get('min_conf', 70)              # minimum confidence of satellite data
min_grid_size = js.get('min_grid_size', 500)   # minimum horizontal grid size
dt_minutes = js.get('dt_minutes', 60)          # temporal resolution in minutes
under = js.get('under', True)                  # run under-sampling of observations to delete ground detections
C = js.get('C', None)                          # maximum penalization term (hyperparameter RBF)
gamma = js.get('gamma', None)                  # gamma from gaussian term (hyperparameter RBF)
influ_km = js.get('influ_km', 2)               # horizontal influence in kilometers to estimate hyperparameter gamma
influ_days = js.get('influ_days', 1)           # temporal influence in days to scale temporal dimension
freq_ros = js.get('freq_ros', 0.1)             # typical ROS quantity to compute influence in days from horizontal influence in kilometers (used if influ_days = None)
search = js.get('search', False)               # CV grid search to tune hyperparameters
min_time = js.get('min_time', 60)              # minimum time in fire arrival time in seconds
logging.info('run_svm - SVM parameters: {}'.format({
    'integrate_path': integrate_path,
    'min_conf': min_conf,
    'min_grid_size': min_grid_size,
    'dt_minutes': dt_minutes,
    'under': under,
    'C': C,
    'gamma': gamma,
    'influ_km': influ_km,
    'influ_days': influ_days,
    'freq_ros': freq_ros,
    'search': search,
    'min_time': min_time
}))

# define paths to simulation
job_path = osp.join(sim_path, 'job.json')
sat_path = osp.join(sim_path, 'satdata')
data_path = osp.join(sim_path, 'ml_data')
other_path = osp.join(sim_path, 'other_data')
svm_path = osp.join(sim_path, 'svm_model')
tig_path = osp.join(sim_path, 'tign_g')

if osp.exists(data_path):
    # read existing SVM data file
    X,y,c,_ = load(data_path)
else:
    if osp.exists(sat_path):
        # process satellite information
        logging.info('run_svm - reading satellite data')
        js = load_json(job_path)
        from_utc = str_to_dt(js['start_utc'])
        data = load(sat_path)
        ml_data = sat2ml(data, from_utc)
        if ml_data is None:
            logging.error('run_svm - no satellite data found')
            sys.exit(1)
        X, y, c = ml_data
        save((X, y, c, from_utc), data_path)
        del data
    else:
        logging.error('run_svm - not sufficient data to run SVM, re-run simulation')
        sys.exit(1)

if osp.exists(other_path):
    # read existing SVM data file
    X_, y_, c_, _ = load(other_path)
    X = np.concatenate((X_, X))
    y = np.concatenate((y_, y))
    c = np.concatenate((c_, c))

if osp.exists(svm_path):
    # load SVM model
    logging.info('run_svm - existent SVM model trained, loading...')
    svm = SVM.load_model(svm_path)    
else:
    # remove satellite data with less than minimum confidence level
    X = X[c > min_conf]
    y = y[c > min_conf]
    c = c[c > min_conf]
    # scale confidence between 0 and 1 giving more weight to higher confidence levels
    c = c**3 / 1e6
    # define SVM model
    svm = SVM()
    if C is not None:
        # set C parameter
        svm.C = C
    if gamma is not None:
        # set gamma parameter
        svm.gamma = gamma
    # set influence in kilometers and days
    svm.influ_km = influ_km
    svm.influ_days = influ_days
    svm.under = under
    # fit SVM model
    t1 = time.time()
    if search:
        svm.grid_cv(X, y, c)
    else:
        svm.fit(X, y, c)
    t2 = time.time()
    logging.info('run_svm - training SVM elapsed time {}s'.format(t2-t1))
    # save SVM model
    svm.save_model(svm_path)

if osp.exists(tig_path):
    logging.info('run_svm - existent TIGN_G estimated, loading...')
    # load fire arrival time
    F = load(tig_path)
else:
    # compute approximation of horizontal grid size
    xd = X[:,0].max(axis=0) - X[:,0].min(axis=0)
    yd = X[:,1].max(axis=0) - X[:,1].min(axis=0)
    # if dimension x is larger than y, y will be set to minimum size and x will be scaled
    # otherwise, the opposite
    if xd >= yd:
        ny = min_grid_size
        nx = np.floor(ny*xd/yd).astype(int)
    else:
        nx = min_grid_size
        ny = np.floor(nx*yd/xd).astype(int)
    # define initial and final times of the data
    ti = np.floor(X[:,2].min(axis=0)).astype(int)
    tf = np.floor(X[:,2].max(axis=0)).astype(int)
    # define temporal dimension size
    nt = max(10, np.floor((tf-ti)*24*60/dt_minutes).astype(int))
    # calculate fire arrival time
    t1 = time.time()
    F = svm.estimate_tign_g((nx,ny,nt))
    t2 = time.time()
    logging.info('run_svm - evaluate fire arrival time elapsed time {}s'.format(t2-t1))
    save(F,tig_path)

if integrate_path is not None and osp.exists(integrate_path):
    integrate_svm(sim_path, integrate_path, min_time=min_time)
else:
    logging.warning('run_svm - integration could not be performed, no integrate_path specified in job json file')
