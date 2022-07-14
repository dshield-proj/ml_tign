from utils.saveload import load, save
from utils.times import str_to_dt
from utils.general import process_arguments,load_sys_cfg,sat2ml,load_json,force_copy
from ml.svm import SVM
from scipy import interpolate
from datetime import datetime
import netCDF4 as nc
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
sim_path = osp.join(sys_cfg['workspace_path'],sim_id)
if not osp.exists(sim_path):
    logging.error('run_svm - sim_id {} not found'.format(sim_id))
    sys.exit(1)
job_file = osp.join(sim_path,'job.json')
js = process_arguments(sys_cfg,job_file)

# define necessary SVM parameters
integrate_path = js.get('integrate_path', '')  # path to wrfinput_d03 file to integrate the information
min_conf = js.get('min_conf', 70)              # minimum confidence of satellite data
min_grid_size = js.get('min_grid_size', 500)   # minimum horizontal grid size
dt_minutes = js.get('dt_minutes', 120)         # temporal resolution in minutes
C = js.get('C', None)                          # maximum penalization term (hyperparameter RBF)
gamma = js.get('gamma', None)                  # gamma from gaussian term (hyperparameter RBF)
influ_km = js.get('influ_km', 2)               # horizontal influence in kilometers to estimate hyperparameter gamma
influ_days = js.get('influ_days', 1)           # temporal influence in days to scale temporal dimension
search = js.get('search', False)               # CV grid search to tune hyperparameters
min_time = js.get('min_time', 60)              # minimum time in fire arrival time in seconds

# define paths to simulation
sat_path = osp.join(sim_path, 'satdata')
data_path = osp.join(sim_path, 'ml_data')
svm_path = osp.join(sim_path, 'svm_model')
tig_path = osp.join(sim_path, 'tign_g')

if osp.exists(data_path):
    # read existing SVM data file
    X,y,c,from_utc = load(data_path)
else:
    if osp.exists(sat_path):
        # process satellite information
        logging.info('run_svm - reading satellite data')
        job_path = osp.join(sys_cfg['workspace_path'],sim_id,'job.json')
        js = load_json(job_path)
        from_utc = str_to_dt(js['start_utc'])
        data = load('work/creek_2022-04-20_21:12:14/satdata')
        X,y,c = sat2ml(data, from_utc)
        save((X,y,c,from_utc),'work/creek_2022-04-20_21:12:14/ml_data')
        del data
    else:
        logging.error('run_svm - not sufficient data to run SVM, re-run simulation')
        sys.exit(1)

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
    c = c**3/1e6
    # define SVM model
    svm = SVM()
    if C is not None:
        # set C parameter
        svm.C = C
    if gamma is not None:
        # set gamma parameter
        svm.gamma = gamma
    # set influence in kilometers and days
    svm.influ_kml = influ_km
    svm.influ_days = influ_days
    # fit SVM model
    t1 = time.time()
    if search:
        svm.grid_cv(X,y,c)
    else:
        svm.fit(X,y,c)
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
    xd = X[:,0].max(axis=0)-X[:,0].min(axis=0)
    yd = X[:,1].max(axis=0)-X[:,1].min(axis=0)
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
    nt = np.floor((tf-ti)*24*60/dt_minutes).astype(int)
    # calculate fire arrival time
    t1 = time.time()
    F = svm.estimate_tign_g((nx,ny,nt))
    t2 = time.time()
    logging.info('run_svm - evaluate fire arrival time elapsed time {}s'.format(t2-t1))
    save(F,tig_path)

if integrate_path is not None and osp.exists(integrate_path):
    inp_path = osp.join(sim_path, osp.basename(integrate_path))
    logging.info('run_svm - integrating results from {} to {}'.format(integrate_path, inp_path))
    force_copy(integrate_path, inp_path)
    lons,lats,tign_g = F
    # read NetCDF integration file 
    ds = nc.Dataset(inp_path, 'a')
    # start of simulation
    start_utc = datetime.strptime(''.join(ds['Times'][0].astype(str).data),'%Y-%m-%d_%H:%M:%S')
    # dimensions corrected for extra strips
    m,n = ds.variables['XLONG'].shape[1:]
    fm,fn = ds.variables['FXLONG'].shape[1:]
    ifm=int(fm/(m+1)/2)
    ifn=int(fn/(n+1)/2)
    ffm=int(fm-1.5*fm/(m+1))
    ffn=int(fn-1.5*fm/(m+1))
    # get coordinates from grid file
    fxlon = ds.variables['FXLONG'][0,ifm:ffm,ifn:ffn].data
    fxlat = ds.variables['FXLAT'][0,ifm:ffm,ifn:ffn].data
    # scale tign_g to seconds
    tign_g *= 24.*3600. 
    # correcting time from start of simulation
    seconds = (start_utc-from_utc).total_seconds() 
    tign_g -= seconds
    # define outside time as 2 days after maximum time
    outside_time = np.nanmax(tign_g) + 2*24*3600
    # setting minimal time to min_time
    tign_g[tign_g < min_time] = min_time
    # set maximal value and non-data values to outside time
    tign_g[tign_g == np.nanmax(tign_g)] = outside_time
    tign_g[np.isnan(tign_g)] = outside_time
    # interpolate tign_g at the fire mesh
    points = np.c_[np.ravel(lons), np.ravel(lats)]
    values = np.ravel(tign_g)
    TIGN_G = interpolate.griddata(points, values, (fxlon,fxlat))
    # setting minimal time to min_time
    TIGN_G[TIGN_G < min_time] = min_time
    # set maximal value and non-data values to outside time
    TIGN_G[TIGN_G > outside_time] = outside_time
    TIGN_G[np.isnan(TIGN_G)] = outside_time
    # read existing fuel category
    NFUEL_CAT_ = ds.variables['NFUEL_CAT'][0].data
    # masking unburnable places in constructed fire arrival time
    TIGN_G[NFUEL_CAT_[ifm:ffm,ifn:ffn] == 14.] = outside_time
    # fill fire arrival time in wrfinput file
    TIGN_G_ = np.ones(NFUEL_CAT_.shape)*outside_time
    TIGN_G_[ifm:ffm,ifn:ffn] = TIGN_G
    ds.variables['TIGN_G'][0] = TIGN_G_
    ds.close()
else:
    logging.warning('run_svm - integration could not be performed, no integrate_path specified in job json file')