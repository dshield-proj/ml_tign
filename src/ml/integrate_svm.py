#
# Angel Farguell, WIRC (SJSU)
#

from wrf.wrf_file import WRFFile
from utils.general import load_sys_cfg,process_arguments,force_copy
from utils.saveload import load
from scipy import interpolate
from datetime import datetime
import os.path as osp
import netCDF4 as nc
import numpy as np
import logging
import sys

def integrate_svm(sim_path, integrate_path, wrfout_path=None, min_time=60.):
    inp_path = osp.join(sim_path, osp.basename(integrate_path))
    logging.info('integrate_svm - integrating results from {} to {}'.format(integrate_path, inp_path))
    force_copy(integrate_path, inp_path)
    # get from_utc information
    data_path = osp.join(sim_path, 'ml_data')
    if osp.exists(data_path):
        _,_,_,from_utc = load(data_path)
    else:
        logging.error('necessary file {} missing to integrate'.format(data_path))
        sys.exit(1)
    # read tign_g information
    tig_path = osp.join(sim_path, 'tign_g')
    if osp.exists(tig_path):
        lons,lats,tign_g = load(tig_path)
    else:
        logging.error('necessary file {} missing to integrate'.format(tig_path))
        sys.exit(1)
    # read NetCDF integration file 
    ds = nc.Dataset(inp_path, 'a')
    # start of simulation
    start_utc = datetime.strptime(''.join(ds['Times'][0].astype(str).data),'%Y-%m-%d_%H:%M:%S')
    # get coordinates from grid file
    if wrfout_path is None:
        wrf_file = WRFFile(integrate_path)
    else:
        wrf_file = WRFFile(wrfout_path)
    fxlon,fxlat = wrf_file.fire_grid()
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
    TIGN_G[NFUEL_CAT_[:wrf_file.fm,:wrf_file.fn] == 14.] = outside_time
    # fill fire arrival time in wrfinput file
    TIGN_G_ = np.ones(NFUEL_CAT_.shape)*outside_time
    TIGN_G_[:wrf_file.fm,:wrf_file.fn] = TIGN_G
    ds.variables['TIGN_G'][0] = TIGN_G_
    ds.close()

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        logging.error('integrate_svm - usage: {} sim_id wrfinput_path [wrfout_path]'.format(sys.argv[0]))
        sys.exit(1)
    sim_id = sys.argv[1]
    wrfinput_path = sys.argv[2]
    if len(sys.argv) > 3:
        wrfout_path = sys.argv[3]  
    else:
        wrfout_path = None
    sys_cfg = load_sys_cfg()
    sim_path = osp.join(sys_cfg['workspace_path'], sim_id)
    if not osp.exists(sim_path):
        logging.error('integrate_svm - sim_id {} not found'.format(sim_id))
        sys.exit(1)
    job_file = osp.join(sim_path,'job.json')
    js = process_arguments(sys_cfg,job_file)
    min_time = js.get('min_time', 60) 
    integrate_svm(sim_path, wrfinput_path, wrfout_path, min_time)
