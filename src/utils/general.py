from wrf.wrf_file import WRFFile
from utils.times import str_to_dt, dt_to_num

import os, sys, logging, json, collections, shutil
from datetime import datetime
import os.path as osp
import pandas as pd
import numpy as np

class Dict(dict):
    """
    A dictionary that allows member access to its keys.
    A convenience class.
    """
    def __init__(self, d):
        """
        Updates itself with d.
        """
        self.update(d)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(item)

    def __setattr__(self, item, value):
        self[item] = value

def ensure_dir(path):
    """
    Ensure all directories in path if a file exist, for convenience return path itself.

    :param path: the path whose directories should exist
    :return: the path back for convenience
    """
    path_dir = osp.dirname(path)
    if not osp.exists(path_dir):
        os.makedirs(path_dir)
    return path

def make_dir(dir):
    """
    Create a directory if it does not exist. Creates any intermediate dirs as necessary.
    For convenience return the director path itself

    :param dir: the directory to be created
    :retun: same as input
    """
    if not osp.exists(dir):
        os.makedirs(dir)
    return dir

def remove(tgt):
    """
    os.remove wrapper
    """
    if osp.isfile(tgt):
        logging.info('remove - file {} exists, removing'.format(tgt))
        os.remove(tgt)

def force_copy(src,tgt):
    """
    remove target if exists and copy there, making directories as needed
    """
    remove(tgt)
    shutil.copy(src, ensure_dir(tgt))

def load_json(json_path,critical=False):
    """
    Load json file into Dict 

    :return: dictonary with json file content
    """
    ret = None
    try:
        ret = Dict(json.load(open(json_path)))
        for key in list(ret.keys()):
            if ret[key] is None:
                logging.warning('load_json - argument {}=None, ignoring'.format(key))
                del ret[key]
    except:
        if critical:
            logging.critical('load_json - any {} specified, found, or readable'.format(json_path))
            sys.exit(2)
        else:
            logging.warning('load_json - any {} specified, found, or readable'.format(json_path))
            ret = Dict({})

    return ret

def load_sys_cfg():
    """
    Load the system configuration

    :return: system configuration in a dictionary
    """
    sys_cfg = load_json('etc/sys.json')
    if not sys_cfg: 
        logging.warning('load_sys_cfg - cannot find system configuration, creating default configuration...')
    
    # set defaults
    sys_cfg.sys_install_path = sys_cfg.get('sys_install_path', os.getcwd())
    # configuration defaults + make directories if they do not exist
    sys_cfg.workspace_path = make_dir(osp.abspath(sys_cfg.get('workspace_path', 'work')))
    sys_cfg.ingest_path = make_dir(osp.abspath(sys_cfg.get('ingest_path', 'ingest')))
    sys_cfg.log_path = make_dir(osp.abspath(sys_cfg.get('log_path', 'logs')))
    return sys_cfg

def available_locally(path, min_content_size=1):
    """
    Check if a file is available locally and if it's file size checks out.

    :param path: the file path
    """
    info_path = path + '.size'
    if osp.exists(path) and osp.exists(info_path):
        content_size = int(open(info_path).read())
        if content_size >= min_content_size:
            return osp.getsize(path) == content_size
    else:
        return False

def duplicates(replist):
    """
    Give dictionary of repeated elements (keys) and their indexes (array in values)

    :param replist: list to look for repetitions
    """
    counter=collections.Counter(replist)
    dups=[i for i in counter if counter[i]!=1]
    result={}
    for item in dups:
        result[item]=[i for i,j in enumerate(replist) if j==item]
    return result

def process_arguments(sys_cfg,job_file):
    """
    Convert arguments passed into program via the JSON 
    configuration file and job json argument.
    This is processed after the configuration is updated 
    by the job json file.
    """
    args = sys_cfg
    # load svm configuration if etc/svm.json exists
    svm_args = load_json('etc/svm.json')
    args.update(svm_args)
    # load tokens if etc/tokens.json exists
    tokens = load_json('etc/tokens.json')
    args.update({'tokens': tokens})
    # load job JSON and merge job arguments into sys configuration options
    job_args = load_json(job_file, critical=True)
    args.update(job_args)
    return args

def process_bounds(bbox):
    """
    Process initial bounds from wrfout file or bounding box 

    :param bbox: string with wrfout file path or bounding box in an iterable
    """
    if isinstance(bbox,str):
        if osp.exists(bbox):    
            fxlon,fxlat = WRFFile(bbox).fire_grid()
            return (fxlon.min(), fxlon.max(), fxlat.min(), fxlat.max())
        else:
            return None
    else:
        return tuple(bbox)

def json_join(path,json_list):
    """
    Join local jsons in a singular json and remove the previous jsons

    :param path: local path to the jsons
    :param json_list: list of json files to join
    """
    manifest = Dict({})
    for jj in json_list:
        json_path = osp.join(path, str(jj)+'.json')
        try:
            f = json.load(open(json_path))
            manifest.update({jj: f})
        except:
            logging.warning('no satellite data for source %s in manifest json file %s' % (jj, json_path))
            manifest.update({jj: {}})
            pass
        remove(json_path)
    json.dump(
        manifest, open(osp.join(path, 'granules.json'), 'w'),
        indent=4, separators=(',', ': ')
    )
    return manifest

def sat2ml(data, from_utc=None, cg=95., bounds=None):
    """
    Transform satellite data to ML data

    :param data: dictionary created using SatelliteCollection
    :param from_utc: utc time to compute all times from
    :param cg: confidence of ground points
    """
    apply_buffer = False
    tscale = 24.*3600. # scale from seconds to days
    # compute scale of starting time
    if from_utc is None:
        scale = 0.
    else:
        scale = dt_to_num(from_utc)
    # compute limits in domain depending on fire detections
    if apply_buffer or bounds is None:
        bprop = .3 # boundary extra proportion
        lon_locs = np.concatenate([d['lon_fire'][d['detect_mask']] for d in data.values()])
        lat_locs = np.concatenate([d['lat_fire'][d['detect_mask']] for d in data.values()])    
        bb = (lon_locs.min(), lon_locs.max(), lat_locs.min(), lat_locs.max()) # bounds
        buffer = (bprop*(bb[1]-bb[0]), bprop*(bb[3]-bb[2])) # buffer
        bf = (bb[0]-buffer[0], bb[1]+buffer[0], bb[2]-buffer[1], bb[3]+buffer[1]) # new bounds
    else:
        bf = bounds
    # for each granule
    X = [[], []]
    cf = []
    for gran in data.values():
        tt = (gran['time_num']-scale)/tscale
        lon_ground = gran['lon'].ravel()[gran['granule_mask']]
        lat_ground = gran['lat'].ravel()[gran['granule_mask']]
        fire = gran['fire'].ravel()[gran['granule_mask']]
        mask = np.logical_and(
            np.logical_and(
                np.logical_and(
                    lon_ground >= bf[0], 
                    lon_ground <= bf[1]), 
                lat_ground >= bf[2]), 
            lat_ground <= bf[3]
        )
        fire = fire[mask]
        nofire_mask = fire < 7
        lon_ground = lon_ground[mask][nofire_mask]
        lat_ground = lat_ground[mask][nofire_mask]
        lon_fire = gran['lon_fire'][gran['detect_mask']]
        lat_fire = gran['lat_fire'][gran['detect_mask']]
        conf_fire = gran['conf_fire'][gran['detect_mask']]
        xf = np.c_[(lon_fire, lat_fire, np.repeat(tt, len(lon_fire)))]
        xg = np.c_[(lon_ground, lat_ground, np.repeat(tt, len(lon_ground)))]
        X[0].append(xf)
        X[1].append(xg)
        cf.append(conf_fire)
    Xf = np.concatenate(X[0])
    Xg = np.concatenate(X[1])
    X = np.concatenate((Xg, Xf))
    y = np.concatenate((np.zeros(len(Xg)), np.ones(len(Xf))))
    c = np.concatenate((cg*np.ones(len(Xg)), np.concatenate(cf)))
    logging.info('shape X: {}'.format(X.shape))
    logging.info('shape y: {}'.format(y.shape))
    logging.info('shape c: {}'.format(c.shape))
    logging.info('len fire: {}'.format(len(X[y==1])))
    logging.info('len ground: {}'.format(len(X[y==0])))
    return X, y, c

def igns2ml(
        igns, from_utc=None, to_utc=None, bounds=None, 
        proc_ground=True, cf=100., cg=100., ngrid=None,
        lower_arti_ground=False
    ):
    """
    Transform ignition information to ML data

    :param igns: list of ignitions (each ignition is [lon, lat, time])
    :param from_utc: start utc time to compute all times from and filter data
    :param to_utc: end utc time to filter data
    :param bounds: coordinate bounds (min_lon, max_lon, min_lat, max_lat)
    :param proc_ground: add artificial ground points
    :param cf: confidence of ignition fire point
    :param cg: confidence of artificial ground points
    :param ngrid: specify number of grid points per dimension
    """ 
    # defining temporal scales
    tscale = 24. * 3600.
    if from_utc is None:
        scale = 0.
    else:
        scale = datetime.timestamp(from_utc)
    # igniton location coordinates
    xx = np.array([ign[0] for ign in igns])
    yy = np.array([ign[1] for ign in igns])    
    # create spatio-temporal mask of ignitions
    mask = np.ones(len(igns)).astype(bool)
    if not (from_utc is None or to_utc is None):
        mask_time = np.array([
            str_to_dt(ign[2]) >= from_utc and
            str_to_dt(ign[2]) <= to_utc for ign in igns
        ])
        mask = np.logical_and(mask, mask_time) 
    if bounds != None:
        xmin, xmax, ymin, ymax = bounds 
        mask_space = np.logical_and(
            xx >= xmin, np.logical_and(
                xx <= xmax, np.logical_and(
                    yy >= ymin, yy <= ymax
                )
            )
        )
        mask = np.logical_and(mask, mask_space)
    # mask ignitions
    xx = xx[mask]
    yy = yy[mask]
    tt = np.array([(dt_to_num(str_to_dt(ign[2])) - scale) / tscale for ign in igns])[mask]
    # create ML data from masked ignitions
    if len(tt):
        logging.info('igns2ml - found {} valid ignitions'.format(len(tt)))
        Xi = np.c_[xx, yy, tt]
        yi = np.ones(len(Xi))
        ci = np.ones(len(Xi)) * cf
        # process artificial ground data
        if bounds != None and proc_ground:
            dist = 1e-4
            if ngrid is None:
                x_ngrid = 100
                y_ngrid = 100
            else:
                x_ngrid = ngrid
                y_ngrid = ngrid
            x, y = np.meshgrid(
                np.linspace(bounds[0], bounds[1], x_ngrid),
                np.linspace(bounds[2], bounds[3], y_ngrid)
            )
            # first ignition
            fi = np.argmin(tt)
            neig = (x-xx[fi])**2 + (y-yy[fi])**2 < dist
            xg = x[~neig]
            yg = y[~neig]
            tg = np.ones(len(xg)) * tt[fi]
            Xg = np.c_[xg, yg, tg]
            yg = np.zeros(len(Xg))
            cgg = np.ones(len(Xg)) * cg
            Xi = np.concatenate((Xi, Xg))
            yi = np.concatenate((yi, yg))
            ci = np.concatenate((ci, cgg))
            if lower_arti_ground:
                # substract 1 hour (1/24 days) to the first ignition
                pre_time = tt[fi] - 1/24
                tg = np.ones(len(x.ravel())) * pre_time
                Xg = np.c_[x.ravel(), y.ravel(), tg]
                yg = np.zeros(len(Xg))
                cgg = np.ones(len(Xg)) * cg
                Xi = np.concatenate((Xi, Xg))
                yi = np.concatenate((yi, yg))
                ci = np.concatenate((ci, cgg))
    return Xi, yi, ci

def extra2ml(path, from_utc=None, to_utc=None, bounds=None):
    """
    Transform extra information to ML data.

    :param path: path to CSV file with the right columns (lon, lat, time, conf, fire)
    :param from_utc: start utc time to compute all times from and filter data
    :param to_utc: end utc time to filter data
    :param bounds: coordinate bounds (min_lon, max_lon, min_lat, max_lat)
    """ 
    # read extra file
    df = pd.read_csv(path)
    # defining temporal scales
    tscale = 24. * 3600.
    if from_utc is None:
        scale = 0.
    else:
        scale = datetime.timestamp(from_utc)
    # igniton location coordinates
    xx = df.lon
    yy = df.lat
    time = np.array(list(map(str_to_dt, df.time)))
    # create spatio-temporal mask of ignitions
    mask = np.ones(len(df)).astype(bool)
    if not (from_utc is None or to_utc is None):
        mask_time = np.logical_and(time >= from_utc, time <= to_utc)
        mask = np.logical_and(mask, mask_time) 
    if bounds != None:
        xmin, xmax, ymin, ymax = bounds 
        mask_space = np.logical_and(
            xx >= xmin, np.logical_and(
                xx <= xmax, np.logical_and(
                    yy >= ymin, yy <= ymax
                )
            )
        )
        mask = np.logical_and(mask, mask_space)
    # mask ignitions
    xx = xx[mask]
    yy = yy[mask]
    tt = np.array([(dt_to_num(t) - scale) / tscale for t in time])[mask]
    # create ML data from masked ignitions
    if len(tt):
        Xe = np.c_[xx, yy, tt]
        ye = df.fire[mask]
        ce = df.conf[mask]
    return Xe, ye, ce