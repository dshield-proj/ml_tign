from utils.saveload import load
from utils.times import str_to_dt, dt_to_num
from utils.general import load_sys_cfg
from ml.svm import SVM

import matplotlib.colors as colors
import matplotlib.pyplot as plt
from datetime import timedelta
import os.path as osp
import numpy as np
import simplekml
import json
import sys
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

try:
    from perims.perimeters import Perimeters
    from perims.geometry import array_to_contours
    kml_package = True
except:
    logging.warning('plot_svm - perims package not found, KML generation will be skipped')
    kml_package = False

if __name__ == '__main__':
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        logging.error('plot_svm - usage: {} sim_id [interactive?]'.format(sys.argv[0]))
        sys.exit(1)
    sim_id = sys.argv[1]
    if len(sys.argv) > 2:
        interactive = sys.argv[2].lower() not in ['false', 'f', 'no', 'n']
    else:
        interactive = True

    logging.info('plot_svm - interactive={}'.format(interactive))
    sys_cfg = load_sys_cfg()
    sim_path = osp.join(sys_cfg['workspace_path'], sim_id)
    if not osp.exists(sim_path):
        logging.error('plot_svm - sim_id {} not found'.format(sim_id))
        sys.exit(1)

    job_path = osp.join(sim_path, 'job.json')
    sat_path = osp.join(sim_path, 'satdata')
    data_path = osp.join(sim_path, 'ml_data')
    other_path = osp.join(sim_path, 'other_data')
    svm_path = osp.join(sim_path, 'svm_model')
    tig_path = osp.join(sim_path, 'tign_g')

    logging.info('plot_svm - loading SVM data...')
    js = json.load(open(job_path))
    bbox = js['bbox']
    from_utc = str_to_dt(js['start_utc'])
    to_utc = str_to_dt(js['end_utc'])
    scale = from_utc.timestamp()
    scale_time = 3600.*24. # days to seconds 
    to_num = (dt_to_num(to_utc) - scale) / scale_time
    dt = js['dt_minutes'] * 60.

    # Read ML data
    if osp.exists(data_path):
        X, y, c, _ = load(data_path)
    else:
        logging.error('plot_svm - not a valid ml data path {}'.format(data_path))
        sys.exit(1)
    # Read other external data
    if osp.exists(other_path):
        X_, y_, c_, _ = load(other_path)
        X = np.concatenate((X_, X))
        y = np.concatenate((y_, y))
        c = np.concatenate((c_, c))
    # Read SVM model
    if osp.exists(svm_path):
        svm = SVM.load_model(svm_path)    
    else:
        logging.error('plot_svm - not a valid svm path {}'.format(svm_path))
        sys.exit(1)
    # Read fire arrival time data
    if osp.exists(tig_path):
        F = load(tig_path)
    else:
        logging.error('plot_svm - not a valid tign path {}'.format(tig_path))
        sys.exit(1)
    # Re-format fire arrival time data
    Fx, Fy, Fz = np.array(F[0]), np.array(F[1]), np.array(F[2])
    # Colorbar for active fires detections
    col = [(0, .5, 0), (.5, 0, 0)]
    cm_GR = colors.LinearSegmentedColormap.from_list('GrRd', col, N=2)

    if kml_package:
        logging.info('plot_svm - transforming fire hotspots into KML...')
        color = simplekml.Color.red
        fire_data = X[y == 1]
        fire_conf = c[y == 1]
        kml = simplekml.Kml()
        style = simplekml.Style()
        style.iconstyle.icon.href = 'https://home.chpc.utah.edu/~u6015636/other/fire.png'
        kml.document.name = "Fire Hotspots"
        for n in range(len(fire_data)):
            lon,lat,time = fire_data[n]
            date_time = from_utc + timedelta(seconds = time*scale_time)
            if date_time <= to_utc:
                point = kml.newpoint(
                    name = "", 
                    description = "Fire data point:\nLongitude={}\nLatitude={}\nDateTime={}\nConfidence={}\n".format(
                        lon, lat, date_time, fire_conf[n]
                    ),
                    coords = [(lon, lat)]
                )
                point.timestamp.when = date_time.strftime('%Y-%m-%dT%H:%M:%SZ')
                point.style = style
        kml.save(osp.join(sim_path, 'fire_data.kml'))

        logging.info('plot_svm - transforming SVM data into KML...')
        Fz *= scale_time
        start_time = np.nanmin(Fz)
        end_time = np.nanmax(Fz[Fz != Fz.max()])
        time_range = np.arange(start_time, end_time, dt)
        times = []
        levels = []
        for t in time_range:
            time = from_utc + timedelta(seconds=t)
            if time <= to_utc:
                times.append(time)
                levels.append(t)
        contours = array_to_contours((Fx,Fy,Fz), levels)
        data = []
        for i in range(len(contours)):
            data.append({'time': times[i], 'poly': contours[i]})
        perims = Perimeters(data)
        perims.to_kml(osp.join(sim_path, 'perims_svm.kml'))

    # Plotting fire arrival time
    logging.info('plot_svm - plotting SVM data...')
    Fz /= scale_time
    if not interactive:
        plt.switch_backend('agg')
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    fig.suptitle("Plotting the SVM 3D graph function")
    # Plotting original data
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
    #ax.plot_wireframe(Fx, Fy, Fz, color='orange', alpha=.5)
    ax.plot_surface(Fx, Fy, Fz, color='orange', alpha=.5)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Time (days)")
    if interactive:
        plt.show()
    else:
        plt.savefig(osp.join(sim_path, 'svm_tign_surface.png'))
        plt.close()

    fig,ax = plt.subplots()
    plt.contour(Fx, Fy, Fz, 100, cmap='jet', vmax=Fz[Fz != Fz.max()].max())
    ax.scatter(X[y==1., 0], X[y==1., 1], c='r', s=c[y==1]/20.)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.xlim([bbox[0], bbox[1]])
    plt.ylim([bbox[2], bbox[3]])
    cbar = plt.colorbar()
    cbar.set_label("Fire Arrival Time (days)")
    if interactive:
        plt.show()
    else:
        plt.savefig(osp.join(sim_path, 'svm_tign_contours.png'))
        plt.close()
        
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
    if interactive:
        plt.show()
    else:
        plt.savefig(osp.join(sim_path, 'svm_tign_raster.png'))
        plt.close()
