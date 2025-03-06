from job import Job
from ingest.MODIS import Terra, Aqua
from ingest.VIIRS import SNPP, SNPPHR, NOAA20, NOAA20HR
from utils.general import json_join, sat2ml, igns2ml, extra2ml
from utils.saveload import save
from vis.sat_collection import SatCollection

from multiprocessing import Process, Queue
from subprocess import check_output
import os.path as osp
import numpy as np
import sys, logging, traceback, json

class DriverError(Exception):
    """
    Raised when a Driver produces an error.
    """
    pass

class Driver(object):

    def __init__(self,job_file):
        # create Job class
        self.job = Job(job_file)
        # resolve satellite sources
        self.sat_sources = self.resolve_sat_sources()

    def resolve_sat_sources(self):
        """
        Creates all the SatSource objects from the list of names in the Job object.
        """
        js = self.job
        sat_list = js.get('sat_sources',[])
        sat_objs = []
        if 'Terra' in sat_list:
            sat_objs.append(Terra(js))
        if 'Aqua' in sat_list:
            sat_objs.append(Aqua(js))
        if 'SNPP' in sat_list:
            sat_objs.append(SNPP(js))
        if 'SNPPHR' in sat_list:
            sat_objs.append(SNPPHR(js))
        if 'NOAA20' in sat_list:
            sat_objs.append(NOAA20(js))
        if 'NOAA20HR' in sat_list:
            sat_objs.append(NOAA20HR(js))
        return sat_objs

    def retrieve_sat_data(self):
        """
        This function retrieves all satellite data sources.
        """
        # create queue
        proc_q = Queue()
        sat_proc = {}
        # create process for each sat source
        for sat_source in self.sat_sources:
            sat_proc[sat_source.id] = Process(
                target=retrieve_sat_source, args=(self.job, sat_source, proc_q)
            )
        # start processes
        for sat_source in self.sat_sources:
            sat_proc[sat_source.id].start()
        # wait processes
        for sat_source in self.sat_sources:
            sat_proc[sat_source.id].join()
        # ensure processes
        for sat_source in self.sat_sources:
            if proc_q.get() != 'SUCCESS':
                return
        # close queue
        proc_q.close()

    def read_sat_data(self):
        """
        This function reads all satellite data retrieved and saved in JSON files.
        """
        self.job.manifest = json_join(self.job.job_path, self.job.sat_sources)
        data = SatCollection(self.job).process_data()
        if len(data):
            X,y,c = sat2ml(data, from_utc=self.job.from_utc, bounds=self.job.bounds)
            save((X, y, c, self.job.from_utc), osp.join(self.job.job_path, 'ml_data'))
            return X,y,c
        else:
            logging.warning('Driver.read_sat_data - any satellite data found')
            return None

    def read_external_data(self):
        """
        This function reads other external data sources.
        """
        js = self.job
        self.igns = js.get('igns', None)
        self.perim_path = js.get('perim_path', None)
        self.extra_path = js.get('extra_path', None)
        self.ngrid = js.get('ngrid', None)
        self.lower_arti_ground = js.get('lower_arti_ground')
        tscale = 24. * 3600.
        X = np.empty((0, 3))
        y = np.empty((0))
        c = np.empty((0))
        if isinstance(self.igns, list) and len(js['igns']):
            Xi,yi,ci = igns2ml(
                js['igns'], from_utc=js.from_utc, to_utc=js.to_utc, 
                bounds=js.bounds, ngrid=self.ngrid, lower_arti_ground=self.lower_arti_ground)
            if len(Xi):
                logging.info('read_external_data - found {} valid information from ignitions'.format(len(Xi)))
                X = np.concatenate((X, Xi))
                y = np.concatenate((y, yi))
                c = np.concatenate((c, ci))
                save((X, y, c, js.from_utc), osp.join(js.job_path, 'ign_data'))
        if isinstance(self.perim_path, str) and osp.exists(self.perim_path):
            try:
                from perims import perimeters
                sys.modules['perimeters'] = perimeters
            except:
                logging.warning('read_external_data - perims package not found, skipping perimeters processing')
            else:    
                perims = perimeters.Perimeters(self.perim_path)
                Xs,ys,cs = perims.to_ml(
                    from_utc=js.from_utc, bounds=js.bounds, ngrid=self.ngrid, min_out = 5, min_inn = 3
                )
                mask = np.logical_and(
                    Xs[:, 2] <= (js.to_utc - js.from_utc).total_seconds() / tscale,
                    Xs[:, 2] >= 0
                )
                Xs = Xs[mask]
                ys = ys[mask]
                cs = cs[mask]
                if len(Xs):
                    logging.info('read_external_data - found {} valid information from perimeters'.format(len(Xs)))
                    X = np.concatenate((X, Xs))
                    y = np.concatenate((y, ys))
                    c = np.concatenate((c, cs))
                    save((Xs, ys, cs, js.from_utc), osp.join(js.job_path, 'perim_data'))
        if isinstance(self.extra_path, str) and osp.exists(self.extra_path):
            logging.info('read_external_data - found extra information {}'.format(self.extra_path))
            Xe, ye, ce = extra2ml(
                self.extra_path, from_utc=js.from_utc, 
                to_utc=js.to_utc, bounds=js.bounds
            )
            if len(Xe):
                logging.info('read_external_data - found {} valid information from extra path'.format(len(Xe)))
                X = np.concatenate((X, Xe))
                y = np.concatenate((y, ye))
                c = np.concatenate((c, ce))
                save((Xe, ye, ce, js.from_utc), osp.join(js.job_path, 'point_data'))
        if len(X):
            logging.info('read_external_data - found {} valid external fire information'.format(len(X)))
            save((X, y, c, js.from_utc), osp.join(js.job_path, 'other_data'))
        return X, y, c

    def run_svm(self):
        """
        This function runs SVM using cluster submission or frontend
        """
        qsub = self.job.get('qsubmit', 'sbatch')
        log_path = osp.join(self.job.log_path, self.job.job_name)
        if osp.exists('etc/cluster.sub'):
            script_tmpl = open('etc/cluster.sub').read()
            script_path = osp.join(self.job.job_path, self.job.job_name + ".sub")
            with open(script_path, 'w') as f:
                f.write(script_tmpl.format(**self.job))
            logging.info('run_svm - submitting SVM to queue system')
            ret = check_output([qsub, script_path], cwd=self.job.job_path).decode()
            logging.info('run_svm - {}'.format(ret))
            logging.info('run_svm - check progress on {}.log'.format(log_path))
        else:
            logging.info('run_svm - running SVM on frontend')
            ret = check_output(['./run_svm.sh', self.job.job_name, '>&', '{}.log'.format(log_path)])
            logging.info('run_svm - {}'.format(ret))
            logging.info('run_svm - check progress on {}.log'.format(log_path))
    
    def plot_svm(self, interactive=False):
        """
        This function plots SVM using PNG and KML files
        """
        logging.info('plot_svm - plotting SVM results with interactive={}'.format(interactive))
        log_path = osp.join(self.job.log_path, self.job.job_name+'_plot')
        check_output(['./plot_svm.sh', self.job.job_name, str(interactive), '>&', '{}.log'.format(log_path)])

def retrieve_sat_source(js, sat_source, q):
    """
    This function retrieves satellite data from sat_source.

    It returns either 'SUCCESS' or 'FAILURE' on completion.

    :param js: the Job object
    :param sat_source: the SatSource object
    :param q: the multiprocessing Queue into which we will send either 'SUCCESS' or 'FAILURE'
    """
    try:
        logging.info('retrieve_sat_source - retrieving satellite files from {}'.format(sat_source.id))
        # retrieve satellite granules intersecting the last domain
        manifest = sat_source.retrieve_data()
        # write a json file with satellite information
        sat_file = sat_source.id + '.json'
        json.dump(manifest, open(osp.join(js.job_path, sat_file), 'w'), indent=4, separators=(',', ': '))
        logging.info('retrieve_sat_source - satellite retrieval complete for {}'.format(sat_source.id))
        q.put('SUCCESS')
    except Exception as e:
        logging.error('retrieve_sat_source - satellite retrieving step failed with exception {}'.format(repr(e)))
        traceback.print_exc()
        q.put('FAILURE')
    
if __name__=='__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    # create driver
    dv = Driver(sys.argv[1])
    # retrieve satellite data
    dv.retrieve_sat_data()
    # read satellite data
    dv.read_sat_data()
    # read other data sources
    dv.read_external_data()
    # run ML estimation
    dv.run_svm()
    # need to wait for SVM to finish
    # plot ML results
    #dv.plot_svm()
