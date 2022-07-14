#
# Angel Farguell, CU Denver
#

from job import Job
from ingest.MODIS import Terra,Aqua
from ingest.VIIRS import SNPP
from utils.general import json_join, sat2ml
from utils.saveload import save
from vis.sat_collection import SatCollection

from multiprocessing import Process,Queue
from subprocess import check_output
import os.path as osp
import sys,logging,traceback,json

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
            sat_proc[sat_source.id] = Process(target=retrieve_sat_source, args=(self.job, sat_source, proc_q))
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
        X,y,c = sat2ml(data, self.job.from_utc)
        save((X,y,c,self.job.from_utc),osp.join(self.job.job_path,'ml_data'))
        return X,y,c

    def run_svm(self):
        """
        This function runs SVM using cluster submission
        """
        qsub = self.job.get('qsubmit', 'sbatch')
        if osp.exists('etc/cluster.sub'):
            script_tmpl = open('etc/cluster.sub').read()
            script_path = osp.join(self.job.job_path, self.job.job_name + ".sub")
            with open(script_path, 'w') as f:
                f.write(script_tmpl.format(**self.job))
            logging.info('run_svm - submitting SVM to queue system')
            ret = check_output([qsub, script_path], cwd=self.job.workspace_path).decode()
            logging.info('run_svm - {}'.format(ret))
            logging.info('run_svm - check progress on logs/{}.log'.format(self.job.job_name))
        else:
            logging.info('run_svm - running SVM on frontend')
            ret = check_output(['./run_svm.sh', self.job.job_name, '>&', 'logs/{}.log'.format(self.job.job_name)])
            logging.info('run_svm - {}'.format(ret))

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
        sat_file = sat_source.id+'.json'
        json.dump(manifest, open(osp.join(js.job_path,sat_file),'w'), indent=4, separators=(',', ': '))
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
    # run ML estimation
    dv.run_svm()