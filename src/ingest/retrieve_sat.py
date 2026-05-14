import logging, sys
from driver import Driver

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # create driver
    dv = Driver(sys.argv[1])
    # retrieve satellite data
    dv.retrieve_sat_data()
    # read satellite data
    dv.read_sat_data()
