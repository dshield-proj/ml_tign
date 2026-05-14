# Machine Learning estimation of Fire Arrival Time from Remote Sensing

## Description

Machine Learning estimation of fire progression based on a supervised binary classification method (Support Vector Machines, SVM) separating burning and not burning points in the 3D spatiotemporal space as described in [Farguell et al. 2021](https://www.mdpi.com/2072-4292/13/11/2203). The result from the SVM method is a decision boundary distinguishing between fire and no-fire regions. Then, the minimal time that the separation happens at each location is defined as the fire arrival time matrix, which describes the fire extent at any given time.

The driver of the repository is a sequential process that includes:
1. Acquisition of L2 AF satellite data based on requested supported sources (including fire mask and geolocation products).
2. Pre-processing of satellite data into a spatiotemporal dataset. 
3. Adding external sources (point ignitions and airborne IR fire perimeters).
4. Estimate hyperparameters based on problem parameters (parameterization from previous knowledge).
5. Train the ML model that best separates the data.
6. Evaluate the decision function in parallel for a dedicated mesh by managing an HPC cluster.
7. Post-process the prediction into fire arrival time by inverse interpolation based on splines.

The method was originally designed to use L2 Active Fires MODIS and VIIRS satellite data. However, the method is general enough to use any fire or no-fire information in a spatio-temporal space. Therefore, new efforts have centered on using airborne IR fire perimeters, ignition points, etc. These are the currently supported satellite sources:

| Products | Description |
| -------- | ------- |
| MOD | MODIS Terra Level-2 Active Fires |
| MYD | MODIS Aqua Level-2 Active Fires |
| VNP | VIIRS S-NPP MOD Level-2 Active Fires |
| VNPHR | VIIRS NOAA20 IMG Level-2 Active Fires |
| VJ1 | VIIRS NOAA20 MOD Level-2 Active Fires |
| VJ1HR | VIIRS NOAA20 IMG Level-2 Active Fires |
| VJ2 | VIIRS NOAA21 MOD Level-2 Active Fires |
| VJ2HR | VIIRS NOAA21 IMG Level-2 Active Fires |

## Requirements
The repository dependencies can be installed easily using the [Anaconda](https://docs.anaconda.com/free/anaconda/install/index.html) package distribution as follows:
```python
conda create -n ml_tign_ -c conda-forge python=3.11 pandas matplotlib
conda install -c conda-forge netcdf4 pyhdf h5py pyproj
conda install -c conda-forge scikit-learn imbalanced-learn
conda install -c conda-forge lxml simplekml requests psutil
pip install python-cmr shapely
```

It is recommended to use the YAML file with the requirements by doing the following:
```
conda env create --name ml_tign --file requirements.yml
```

## Setting up the repository
The user needs to set up the repository by doing the following in *etc* folder:
1. Copy the system initial file into your new system file:
```
cp sys_init.json sys.json
```
Modify the path to the global path to your system installation (*pwd* of your *ml_tign* folder). The rest should work for most clusters.

2. Copy the cluster initial file into your new cluster file:
```
cp cluster_init.sub cluster.sub
```
This should work for Ember. If you are in another cluster, you must set the options manually.

3. Copy the tokens initial file into your new tokens file:
```
cp tokens_init.json tokens.json
```
A new Earthdata user can be created at [Earthdata New User](https://urs.earthdata.nasa.gov/users/new). Then, the tokens from the respective data centers can be acquired and replaced in the file ([LAADS](https://ladsweb.modaps.eosdis.nasa.gov) and [LANCE](https://nrt3.modaps.eosdis.nasa.gov)) as follows:
```
{
  "laads" : "laads_token",
  "nrt" : "nrt_token"
}
```
There are some data centers that need to be accessed using the $HOME/.netrc file. Therefore, creating the $HOME/.netrc file is recommended as follows
```
machine urs.earthdata.nasa.gov
login your_earthdata_id
password your_earthdata_password
```

4. Copy the SVM options initial file into your new SVM options file:
```
cp svm_init.json svm.json
```
Note: do not modify this file without previous ML experience.

The available SVM options are:
| Parameter | Description | Default |
| -------- | ------- | ------- |
| min_conf | Minimum confidence level of L2 AF satellite hotspots | 70 |
| min_grid_size | Maximum horizontal grid size for the direction with minimum grid size | 500 |
| dt_minutes | Temporal resolution in minutes | 120 |
| under | Perform under-sampling of the ground detections to improve the imbalance situation | True |
| C | SVM hyperparameter that trades off correct classification of training examples against maximization of the decision function’s margin | None |
| gamma | SVM hyperparameter that defines how far the influence of a single training example reaches, with low values meaning far and high values meaning close | None |
| influ_km | Horizontal influence in kilometers to estimate hyperparameter gamma | 2 |
| influ_days | Temporal influence in days to scale temporal dimension | 1 |
| freq_ros | Typical ROS quantity to compute influence in days from horizontal influence in kilometers (used if influ_days = None) | 0.1 |
| search | CV grid search to tune hyperparameters (very expensive) | False |
| min_time | Minimum time in fire arrival time in seconds | 60 |

## Usage
The user functionalities are bash script routines in the main directory. The currently supported functionalities are:

| Functionality | Script | Description | Inputs |
| -------- | ------- | ------- | ------- |
| Driver | driver.sh | The main script running the workflow, including acquisition, pre-processing, training, prediction, and integration | Path to job JSON file |
| Retrieve Satellite | retrieve_sat.sh | Acquisition and processing of remote sensing data | Path to job JSON file |
| Run SVM | run_svm.sh | Train and predict fire arrival time from existing retrieved data | Job ID |
| Plot SVM | plot_svm.sh | Plot fire arrival time from existing SVM results | Job ID |
| Integrate SVM | integrate_svm.sh | Integrate fire arrival time into WRF-SFIRE wrfinput file | Job ID, path to wrfinput file, and optional path to wrfout file |

To use the functionalities, the main part is to create a job JSON file containing the following information:
* **case_name:** Name of the SVM run
* **bbox:** Coordinate bounding box in WGS84 as [min_lon, max_lon, min_lat, max_lat]
* **start_utc:** Start time in UTC and string format YYYY-mm-dd_HH:MM:SS
* **end_utc:** End time in UTC and string format YYYY-mm-dd_HH:MM:SS
* **sat_sources:** List of satellite sources. The current supported sources are Terra, Aqua, SNPP, and NOAA20
* **igns:** Ignition points defined as a list of lists of length 3 defining longitude, latitude, and time in UTC and string format YYYY-mm-dd_HH:MM:SS (for example, 
[[-121.777, 37.882, "2020-08-16_11:00:00"]])
* **perim_path:** Path to perimeters file that can be parsed using Perimeters object from [fire_init](https://github.com/wirc-sjsu/fire_init) repository

The repository contains an example in jobs/example.json, providing a template for creating new job JSON files.

## Fire perimeter module
For fire perimeter integration, one must clone the [fire_init](https://github.com/wirc-sjsu/fire_init) repository inside the *src* folder with the name *perims*. To do so, you can run:
```
cd src
git clone https://github.com/wirc-sjsu/fire_init perims
```

## References

Farguell A, Mandel J, Haley J, Mallia DV, Kochanski A, Hilburn K. Machine Learning Estimation of Fire Arrival Time from Level-2 Active Fires Satellite Data. Remote Sensing. 2021; 13(11):2203. https://doi.org/10.3390/rs13112203
