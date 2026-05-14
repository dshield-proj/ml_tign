from ml.under_sampler import UnderSampler

import imblearn
import sklearn
import numpy as np
import pickle
import psutil
from multiprocessing import Pool
import os.path as osp
from collections import Counter
from scipy import interpolate
import logging

def make_meshgrid(n: tuple) -> tuple:
    """Create normalized grid between 0 and 1 given 3-dimensional tuple of dimension sizes

    Args:
        n (tuple): 3-dimensional tuple of dimension sizes

    Returns:
        tuple: normalized grid between 0 and 1
    """    
    logging.info('making meshgrid with size={}'.format(n))
    nx, ny, nz = n
    gx, gy, gz = np.meshgrid(np.linspace(0., 1., ny),
                         np.linspace(0., 1., nx),
                         np.linspace(0., 1., nz))
    return gx, gy, gz

def find_roots(
        Z: np.ndarray, zr: np.ndarray, precision: float = 1e-5
    ) -> np.ndarray:
    """Find earliest no-fire to fire crossings of the decision function.

    Args:
        Z (np.ndarray): evaluated decision function in the 3-dimensional space
        zr (np.ndarray): vertical time profile
        precision (float, optional): tolerance used for root filtering and
            sign classification. Defaults to 1e-5.

    Returns:
        np.ndarray: matrix of earliest no-fire to fire crossing times
            (fire arrival time)
    """
    logging.info('finding no-fire to fire crossings of the decision function')
    nx, ny, _ = Z.shape
    Fz = np.zeros((nx, ny))
    zmin = zr.min()
    zmax = zr.max()
    for k1 in range(nx):
        for k2 in range(ny):
            profile = Z[k1, k2]
            signs = np.zeros(len(profile), dtype=np.int8)
            signs[profile > precision] = 1
            signs[profile < -precision] = -1
            nonzero = np.flatnonzero(signs)

            if not len(nonzero):
                Fz[k1, k2] = np.nan
                continue

            if signs[nonzero[0]] > 0:
                Fz[k1, k2] = zmin
                continue

            crossing = np.nan
            pz = interpolate.CubicSpline(zr, profile)
            for left_idx, right_idx in zip(nonzero[:-1], nonzero[1:]):
                if signs[left_idx] >= 0 or signs[right_idx] <= 0:
                    continue

                left_z = zr[left_idx]
                right_z = zr[right_idx]
                rr = pz.roots()
                realr = rr.real[
                    np.logical_and(
                        abs(rr.imag) < precision,
                        np.logical_and(
                            rr.real >= left_z - precision,
                            rr.real <= right_z + precision
                        )
                    )
                ]
                if len(realr):
                    probe = max(precision, (right_z - left_z) * 1e-6)
                    for root in np.sort(realr):
                        left_probe = max(zmin, root - probe)
                        right_probe = min(zmax, root + probe)
                        if pz(left_probe) <= 0 and pz(right_probe) >= 0:
                            crossing = float(root)
                            break
                if np.isnan(crossing):
                    crossing = float(
                        left_z + (0.0 - profile[left_idx]) *
                        (right_z - left_z) /
                        (profile[right_idx] - profile[left_idx])
                    )
                break

            Fz[k1, k2] = crossing
    return Fz

class SVMError(object):
    """Class to raise SVM errors
    """    
    pass

class SVM(object):
    """Support Vector Machines (SVM) class
    """    
    def __init__(self, param_grid = {}):
        C_grid = np.array([.1, 1., 10., 100., 1000.])
        g_grid = np.array([.5, 1., 2.])
        self.param_grid = param_grid if len(param_grid) else {'C': C_grid, 'gamma': g_grid} 
        self.total_cache = int(psutil.virtual_memory().total) / float(1<<20) # in MB
        self.nproc = psutil.cpu_count()
        self.model = sklearn.svm.SVC(
            class_weight="balanced", cache_size=(self.total_cache//(2*self.nproc))
        )
        logging.info('SVM - {}'.format(self.model))

    def preprocess(self, X, y):
        logging.info('SVM.preprocess - {}'.format(Counter(y)))
        logging.info('SVM.preprocess - performing MinMaxScaler')
        self.scaler = sklearn.preprocessing.MinMaxScaler()
        X = np.ascontiguousarray(X)
        Xs = self.scaler.fit(X).transform(X)
        if 'under' in self.__dict__ and not self.under:
            logging.warning('SVM.preprocess - selected without under-sampling the data')
        else:
            logging.info('SVM.preprocess - performing KNC under-sampling strategy')
            us = UnderSampler(n_seeds_S=(y==1).sum(), n_jobs=-2)
            X_us, y_us = us.fit_resample(Xs, y)
            counter = Counter(y_us)
            logging.info('SVM.preprocess - {}'.format(counter))
            prop = max(counter.values()) / min(counter.values())
            if prop > 20:
                logging.info('SVM.preprocess - performing extra RandomUnderSampler')
                rus = imblearn.under_sampling.RandomUnderSampler(sampling_strategy=.4)
                _,y_rus = rus.fit_resample(X_us, y_us) 
                logging.info('SVM.preprocess - {}'.format(Counter(y_rus)))
                self.sample_indices = us.sample_indices_[rus.sample_indices_]
            else:
                self.sample_indices = us.sample_indices_
            X = X[self.sample_indices, :]
            y = y[self.sample_indices]
        return self.scaler.transform(X),y

    def hyper_opt(self, X):
        # influence in kilometers
        influ_km = self.__dict__.get('influ_km', 2)
        logging.info('SVM.hyper_opt - influ_km={}'.format(influ_km))
        # domain size x in kilometers
        self.domain_size = (X[:, 0].max()-X[:, 0].min())*111
        # sigma scaled to [0,1]
        sigma = influ_km/self.domain_size
        if 'gamma' not in self.__dict__:
            # gamma scaled to [0,1]
            self.gamma = 1/(2*sigma**2)
        if 'C' not in self.__dict__:
            # C hyper-parameter approximation
            self.C = max(100, min(1000, 1e8/len(X))) # 1M+=100, 100K-=1000 
        # scale parameter grid
        self.param_grid['C'] *= self.C
        # scale parameter grid
        self.param_grid['gamma'] *= self.gamma 
        # domain size y in kilometers
        size_y = (X[:, 1].max()-X[:, 1].min())*111
        if 'influ_days' in self.__dict__ and self.influ_days != None:
            # influence in days
            influ_days = self.influ_days
            logging.info('SVM.hyper_opt - influ_days={}'.format(influ_days))
        else:
            freq_ros = self.__dict__.get('freq_ros', .1)
            # influence in days
            influ_days = influ_km/freq_ros/24
        # total number of days
        total_days = X[:, 2].max()-X[:, 2].min()
        self.scale_dims = np.array([
                1., # no scale for x
                size_y/self.domain_size, # scale kilometers
                sigma/(influ_days/total_days)]) # scale days
        logging.info('SVM.hyper_opt - scale_dims={}'.format(self.scale_dims))

    def fit(self, X, y, sample_weight=None):
        if not len(X) or not len(y) or len(X) != len(y):
            raise SVMError('SVM.fit - empty data provided')
        self.hyper_opt(X)
        # compute min-max lon-lat to estimate size of domain and proportion in time
        logging.info('SVM.fit - preprocessing the data')
        X, y = self.preprocess(X, y)
        X *= self.scale_dims
        # set hyper-parameters to the model
        logging.info('SVM.fit - C={}'.format(self.C))
        logging.info('SVM.fit - gamma={}'.format(self.gamma))
        self.model.C = self.C
        self.model.gamma = self.gamma
        # set sample weight
        if sample_weight is not None and 'sample_indices' in self.__dict__:
            sample_weight = sample_weight[self.sample_indices]
        logging.info('SVM.fit - fitting the model with C={} and gamma={}'.format(self.model.C, self.model.gamma))
        # fit SVM model
        self.model.fit(X, y, sample_weight=sample_weight)

    def grid_cv(self, X, y, sample_weight=None):
        if not len(X) or not len(y) or len(X) != len(y):
            raise SVMError('SVM.fit - empty data provided')
        # hyper-parameter approximation
        self.hyper_opt(X)
        # compute min-max lon-lat to estimate size of domain and proportion in time
        logging.info('SVM.grid_cv - preprocessing the data')
        X, y = self.preprocess(X, y)
        X *= self.scale_dims
        # set sample weight
        if sample_weight is not None and 'sample_indices' in self.__dict__:
            sample_weight = sample_weight[self.sample_indices]
        logging.info('SVM.grid_cv - tunning hyperparameters')
        logging.info('SVM.grid_cv - parameter grid: {}'.format(self.param_grid))
        scorer = sklearn.metrics.make_scorer(sklearn.metrics.f1_score, average='weighted')
        cv = sklearn.model_selection.ShuffleSplit(n_splits=3, train_size=0.8)
        self.grid_cv = sklearn.model_selection.GridSearchCV(
            estimator=self.model, param_grid=self.param_grid, 
			scoring=scorer, cv=cv, verbose=4, n_jobs=-2
        )
        self.grid_cv.fit(X, y, sample_weight=sample_weight)
        logging.info('SVM.grid_cv - best parameters: {}'.format(self.grid_cv.best_params_))
        self.model = self.grid_cv.best_estimator_

    def decision_function(self, G, mthreads=True):
        logging.info('SVM.decision_function - evaluating the decision function for {} points'.format(len(G)))
        if mthreads:
            self.nsplits = [c for c in range(1, self.nproc+1) if len(G) % c == 0][-1]
            if len(G)/self.nsplits > 10.:
                logging.info('SVM.decision_function - using parallel strategy with {} splits'.format(self.nsplits))
                iterator = list(np.split(G, self.nsplits))
                with Pool(self.nsplits) as pool:
                    Z = pool.map(self.model.decision_function, iterator)
                Z = np.concatenate(tuple(Z))
            else:
                logging.info('SVM.decision_function - using no parallelization')
                Z = self.model.decision_function(G)
        else:
            logging.info('SVM.decision_function - using no parallelization')
            Z = self.model.decision_function(G)
        return Z

    def estimate_tign_g(self, n=(400, 400, 100)):
        logging.info('SVM.estimate_tign_g - estimating tign_g')
        gx, gy, gz = make_meshgrid(n)
        G = np.c_[np.ravel(gx), np.ravel(gy), np.ravel(gz)]
        G *= self.scale_dims
        Z = self.decision_function(G)
        Zg = np.reshape(Z, gx.shape)
        Fx = G[:, 0].reshape(n)[:, :, 0]
        Fy = G[:, 1].reshape(n)[:, :, 0]
        zr = G[:, 2].reshape(n)[0, 0]
        Fz = find_roots(Zg, zr)
        Fz[np.isnan(Fz)] = max(np.nanmax(Fz), self.scale_dims[-1])
        F = np.c_[np.ravel(Fx), np.ravel(Fy), np.ravel(Fz)]
        F /= self.scale_dims
        F = self.scaler.inverse_transform(F)
        return np.reshape(F[:,0], Fx.shape), np.reshape(F[:,1], Fx.shape), np.reshape(F[:,2], Fx.shape)

    def save_model(self, path):
        logging.info('SVM.save_model - saving the model into {}'.format(path))
        with open(path, 'wb') as f:
            pickle.dump(self, f, protocol=3)

    @classmethod
    def load_model(cls, path):
        if osp.exists(path):
            with open(path, 'rb') as f:
               return pickle.load(f)
        else:
            return None
