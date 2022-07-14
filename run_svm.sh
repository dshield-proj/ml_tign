#!/usr/bin/env bash
if [ $# -eq 0 ]
  then
     echo usage: ./driver.sh job_id
     exit 1
fi
cd $(dirname "$0")
export PYTHONPATH=src
python src/ml/run_svm.py $1
