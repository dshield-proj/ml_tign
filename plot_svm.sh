#!/usr/bin/env bash
if [ $# -eq 0 ]
  then
     echo usage: $0 job_id [interactive\?]
     exit 1
fi
cd $(dirname "$0")
export PYTHONPATH=src
python src/ml/plot_svm.py $@
