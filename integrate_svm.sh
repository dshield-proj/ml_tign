#!/usr/bin/env bash
if [[ $# -lt 2 || $# -gt 3 ]]
  then
     echo usage: $0 job_id wrfinput_path [wrfoutput_path]
     exit 1
fi
cd $(dirname "$0")
export PYTHONPATH=src
python src/ml/integrate_svm.py $@
