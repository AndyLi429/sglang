cd /tmp/pd1228
export PYTHONPATH=$PWD:$PYTHONPATH HF_HUB_OFFLINE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export INPUT_LEN=$1 PREFIX_LEN=${PREFIX_LEN_OVERRIDE:-$(($1*$2/100/128*128))} OUTPUT_LEN=$3 CONCURRENCY=$4 REQUEST_COUNT=$(($4*6)) SALT=$5
ais_bench pdconfig.py --mode perf --num-warmups 0 --work-dir "$PWD/r$1-$4-$5" --debug "${@:6}"
