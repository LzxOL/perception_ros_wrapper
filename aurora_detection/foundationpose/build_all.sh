DIR=$(pwd)

# Check if pybind11 is installed via pip, install if not present
python -c "import pybind11" 2>/dev/null || pip install pybind11

cd $DIR/mycpp/ && mkdir -p build && cd build && cmake .. -DPYTHON_EXECUTABLE=$(which python) && make -j11
# cd /kaolin && rm -rf build *egg* && pip install -e .
# cd $DIR/bundlesdf/mycuda && rm -rf build *egg* && pip install -e .

cd ${DIR}
