# Replication image for "Sparse Variable Projection in Robotic Perception:
# Exploiting Separable Structure for Efficient Nonlinear Optimization" (ICRA 2026).
#
# Build (from the repository root; CPU only, about 5 minutes):
#   docker build -t varpro:demo .
#
# Quick demo (default): nine bundled data sets, five initialisations each, three
# formulations, one run at a time (7 to 10 minutes); compares with Table II of the paper
# and prints "[demo] RESULT: ...":
#   docker run --rm varpro:demo
#
# Unit tests of the repository:
#   docker run --rm varpro:demo bash /opt/varpro/docker/run_tests.sh
#
# Full table (24 bundled data sets plus the 17 SfM ones). Download the authors'
# sfm.zip from the folder in examples/data/sfm_data_link.txt, unzip it to <data>, then:
#   docker run --rm -v <data>/sfm:/sfm:ro -v <out>:/out varpro:demo \
#     python3 /opt/varpro/docker/run_benchmark.py --set all --jobs 3 --out /out/main
FROM ubuntu:22.04

ARG JOBS=2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake curl git \
      libblas-dev libeigen3-dev liblapack-dev libsuitesparse-dev python3 \
 && rm -rf /var/lib/apt/lists/*

# The submodules are declared with ssh URLs; fetch the pinned commits over https.
WORKDIR /opt/varpro
RUN git init -q libs/Optimization \
 && git -C libs/Optimization fetch -q --depth 1 https://github.com/alanpapalia/Optimization.git c3e4821754a0867f4767100b4a51039313d9cff0 \
 && git -C libs/Optimization checkout -q FETCH_HEAD \
 && git init -q libs/Preconditioners \
 && git -C libs/Preconditioners fetch -q --depth 1 https://github.com/david-m-rosen/Preconditioners.git 68a9d24fee8a24bf10920171033ceb7d09517f52 \
 && git -C libs/Preconditioners checkout -q FETCH_HEAD

# Range-aided SLAM initialisations used for the ICRA paper: they were replaced on
# master in May 2026 but remain in the history of the "robust" branch.
COPY docker/fetch_paper_inits.sh docker/
RUN bash docker/fetch_paper_inits.sh /opt/paper_inits

COPY CMakeLists.txt ./
COPY cmake cmake
COPY include include
COPY src src
COPY tests tests
COPY benchmarks benchmarks
COPY examples/cpp examples/cpp
# -march=native is the upstream default: build on the machine that runs the image.
RUN cmake -S . -B build && cmake --build build -j"${JOBS}"

COPY examples/config.json examples/config.json
COPY examples/data examples/data
COPY docker docker

# Several upstream programs have the authors' checkout path compiled in.
RUN mkdir -p /home/nikolas && ln -s /opt/varpro /home/nikolas/variable-projection \
 && useradd -m demo
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
USER demo
CMD ["python3", "/opt/varpro/docker/run_benchmark.py", "--set", "quick", "--jobs", "1"]
