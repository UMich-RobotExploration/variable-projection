# GTSAM baseline of Table II (repository UMich-RobotExploration/varProj-gtsam).
#
# Build after the main image (about 12 minutes with two jobs):
#   docker build -t varpro:demo . && docker build -t varpro:gtsam --build-arg BASE=varpro:demo docker/gtsam
# Run (results of the three other formulations must be in <out>/main):
#   docker run --rm -v <data>/sfm:/sfm:ro -v <out>:/out varpro:gtsam \
#     python3 /opt/gtsam_baseline/run_gtsam.py --compare /out/main --out /out/gtsam
ARG BASE=varpro:demo
FROM ${BASE}
USER root
ARG JOBS=2
RUN apt-get update \
 && apt-get install -y --no-install-recommends libboost-all-dev libgoogle-perftools-dev libtbb-dev \
 && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch 4.3a0 https://github.com/borglab/gtsam.git /opt/gtsam \
 && cmake -S /opt/gtsam -B /opt/gtsam/build -DCMAKE_BUILD_TYPE=Release \
      -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_TIMING_ALWAYS=OFF \
      -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
 && cmake --build /opt/gtsam/build -j"${JOBS}" \
 && cmake --install /opt/gtsam/build && ldconfig
# Changes: results go to /opt/gtsam_results instead of the authors' home folder, and
# the wall-time limit is 100 s, as for the other solvers, instead of 20 s. GTSAM exports
# -Werror to this project, which has warnings: set the options to -Wall. Both builds need the
# same -march (different Eigen alignment otherwise: "double free or corruption").
RUN git clone -q --filter=blob:none --no-checkout https://github.com/UMich-RobotExploration/varProj-gtsam.git /opt/varProj-gtsam \
 && git -C /opt/varProj-gtsam sparse-checkout init --cone \
 && git -C /opt/varProj-gtsam sparse-checkout set cpp Preconditioners \
 && git -C /opt/varProj-gtsam checkout -q 64381e7 \
 && sed -i -e 's#/home/alan/varProj-gtsam/data/#/opt/gtsam_results/#' -e 's/count() > 20)/count() > 100)/' \
      /opt/varProj-gtsam/cpp/examples/RASLAM_example.cpp \
      /opt/varProj-gtsam/cpp/examples/SNL_example.cpp \
      /opt/varProj-gtsam/cpp/examples/BA_example.cpp \
 && cmake -S /opt/varProj-gtsam -B /opt/varProj-gtsam/build -DGTSAM_COMPILE_OPTIONS_PRIVATE_COMMON=-Wall \
      -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
 && cmake --build /opt/varProj-gtsam/build -j"${JOBS}" --target RASLAM_example SNL_example BA_example \
 && mkdir -p /opt/gtsam_results && chown demo /opt/gtsam_results
COPY run_gtsam.py /opt/gtsam_baseline/run_gtsam.py
USER demo
CMD ["python3", "/opt/gtsam_baseline/run_gtsam.py"]
