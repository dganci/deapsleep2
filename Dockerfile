# The image the GUI runs in, and the one an archive of this work can be rebuilt
# from.
#
# Not -slim. The official python:*-slim images build their interpreter without
# tk, so `import tkinter` fails in them - and the GUI is the whole reason this
# file exists. Installing tk-dev afterwards, which is what this used to do, does
# not help twice over: tk-dev is the C headers rather than the module, and the
# interpreter it would have to be compiled into is the one at /usr/local that
# apt does not manage. The full image ships tkinter, and the check below makes
# that a fact of the build rather than a hope.
FROM python:3.13

WORKDIR /deapsleep

COPY requirements.txt .

RUN apt-get update && \
    apt-get install -y \
        build-essential \
        gcc \
        g++ \
        python3-dev \
        git \
        wget \
        unzip \
        meson \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

# The one thing this image is built for. Failing here costs a minute; failing at
# `docker compose run` costs it in front of whoever you are showing it to.
RUN python -c "import tkinter" || ( \
        echo 'This image cannot import tkinter, so app/start.py will not run.' && \
        echo 'The base image must be one that ships it - python:3.13, not' && \
        echo 'python:3.13-slim - because tk cannot be added to an interpreter' && \
        echo 'that was built without it by installing a Debian package.' && \
        false )

# The source, so the image is something that can be run and archived on its own.
# Without this the image held requirements and nothing else, and worked only
# because docker-compose bind-mounts the working tree over /deapsleep: `docker
# build . && docker run` produced a container with no code in it. .dockerignore
# has been sitting here the whole time, written for a COPY that was not.
COPY . .

ENV PYTHONPATH=/deapsleep

CMD ["python", "app/start.py"]
