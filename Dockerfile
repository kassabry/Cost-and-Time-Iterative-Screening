# FROM continuumio/miniconda3:latest

# # Copy environment file
# COPY environment.yml .

# # Create conda environment and configure bash
# RUN conda env create -f environment.yml \
#     && echo -e "#! /bin/bash\n\n# script to activate the conda environment" > ~/.bashrc \
#     && echo "export PS1='Docker> '" >> ~/.bashrc \
#     && conda init bash \
#     && echo -e "\nconda activate discreteBO" >> ~/.bashrc \
#     && conda clean -a

# # Environment variables - BASH_ENV is the key for non-interactive shells
# ENV LC_ALL=en_US.utf-8
# ENV LANG=en_US.utf-8
# ENV BASH_ENV=~/.bashrc

# CMD ["/bin/bash"]

# FROM continuumio/miniconda3:latest

# COPY environment.yml .

# RUN conda env update --name base --file environment.yml --prune

FROM continuumio/miniconda3:latest
COPY environment.yml .
RUN conda env update --name base --file environment.yml && \
    conda clean -afy && \
    rm -rf /opt/conda/pkgs/* ~/.cache/pip

RUN echo "condor_user:x:24947:24947::/home/condor_user:/bin/bash" >> /etc/passwd

# FROM python:3.11-slim

# RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# CMD ["/bin/bash"]