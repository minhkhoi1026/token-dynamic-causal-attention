# GraphSMoE

Graph-based Mixture of Experts implementation.

## Installation

This package requires Python 3.9 and PyTorch 2.3.1 or later. You can install it using pip:

```bash
# Clone the repository
git clone https://github.com/minhkhoi1026/graphsmoe.git
cd graphsmoe

# Install the package
pip install -e .
```

## Usage

```python
import graphsmoe

# Your code here
```

## License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

### Prerequisites

```bash
$ conda install pytorch=2.3.1 torchvision=0.18.1 torchaudio=2.3.1 -c pytorch
$ python -c 'import torch; print(torch.__version__); print(torch.cuda.nccl.version())'
2.3.1
(2, 20, 5)  
$ conda install conda-forge::nccl=2.20.5.1
$ conda install ninja dm-tree tqdm wandb torchmetrics=1.3.1 regex -c conda-forge
$ git clone https://github.com/laekov/fastmoe.git
$ cd fastmoe
$ python setup.py install
```

Edit the `setup.py` file before `python setup.py install` to include these three lines right after package importing:
```python 
cxx_flags = ['-I /home/khoinnm1/miniconda3/envs/nfmoe/include'] # replace with your right nccl include (nccl.h) path
lib_dirs = ['/home/khoinnm1/miniconda3/envs/nfmoe/lib'] # replace with your right nccl lib (lib.nccl.so) path
ext_libs = ['nccl']

# include lib_dirs into CUDAExtension
setuptools.setup(
        name='fastmoe',
        version='1.1.0',
        description='An efficient Mixture-of-Experts system for PyTorch',
        author=', '.join(authors),
        author_email='hja20@mails.tsinghua.edu.cn',
        license='Apache-2',
        url='https://github.com/laekov/fastmoe',
        packages=['fmoe', 'fmoe.megatron', 'fmoe.gates', 'fmoe.fastermoe'],
        ext_modules=[
            CUDAExtension(
                name='fmoe_cuda', 
                sources=[
                    'cuda/stream_manager.cpp',
                    'cuda/local_exchange.cu',
                    'cuda/balancing.cu',
                    'cuda/global_exchange.cpp',
                    'cuda/parallel_linear.cu',
                    'cuda/fmoe_cuda.cpp',
                    'cuda/fastermoe/smart_schedule.cpp',
                    ],
                define_macros=define_macros,
                extra_compile_args={
                    'cxx': cxx_flags,
                    'nvcc': cxx_flags
                    },
                libraries=ext_libs,
                library_dirs=lib_dirs # this is change
                )
            ],
        cmdclass={
            'build_ext': BuildExtension
        })
```

### Usage

#### Prepare WikiText-103 Datasets: 

- Download the WikiText-103 dataset from [here](https://github.com/laekov/fastmoe/blob/master/examples/transformer-xl/scripts/getdata.sh), then change bash scripts based on your local data paths.
```bash
data_directory/
    └── wikitext-103
        ├── test.txt
        ├── train.txt
        └── valid.txt
```

#### Wandb support:
- Add these flags to bash script with your project and job name
``` # Wandb: 
--wandb 
--project-name test 
--job-name test 
```


