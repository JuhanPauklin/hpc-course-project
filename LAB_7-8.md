# Parallel/GPU computing lab

This lab is the real-world extension of Lab 4 (Running jobs). There, you learned how to request resources and used a simple dummy example — matrix multiplication — to see how threading, multiprocessing, and GPU offload behave when you scale them. Here you repeat that same workflow, but with **real software**: a package that you actually intend to use for your research.

Many of you likely already have an idea of what you want to use HPC for. If you already know the software you intend to use, that is great. However, if you have a broad idea, this lab could be even more beneficial as you can investigate different tools for your needs. The aim of this lab is to help you better understand the software that you are going to use for your research, learn how to run it, and eventually learn how to run it well.

The software you choose needs to support parallelism (threads or multiple processes) or to be executable on GPUs! Note that if you pick the GPU route, you are required to parallelize your work across **at least two GPUs**. If you're having a hard time choosing software to analyze, there is a list of well-known HPC software at the bottom of the page that you could pick from.

**If the software you have in mind is not listed at the bottom of this page, ask the course team whether it is suitable before starting your work — through Slack, at the labs, or by email to mihkel.tiks@ut.ee.**

It should be possible to answer all of these questions using the documentation of the software. Many computing centers provide additional information on how to use different software packages. Searching Google for "\<Software name\> Slurm" often finds these pages, which can be decent guidelines for initial configurations.

Answer with specifics — names, values, links. A bare "yes" is not an answer ("no" is sometimes applicable). Where a question gives examples, give *your* concrete values.

Feel free to ask questions in Slack if you get stuck, especially on the execution part.

## 1. Software profile

**a.** Username on Rocket: hpc_jpauklin

**b.** Name of software: PyTorch

**c.** Repository / distribution website (GitHub, homepage, etc.): https://github.com/JuhanPauklin/hpc-course-project

**d.** Website for documentation: https://docs.pytorch.org/docs/2.14/index.html

**e.** Briefly describe what problem it solves (1-2 sentences): PyTorch is a machine-learning framework for building and training neural networks, with optimized tensor computation. In this project, I used it to train a Vision Transformer to classify CIFAR-10 images.

**f.** How do you get it running on Rocket — an existing module, a container, or building it yourself? Give the specifics (module name, container image, or build system), list its main dependencies, and name the programming languages it is implemented in.

Answer: I created a Conda environment at hpc-course-project/projectenv using Python 3.12.3, then installed PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126, and python-hostlist for Slurm host-list handling. PyTorch is implemented primarily in Python and C++.

## 2. Choose your path

**a.** What kind of parallelism does your workload have (for example, a lot of small independent calculations, one large simulation that does not fit into a single machine, or data-parallel training on batches), and how does the software achieve it — how is the problem split so that many components can work on it at the same time (for example, splitting the data into chunks, decomposing a simulation grid into domains, or running independent tasks concurrently)? This is a general question: the answer is not always simple and the documentation does not always spell it out, but try to answer it as best you can.

Answer: This is data-parallel training. Each process has a replica of the ViT-B/32 model and trains on a different partition of each CIFAR-10 epoch, assigned by DistributedSampler. DistributedDataParallel synchronizes gradients so the model replicas stay in step.

**b.** Which method do you plan to use for your runs: **threading**, **multiprocessing**, or **GPUs**?

Answer: GPUs, using PyTorch DistributedDataParallel with one process per GPU.

**c.** Which of the other two did you consider, and why did you reject them (1-2 sentences)?

Answer: I chose GPU acceleration because the model's tensor operations can run on CUDA. CPU threading or general multiprocessing is not the approach used for this. Why I chose transformer training, is because it is related to my other courses and I'm interested in using the best approach in doing so.

## 3. Deep dive on your path

Only answer the subsection matching your choice in 2.b.

### Threading (shared memory)

**a.** What threading backend does the software use (for example, OpenMP, POSIX threads, TBB)? Is the thread count user-controllable? Name the exact setting or environment variable (for example, `$OMP_NUM_THREADS`) that controls it.

**b.** How does your thread count relate to the cores you request from Slurm (`--cpus-per-task`)? What do you expect to happen if the two do not match?

### Multiprocessing (distributed memory)

**a.** What is the communication layer between the processes (for example, MPI, Ray, Dask)? What counts as one "task"/rank/process in this software?

**b.** How do you control the number of processes (for example, `--ntasks`, `--nodes`), and how is the software launched across them (for example, `mpirun`, `srun`, `torchrun`)?

**c.** Does the documentation mention or recommend a specific interconnect (for example, InfiniBand)?

### GPUs

**a.** Which GPU platforms does the software support — CUDA (NVIDIA) only, or also ROCm (AMD) and others? Which of these can you use on Rocket's GPU nodes?

Answer: PyTorch offers CUDA builds for NVIDIA GPUs and ROCm builds for AMD GPUs (as well as CPU support). Rocket's GPU nodes are NVIDIA; these runs used Tesla V100 GPUs with the CUDA 12.6 build of PyTorch.

**b.** How do you select how many and which GPUs the software uses (for example, `CUDA_VISIBLE_DEVICES`, Slurm `--gres`)?

Answer: Slurm allocates the count and type with `--gres=gpu:tesla:<count>`; these runs also set `--ntasks` to the GPU count on one node. Slurm exposes the allocated devices through `CUDA_VISIBLE_DEVICES`, and each process selects its local GPU using its rank.

**c.** **Required:** you must run on **at least two GPUs**. Which multi-GPU pattern do you plan to use?

1. multiple GPUs in one process,
2. one GPU per process (multiprocessing with GPUs).

Describe how your chosen pattern is set up and launched.

Answer: Pattern 2: one process per GPU using `DistributedDataParallel`. I launch the processes with `srun`, with one task per allocated GPU. `DistributedEnviron` reads Slurm's rank and node-list variables to set up the distributed environment; `DistributedSampler` divides the CIFAR-10 training data among the processes.

**d.** Verify your setup: start an interactive session inside your running job (for example, `srun --jobid=<jobid> --pty bash`) and run `nvidia-smi`. Attach a screenshot of the output showing **both GPUs in use** by your job.

The screenshot is located at path: 

/gpfs/space/projects/hpc-course/hpc_jpauklin/lab78/hpc-course-project/Screenshot 2026-12-18 133514.png

**e.** How do your processes/GPUs communicate (for example, NCCL, MPI)?

Answer: The training script uses the NCCL backend for PyTorch distributed communication and gradient synchronization. `python-hostlist` expands Slurm's node list so `DistributedEnviron` can set `MASTER_ADDR`; it also sets `MASTER_PORT` to `39591`.

**f.** Which performance-relevant settings matter for your setup? Be specific about:

- how many CPU cores you request per GPU (the `--cpus-per-task` to GPU ratio) and why,
- the workload size per GPU (for example, batch size, problem size),
- any other settings or environment variables needed for the communication (for example, NCCL, MPI).

Answer: I requested 8 CPU cores per GPU (`--cpus-per-task=8` for each one-GPU task) and 16 GB of host memory per GPU. 

The global batch size remained 64 in every run, giving local batch sizes of 64, 32, and 16 for 1, 2, and 4 GPUs. Each run trained ViT-B/32 for 10 epochs on the 50,000-image CIFAR-10 training split which equals 500,000 processed samples. 

`OMP_NUM_THREADS` is set to the allocated CPUs per task; multi-GPU communication uses NCCL, with Slurm rank/rendezvous values prepared by `DistributedEnviron`.

## 4. The experiment

**a.** Tutorials, example scripts, or user communities you relied on (insert links):

PyTorch on Rocket https://docs.hpc.ut.ee/public/cluster/AI_examples/PyTorch_gpu/

Vision transformers https://docs.pytorch.org/vision/0.28/models/vision_transformer.html

Multi GPU training with DDP https://docs.pytorch.org/tutorials/beginner/ddp_series_multigpu.html

How to Use Multiple GPUs in PyTorch https://www.geeksforgeeks.org/deep-learning/how-to-use-multiple-gpus-in-pytorch/

**b.** Path to batch script:

/gpfs/space/projects/hpc-course/hpc_jpauklin/lab78/hpc-course-project/scripts/train_vit.sbatch

**c.** JobID(s) of successful runs: 4467602 (1 GPU), 4468221 (2 GPUs), and 4468224 (4 GPUs).

**d.** Path to the output of the run:

Slurm logs: `/gpfs/space/projects/hpc-course/hpc_jpauklin/lab78/hpc-course-project/outputs/job_outputs/` (for example, `vit-b32-2gpu-4468221.out`). 

JSON metrics and model checkpoints are in `/gpfs/space/projects/hpc-course/hpc_jpauklin/lab78/hpc-course-project/outputs/models/`.

**e.** Path to data:

/gpfs/space/projects/hpc-course/hpc_jpauklin/lab78/hpc-course-project/data

**f.** Find or synthesize a workload that takes a measurable amount of time (at least a few minutes), and keep it identical across runs. Run your software **at least 3 times, doubling the relevant resource each time**:

- threading → double `--cpus-per-task`,
- multiprocessing → double `--ntasks` (or `--nodes`),
- GPUs → double the number of GPUs. GPU count is the **only** scaling axis you may change — keep the workload identical between runs, and keep the other resources (CPU cores, memory) proportional to the 1-GPU baseline. A single-GPU baseline run is allowed for the speedup calculation, but your parallel setup must still use at least two GPUs.

**g.** Record your runs in the table below (define one throughput metric, such as elements per second, and use it in every row), then fill in the speedup S(N) = T(1)/T(N) and the parallel efficiency E(N) = S(N)/N for each doubling. Did the performance double every time? If not, explain the most likely limiting factor (such as the serial part of the code, communication overhead, or memory bandwidth).

| Run | Resources requested (GPUs/tasks; CPUs; memory) | Wall time (training time) | Throughput (samples/second) | Speedup S(N) | Efficiency E(N) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 (Job 4467602) | 1 GPU/task; 8 CPUs; 16 GB | 2491.56 s | 200.68 | 1.00 | 100% |
| 2 (Job 4468221) | 2 GPUs/tasks; 16 CPUs; 32 GB | 1051.95 s | 475.31 | 2.37 | 118.4% |
| 3 (Job 4468224) | 4 GPUs/tasks; 32 CPUs; 64 GB | 835.78 s | 598.24 | 2.98 | 74.5% |

Run 1 is the baseline, so its speedup is 1 and its efficiency is 100%.

Answer: Performance did not double at every step. The 2-GPU run's speedup was over two times that of the baseline, but it should be treated cautiously: this was one run and the jobs ran on different nodes. 

The 4-GPU run reached 2.98x the 1-GPU throughput (74.5% efficiency), not 4x. 

Gradient communication, data loading, and other fixed work limit scaling.

## 5. Reflection

**a.** What was the biggest challenge for you?

The biggest challenge was actually setting up the conda environment and resolving dependencies. I initially installed torch version that did not include kernels for the Tesla V100 GPUs. There were also some other issues with pip since the HPC documentation for running PyTorch on Rocket had 
```bash
module load py-pip/23.0
pip install torch torchvision torchaudio python-hostlist
```
But the pip version did not work in my used python version 3.12 (That old pip crashes at startup because it references pkgutil.ImpImporter, which Python 3.12 removed). Learned not to follow tutorials blindly.

The documentation mentioned a container, Singularity. In hindsight I wish I would have simply used that. 

**b.** What was the most important thing you learned?

Using more GPUs has noticeably diminishing returns efficiency wise - while using 2 GPUs instead of 1 more than halved the training time, the use of 4 can not be justified for this sort of task. You shouldn't blindly scale up hoping for improved results, but note the actual performance benefit.

## List of well-known HPC software for analysis

The course team can help you most with PyTorch and TensorFlow.

Some other popular options, which might be difficult if you don't know anything about them, are GROMACS, OpenFOAM, LAMMPS, MATLAB, VASP, and parallel processing packages for R (or any other language).
