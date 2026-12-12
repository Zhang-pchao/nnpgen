#!/bin/bash
#SBATCH -N {nodes}
#SBATCH -n {ntasks}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH -t {walltime}
#SBATCH --gpus-per-node={gpus_per_node}
#SBATCH --job-name={job_name}

set -euo pipefail

cd {frame_dir_shell}

MPS_MAP="${{NNPGEN_MPS_MAP:-}}"
if [ -n "$MPS_MAP" ] && [ -f "$MPS_MAP" ]; then
  source "$MPS_MAP"
fi

CONDA_ENV={conda_env_shell}
if [ -n "$CONDA_ENV" ]; then
  eval "$(conda shell.bash hook)"
  conda activate "$CONDA_ENV"
fi

export OMP_NUM_THREADS={omp_num_threads}

{python_exe_shell} -m nnpgen.md.mace \
  --input {input_xyz_shell} \
  --output-xyz {output_xyz_shell} \
  --final-xyz {final_xyz_shell} \
  --final-poscar {final_poscar_shell} \
  --steps {steps} \
  --temperature {temperature} \
  --timestep-fs {timestep_fs} \
  --friction {friction} \
  --interval {interval} \
  --device {device} \
  --model-path {model_path_shell}
