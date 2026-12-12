#!/bin/bash
#SBATCH -N {nodes}
#SBATCH -n {ntasks}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --partition={partition}
#SBATCH --qos={qos}
#SBATCH -t {walltime}
#SBATCH --job-name={job_name}

set -euo pipefail

cd {project_root_shell}

CONDA_ENV={conda_env_shell}
if [ -n "$CONDA_ENV" ]; then
  eval "$(conda shell.bash hook)"
  conda activate "$CONDA_ENV"
fi

export OMP_NUM_THREADS={omp_num_threads}

{python_exe_shell} -m nnpgen.md.postprocess \
  --frame-dir {frame_dir_shell} \
  --frame-info {frame_info_path_shell} \
  --frame-record {frame_record_path_shell} \
  --pooled-poscar-path {pooled_poscar_path_shell} \
  --lightweight-poscar-only {lightweight_poscar_only} \
  --cleanup-frame-dir {cleanup_frame_dir} \
  --delete-trajectory {delete_trajectory} \
  --delete-initial {delete_initial} \
  --delete-slurm-logs {delete_slurm_logs}
