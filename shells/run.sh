#!/bin/bash
#SBATCH -J async_rl
#SBATCH -o slurm_logs/job_async-%j.log
#SBATCH -e slurm_logs/job_async-%j.err
#SBATCH -p GPU-8A100
#SBATCH -N 1 -n 32
#SBATCH --gres=gpu:4
#SBATCH --qos=gpu_8a100

echo "=== SLURM Job Info ==="
echo "Job ID : $SLURM_JOB_ID"
echo "Node List : ${SLURM_JOB_NODELIST:-NotAssigned}"
echo "Allocated CPU: $SLURM_CPUS_ON_NODE"
echo "Allocated GPU: ${SLURM_GPUS:-0}"
# # 显示 SLURM 分配的实际 GPU ID
# if [ -n "$SLURM_JOB_GPUS" ]; then
#     echo "Allocated GPU IDs: $SLURM_JOB_GPUS"
#     echo "Number of GPUs: $(echo $SLURM_JOB_GPUS | tr ',' '\n' | wc -l)"
# else
#     echo "No GPUs allocated (check --gres=gpu:X)"
# fi

echo Time is `date`
if [ -n "$SLURM_JOB_NODELIST" ]; then
echo "Assigned Node: $(scontrol show hostnames $SLURM_JOB_NODELIST)"
else
echo "Assigned Node: $(hostname)"
fi

# Load necessary modules you use
. /etc/profile.d/modules.sh
module load cuda/12.4
module load cudnn/9.7.1.26/cuda12
module load anaconda/3/24.06

# Activate env
source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate verl
# ======= 旧版环境 =========
conda activate verl-old

unset ROCR_VISIBLE_DEVICES
# 禁用 vLLM 的 HTTP 服务自动启动
export VLLM_DISABLE_LOGGING=1
export VLLM_NO_USAGE_STATS=1

# 设置 NCCL 超时（单位秒）
export NCCL_TIMEOUT=1200
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# 指定 GPU 型号（避免混合卡型）
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 根据实际 GPU ID 调整
export TORCH_CUDA_ARCH_LIST="8.0"

# Show ray debug messages
export RAY_BACKEND_LOG_LEVEL=debug
export RAY_EVENT_LOG_LEVEL=debug
export RAY_DEDUP_LOGS=0
export TORCH_NCCL_TRACE_BUFFER_SIZE=1024
ray stop

# --- 分布式通信（关键！）---
export MASTER_ADDR=$(hostname)
# export MASTER_PORT=$((20000 + SLURM_JOB_ID % 40000))  # 避免端口冲突
export MASTER_PORT=$(shuf -i 20000-60000 -n 1)
# export WORLD_SIZE=4
# export RANK=0
# export LOCAL_WORLD_SIZE=4
# export LOCAL_RANK=0

# --- NCCL 优化 ---
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_SOCKET_IFNAME=^lo,docker0
export NCCL_DEBUG=INFO

# Isolate ray sessions to avoid confliction
# export RAY_TMPDIR=$HOME/ray_tmp_$$
export RAY_TMPDIR=/tmp/ray_$$
mkdir -p $RAY_TMPDIR

# Go to your workspace
# cd /home/jwangxgroup/ldpan/verl-main/recipe/async_replay
# ========= 新版路径 ===========
# cd /home/jwangxgroup/ldpan/verl-main
# echo "Changing directory to: /home/jwangxgroup/ldpan/verl-main"
# ========= 旧版路径 ===========
cd /home/jwangxgroup/ldpan/verl-old/verl-0.6.0
echo "Changing directory to: /home/jwangxgroup/ldpan/verl-old/verl-0.6.0"

echo "=== GPU Visibility Check ==="
nvidia-smi
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
# Increase MAX_THREAD_NUM
ulimit -u 65535

# =============== 启动训练 ===============
echo "=== 开始训练 ==="
# bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_lighteval_fsdp2_1_1_replay_4_pmis_sg.sh
# bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/ppo_qwen3_1.7b_lighteval_decoupled.sh
echo "=== Starting training sequence in background ==="
{
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_1.7b_lighteval_fsdp2_1_1_replay_4_pmis_sg.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_1.7b_lighteval_fsdp2_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_1.7b_lighteval_fsdp2_sync.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/ppo_qwen3_1.7b_lighteval_cispo.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/ppo_qwen3_1.7b_lighteval_decoupled.sh

  bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_lighteval_fsdp2_1_1_replay_4_pmis_sg.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_lighteval_fsdp2_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_lighteval_fsdp2_sync.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/ppo_qwen3_4b_lighteval_cispo.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/ppo_qwen3_4b_lighteval_decoupled.sh

  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/aime/one_step_off_grpo_1.7b_aime_fsdp2_1_1_replay_pmis_sg.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/aime/one_step_off_grpo_1.7b_aime_fsdp2_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/aime/one_step_off_grpo_1.7b_aime_fsdp2_sync.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/aime/one_step_off_grpo_4b_aime_fsdp2_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/aime/one_step_off_grpo_4b_aime_fsdp2_sync.sh

  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/livecodebench/one_step_off_grpo_1.7b_livecodebench_fsdp2_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/livecodebench/one_step_off_grpo_1.7b_livecodebench_fsdp2_sync.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/livecodebench/one_step_off_grpo_4b_livecodebench_fsdp2_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/livecodebench/one_step_off_grpo_4b_livecodebench_fsdp2_sync.sh
  
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_1.7b_gsm8k_fsdp2_1_1_replay_4_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_1.7b_gsm8k_fsdp2_1_1_replay_4_decoupled.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_1.7b_gsm8k_fsdp2_1_1_replay_4_pmis_sg.sh

  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_gsm8k_fsdp2_1_1_replay_4_async.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_gsm8k_fsdp2_1_1_replay_4_decoupled.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/one_step_off_grpo_4b_gsm8k_fsdp2_1_1_replay_4_pmis_sg.sh

  # ======== rebuttal ========
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_4b_aime_cispo_low1_high4.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_4b_aime_cispo_low4_high1.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_4b_livecodebench_cispo_low1_high4.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_4b_livecodebench_cispo_low4_high1.sh

  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_DeepSeek_7b_aime_pmis_sg.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_DeepSeek_7b_aime_sync.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_DeepSeek_7b_livecodebench_pmis_sg.sh
  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_DeepSeek_7b_livecodebench_sync.sh

  # bash /home/jwangxgroup/ldpan/verl-old/verl-0.6.0/shells/rebuttal/one_step_off_grpo_4b_aime_pmis_sg_k8.sh

  echo "[$(date)] All experiments finished!"
} > run_all_$(date +%Y%m%d_%H%M%S).log 2>&1