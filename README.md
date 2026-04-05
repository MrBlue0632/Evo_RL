
# Evo-1: Lightweight Vision-Language-Action Model with Preserved Semantic Alignment [CVPR 2026]

[![Paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/abs/2511.04555)
[![HuggingFace Models](https://img.shields.io/badge/HuggingFace-Evo1_MetaWorld_Model-yellow)](https://huggingface.co/MINT-SJTU/Evo1_MetaWorld/tree/main)
[![HuggingFace Models](https://img.shields.io/badge/HuggingFace-Evo1_LIBERO_Model-yellow)](https://huggingface.co/MINT-SJTU/Evo1_LIBERO/tree/main)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset_MetaWorld-orange)](https://huggingface.co/datasets/MINT-SJTU/Evo1_MetaWorld_Dataset/tree/main)
[![Website](https://img.shields.io/badge/Github-Website-green)](https://mint-sjtu.github.io/Evo-1.io/)

> This codebase merges Evo-1 (original) and Evo_2 (enhanced LA2VLA variant) into a unified version.
> See [MERGE_REPORT.md](MERGE_REPORT.md) for details.

---

# Evo-1 LA2VLA Training Guide

请按照下面的部分进行训练：先根据Installation的指示安装Evo1的环境（若已装过，直接跳过即可），然后按照Training的步骤下载数据集，并开展训练。

## Installation

Prepare the environment for Evo-1

```bash
# Clone this repo
git clone https://github.com/t0mo0n/Evo1-LA2VLA.git

cd Evo-1/

# Create a Conda environment
conda create -n Evo1 python=3.10 -y

conda activate Evo1

# Install requirements
cd Evo_1

pip install -r requirements.txt

# You may need to reduce MAX_JOBS to suit your computer
# (!!! This is a critical step -- skipping it may cause lower success rate or unstable robot motion !!!)
MAX_JOBS=64 pip install -v flash-attn --no-build-isolation
```


## Training
### Step 1 数据集配置
#### Step1.1 下载数据集
首先, 需要下载用于预训练的数据集, 假设你初始在项目主目录下, 然后运行下面的指令下载数据集
```bash
mkdir Evo1_training_dataset/

cd Evo1_training_dataset/

GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/sixpigs1/libero_seg_clean

cd libero_seg_clean/

git lfs pull

cd ..

cd ..
```


#### Step 1.2 修改config配置文件
在这里我们已经提前帮忙完成了大部分的配置工作，你**只需要将`Evo_1/dataset/config.yaml`中相应的数据集的地址(`path`项)改为你真实下载数据集的地址.** 例如这个: [dataset_path](Evo_1/dataset/config.yaml#L11)

### Step 2 计算norm_stats
```bash

cd Evo_1/
python dataset/compute_normstats.py dataset/config.yaml --action_horizon 50
```
运行以上命令计算config中包括的数据集的统计信息, 包括max, min, q01, q99, mean, std.

如果运行上述代码时报OOM错误的情况, 这种时候可以改成运行另一个脚本:
```bash
cd Evo_1/
python dataset/compute_normstats_streaming.py dataset/config.yaml --action_horizon 50
```

### Step 3 Start Training
1. 首先修改数据集cache地址: [cache_dir](Evo_1/dataset/lerobot_dataset_pretrain_mp.py#L254). **根据你的需要修改地址即可**, 模型生成的数据cache会保存到那里去.
2. 保险起见, 在终端运行一遍
   ```bash
   accelerate config
   ```
   进行配置. 详细配置方法可以参考这个 [setup guide](deepspeed_setup_example.txt).
3. 然后启动训练, 训练分两阶段. 直接复制下方的指令运行即可. **不过需要修改`save_dir`为真实需要保存模型checkpoints到的地址**, 然后在stage 2时也需要**修改`--resume_path`为stage 1保存的模型权重的地址**.
4. 此外, 如果训练时使用的机器是多卡的, 则`--num_processes`选项也需要修改, 例如8卡机器需要修改`num_processes`为8.

> 注: 这里提供的指令是已经添加了视觉屏蔽且仅微调语言模型部分的. 即LA训练的指令.
#### Stage1:
```bash
conda activate Evo1

cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Evo1_la2vla_libero_only_stage1 --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 10000 --log_interval 10 --ckpt_interval 2500 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_action_head --disable_wandb --vision_masked --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage1
```

#### Stage2:
```bash
conda activate Evo1

cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Evo1_la2vla_libero_only_stage2 --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 5000 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_language_model --finetune_action_head --disable_wandb --vision_masked --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage2 --resume --resume_pretrain --resume_path /your/path/checkpoints/stage1/step_10000
```


#### (Optional) Resume
如果因为某些原因训练中断了, 需要恢复训练, 可以运行如下指令(以stage2为例). 核心区别就在于删除了`--resume_pretrain`, 并修改了`--resume_path`的路径. 示例如下：

```bash
accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Your_own_name --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 2500 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_language_model --finetune_action_head --disable_wandb --vision_masked --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/to/save/the/checkpoints/stage2 --resume  --resume_path /the/checkpoint/path/you/want/to/resume/from/step_20000
```

<br>

### Step 4 Finetune on LIBERO
本步骤使用标准 LIBERO 的 LeRobot 格式数据集进行微调。需要先跑通完整的1-3步骤, 然后拿Step 3 stage 2得到的模型检查点进行下面的微调步骤.

#### Step 4.1 下载标准 LIBERO 四个数据集
假设你当前在项目根目录下：

```bash
mkdir -p Evo1_training_dataset/libero_standard
cd Evo1_training_dataset/libero_standard

# 1) spatial
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot
cd libero_spatial_no_noops_1.0.0_lerobot
git lfs pull
cd ..

# 2) object
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot
cd libero_object_no_noops_1.0.0_lerobot
git lfs pull
cd ..

# 3) goal
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot
cd libero_goal_no_noops_1.0.0_lerobot
git lfs pull
cd ..

# 4) libero_10
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot
cd libero_10_no_noops_1.0.0_lerobot
git lfs pull
cd ../../..
```

#### Step 4.2 修改数据配置
编辑 `Evo_1/dataset/config.yaml`. 先整个文件替换为如下内容:
> 核心就是修改了一下 data_groups下面的键名. 如果你不想破坏原本的配置文件, 你也可以选择按照下面的内容, 仅修改datasets_manifiest, 并将原本的data_groups下的键名注释掉, 复制上新的键名.

```yaml
max_action_dim: 24
max_state_dim: 24
max_views: 3
normalization_type: bounds # options: bounds, normal, bounds_q99
datasets_manifiest: libero_4suite_only_standard.pkl # Example: dataset_manifest_eef_libero_10_lerobot21.pkl

data_groups:
  franka_ee_pose_delta:
    libero_10_no_noops_lerobot:
      path: /the/path/to/your/libero_10_dataset
      view_map:
        image_1: observation.images.image
        image_2: observation.images.wrist_image
      use_delta_action: False
      process_suite: franka_ee_pose

    libero_goal_no_noops_lerobot:
      path: /the/path/to/your/libero_goal_dataset
      view_map:
        image_1: observation.images.image
        image_2: observation.images.wrist_image
      use_delta_action: False
      process_suite: franka_ee_pose

    libero_object_no_noops_lerobot:
      path: /the/path/to/your/libero_object_dataset
      view_map:
        image_1: observation.images.image
        image_2: observation.images.wrist_image
      use_delta_action: False
      process_suite: franka_ee_pose

    libero_spatial_no_noops_lerobot:
      path: /the/path/to/your/libero_spatial_lerobot
      view_map:
        image_1: observation.images.image
        image_2: observation.images.wrist_image
      use_delta_action: False
      process_suite: franka_ee_pose
```
然后将四个数据集的 `path` 改成刚刚下载的新数据集的真实本地路径。方法与前面类似.


#### Step 4.3 计算 norm_stats
在 `Evo_1/` 目录下运行：

```bash
cd Evo_1/
python dataset/compute_normstats.py dataset/config.yaml --action_horizon 50
```

如果显存或内存不够，改用流式版本：

```bash
cd Evo_1/
python dataset/compute_normstats_streaming.py dataset/config.yaml --action_horizon 50
```

#### Step 4.4 启动 LIBERO 微调
训练方式和 Step 3 一致，不过这里直接进行第二阶段的训练即可. 你还是**需要修改下面命令中的 `resume_path` 和 `save_dir`**. `resume_path`就写在Step 3 stage 2中得到的最后那个模型检查点的地址.


```bash
conda activate Evo1
cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Evo1_la2vla_libero_only_finetune --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 5000 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_vlm --finetune_action_head --disable_wandb --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/la2vla_libero_only_finetune --resume --resume_pretrain --resume_path /your/path/checkpoints/libero_pretrain_ckpt/step_80000
```

> 多卡训练时请同步调整 `--num_processes`（例如 8 卡设为 8）。

<br>
完成以上4步以后就得到可用的最终模型检查点了.

----
**以下为本次实验暂时不需要的部分，仅保留以供未来可能的使用，跑代码时可以不用看后面的部分.**

## Simulation Benchmark

### Meta-World Benchmark

#### 1 Prepare the environment for Meta-World

```bash
conda create -n metaworld python=3.10 -y
conda activate metaworld
pip install mujoco
pip install metaworld
pip install websockets
pip install opencv-python
pip install packaging
pip install huggingface_hub
```

#### 2 Model Preparation

##### 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_MetaWorld --local-dir /path/to/save/checkpoint/
```


##### 2.2 Modify config

Modify checkpoint dir: [Evo1_server.py#L149](Evo_1/scripts/Evo1_server.py#L149)
(Optional) Modify server port: [Evo1_server.py#L152](Evo_1/scripts/Evo1_server.py#L152)
(Optional) Modify client port: [mt50_evo1_client_prompt.py#L40](MetaWorld_evaluation/mt50_evo1_client_prompt.py#L40)


#### 3 Run Meta-World Evaluation

```bash
# Terminal 1
conda activate Evo1

cd Evo_1

python scripts/Evo1_server.py
```

```bash
# Terminal 2
conda activate metaworld

cd MetaWorld_evaluation

python mt50_evo1_client_prompt.py
```

---

### LIBERO Benchmark

#### 1 Prepare the environment for LIBERO

```bash
conda create -n libero python=3.8.13 -y

conda activate libero

cd LIBERO_evaluation/

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git

cd LIBERO

pip install -r requirements.txt

pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113

pip install -e .

pip install websockets

pip install huggingface_hub
```

#### 2 Model Preparation

##### 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_LIBERO --local-dir /path/to/save/checkpoint/
```

##### 2.2 Modify config
Modify checkpoint dir: [Evo1_server.py#L149](Evo_1/scripts/Evo1_server.py#L149)
Modify ckpt name: [libero_client_4tasks.py#L24](LIBERO_evaluation/libero_client_4tasks.py#L24)
(Optional) Modify server port: [Evo1_server.py#L152](Evo_1/scripts/Evo1_server.py#L152)
(Optional) Modify client port: [libero_client_4tasks.py#L23](LIBERO_evaluation/libero_client_4tasks.py#L23)


#### 3 Run LIBERO Evaluation

```bash
# Terminal 1
conda activate Evo1

cd Evo_1

python scripts/Evo1_server.py
```

```bash
# Terminal 2
conda activate libero

cd LIBERO_evaluation

python libero_client_4tasks.py
```


## Inference

因为模型在动作空间上进行了修改, 所以在推理时也需要针对具体下游任务做一些微小的调整. 推理时
```bash
port = 9000

# Specialized for different downstream tasks
arm_key = "franka_ee_pose_delta" # Keep the same name as in your norm_stats.json, which is usually the same as the arm name in config.yaml
dataset_key = "libero_10_no_noops_lerobot"
```
其中arm_key和dataset_key需要与config.yaml文件里相应机械臂-数据集的键名保持一致. (这点很重要, 不然就会发生归一化的错误)

在下游任务的client脚本中也可能需要做一些修改. client发送和接收到的都是原始的state或action, 归一化和反归一化都发生在server中. 但是client收到的动作是相对动作空间中的动作, 因此, 如果数据集原本使用的是绝对动作空间中的动作, 就需要在client的脚本中增加一个逻辑: 把模型返回的相对动作通过累加法转换回绝对动作. 此外, 对ckpt_name和port进行的修改都和Evo1原版一致.

## Inference in Lerobot SO100/SO101

We add our policy in /so100_evo1/lerobot-main/src/lerobot/policies/evo1/

### Environment Setup for Collecting LeRobot v2.1 Data

The environment for data collection is different from the environment used for evaluation, because collecting demonstrations requires compatibility with the LeRobot v2.1 dataset format.
```bash
conda create -y -n lerobot python=3.10
conda activate lerobot
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout v0.3.2
pip install -e .
pip install -e ".[feetech]"
```

### Environment Setup for Evaluation
```bash
cd Evo_1/so100_evo1/
conda create -n Evo1_SO100 python=3.10
conda activate Evo1_SO100

# Install FlashAttention
wget https://ghproxy.net/https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
pip install flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl

# Install LeRobot
conda install ffmpeg -c conda-forge
cd lerobot-main
pip install -e.
pip install -e ".[feetech]"

cd Evo_1/so100_evo1/
export HF_LEROBOT_HOME="Adress of your own LEROBOT_HOME"
pip install transformers accelerate timm
```

### Run the Lerobot SO100/SO101

```bash
cd Evo-1/so100_evo1

lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACMXXXXXXX \
    --robot.id=your_so100_follower_arm_id \
    --robot.cameras="{ 
      front: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30},
      wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}
    }" \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/eval_evo1 \
    --dataset.single_task="prompt of your task" \
    --policy.path= /path/of/your/checkpoint/
```

## Citation
```bibtex
@article{lin2025evo,
  title={Evo-1: Lightweight Vision-Language-Action Model with Preserved Semantic Alignment},
  author={Lin, Tao and Zhong, Yilei and Du, Yuxin and Zhang, Jingjing and Liu, Jiting and Chen, Yinxinyu and Gu, Encheng and Liu, Ziyan and Cai, Hongyi and Zou, Yanwen and others},
  journal={arXiv preprint arXiv:2511.04555},
  year={2025}
}
```

## Contact

If you encounter any issues or have suggestions,
please open an issue or start a discussion on GitHub.
We sincerely welcome your feedback and contributions.
