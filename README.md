
# Evo-1 LA2VLA

[![📄 Paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/abs/2511.04555)  

[![🤗 HuggingFace Models](https://img.shields.io/badge/HuggingFace-Evo1_MetaWorld_Model-yellow)](https://huggingface.co/MINT-SJTU/Evo1_MetaWorld/tree/main)  

[![🤗 HuggingFace Models](https://img.shields.io/badge/HuggingFace-Evo1_LIBERO_Model-yellow)](https://huggingface.co/MINT-SJTU/Evo1_LIBERO/tree/main) 

[![📦 Dataset](https://img.shields.io/badge/HuggingFace-Dataset_MetaWorld-orange)](https://huggingface.co/datasets/MINT-SJTU/Evo1_MetaWorld_Dataset/tree/main)  


[![🌍 Website](https://img.shields.io/badge/Github-Website-green)](https://mint-sjtu.github.io/Evo-1.io/)  
  

请按照下面的部分进行训练：先根据Installation的指示安装Evo1的环境（若已装过，直接跳过即可），然后按照Training的步骤下载数据集，并开展训练。

## ⚙️ Installation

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
# (!!! This is a critical step — skipping it may cause lower success rate or unstable robot motion !!!)
MAX_JOBS=64 pip install -v flash-attn --no-build-isolation
```


## 🧠 Training
### Step 1 数据集配置
#### Step1.1 下载数据集
首先, 需要下载用于预训练的数据集, 假设你初始在项目主目录下, 然后运行相应指令:
```bash
mkdir Evo1_training_dataset/

cd Evo1_training_dataset/

GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/MINT-SJTU/Evo1_MetaWorld_Dataset

cd Evo1_MetaWorld_Dataset/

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
3. 然后启动训练, 训练分两阶段. 直接复制下方的指令运行即可. **不过要修改`save_dir`为真实需要保存到的地址**.

#### Stage1:
```bash
conda activate Evo1

cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Evo1_la2vla_libero_only_stage1 --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 10000 --log_interval 10 --ckpt_interval 2500 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_action_head --disable_wandb --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage1
```

#### Stage2:
```bash
conda activate Evo1

cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Evo1_la2vla_libero_only_stage2 --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 5000 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_vlm --finetune_action_head --disable_wandb --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage2 --resume --resume_pretrain --resume_path /your/path/checkpoints/stage1/step_10000
```


#### (Optional) Resume
如果因为某些原因训练中断了, 需要恢复训练, 可以运行如下指令(以stage2为例). 核心区别就在于删除了`--resume_pretrain`, 并修改了`--resume_path`的路径. 示例如下：

```bash
accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --run_name Your_own_name --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 2500 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_vlm --finetune_action_head --disable_wandb --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/to/save/the/checkpoints/stage2 --resume  --resume_path /the/checkpoint/path/you/want/to/resume/from/step_20000
```

<br>


----
**以下为本次实验暂时不需要的部分，仅保留以供未来可能的使用，跑代码时可以不用看后面的部分.**

##  Simulation Benchmark

### 🧪 Meta-World Benchmark

### 1 Prepare the environment for Meta-World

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

### 2 Model Preparation

### 📥 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_MetaWorld --local-dir /path/to/save/checkpoint/
```


### ✏️ 2.2 Modify config

Modify checkpoint dir: [Evo1_server.py#L149](Evo_1/scripts/Evo1_server.py#L149)  
(Optional) Modify server port: [Evo1_server.py#L152](Evo_1/scripts/Evo1_server.py#L152)  
(Optional) Modify client port: [mt50_evo1_client_prompt.py#L40](MetaWorld_evaluation/mt50_evo1_client_prompt.py#L40)


### 3️⃣ Run Meta-World Evaluation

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

### 🧪 LIBERO Benchmark

### 1️⃣ Prepare the environment for LIBERO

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

### 2️⃣ Model Preparation

### 📥 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_LIBERO --local-dir /path/to/save/checkpoint/
```



### ✏️ 2.2 Modify config
Modify checkpoint dir: [Evo1_server.py#L149](Evo_1/scripts/Evo1_server.py#L149)  
Modify ckpt name: [libero_client_4tasks.py#L24](LIBERO_evaluation/libero_client_4tasks.py#L24)  
(Optional) Modify server port: [Evo1_server.py#L152](Evo_1/scripts/Evo1_server.py#L152)  
(Optional) Modify client port: [libero_client_4tasks.py#L23](LIBERO_evaluation/libero_client_4tasks.py#L23)  


#### 3️⃣ Run LIBERO Evaluation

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


Step 5 Inference
因为模型在动作空间上进行了修改, 所以在推理时也需要针对具体下游任务做一些微小的调整. 推理时  
```bash
port = 9000

# Specialized for different downstream tasks
arm_key = "franka_ee_pose_delta" # Keep the same name as in your norm_stats.json, which is usually the same as the arm name in config.yaml
dataset_key = "libero_10_no_noops_lerobot"
```
其中arm_key和dataset_key需要与config.yaml文件里相应机械臂-数据集的键名保持一致. (这点很重要, 不然就会发生归一化的错误)

在下游任务的client脚本中也可能需要做一些修改. client发送和接收到的都是原始的state或action, 归一化和反归一化都发生在server中. 但是client收到的动作是相对动作空间中的动作, 因此, 如果数据集原本使用的是绝对动作空间中的动作, 就需要在client的脚本中增加一个逻辑: 把模型返回的相对动作通过累加法转换回绝对动作. 此外, 对ckpt_name和port进行的修改都和Evo1原版一致.