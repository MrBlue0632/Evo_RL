#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import numpy as np

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy_config
from lerobot.scripts.lerobot_train import train

DUMMY_REPO_ID = "dummy/repo"
DUMMY_STATE_DIM = 6
DUMMY_ACTION_DIM = 6
IMAGE_SIZE = 84


def _create_dummy_dataset(root: Path) -> Path:
    features = {
        "action": {"dtype": "float32", "shape": (DUMMY_ACTION_DIM,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (DUMMY_STATE_DIM,), "names": None},
        "observation.images.main": {
            "dtype": "image",
            "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
            "names": ["height", "width", "channel"],
        },
    }
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        fps=30,
        features=features,
        root=root,
    )

    for ep_idx in range(2):
        for _ in range(4):
            frame = {
                "action": np.random.randn(DUMMY_ACTION_DIM).astype(np.float32),
                "observation.state": np.random.randn(DUMMY_STATE_DIM).astype(np.float32),
                "observation.images.main": np.random.randint(
                    0, 255, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8
                ),
                "task": f"task_{ep_idx}",
            }
            dataset.add_frame(frame)
        dataset.save_episode()

    dataset.finalize()
    return root


def test_train_smoke_with_local_dummy_dataset(tmp_path):
    dataset_root = _create_dummy_dataset(tmp_path / "_dataset")

    policy_cfg = make_policy_config(
        "act",
        device="cpu",
        push_to_hub=False,
        chunk_size=2,
        n_action_steps=2,
    )
    train_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=DUMMY_REPO_ID, root=dataset_root),
        policy=policy_cfg,
        output_dir=tmp_path / "_output",
        steps=1,
        batch_size=2,
        num_workers=0,
        eval_freq=10_000,
        log_freq=1,
        save_freq=1,
    )
    train_cfg.validate()
    train(train_cfg)

    ckpt_dir = train_cfg.output_dir / "checkpoints" / "last" / "pretrained_model"
    assert (ckpt_dir / "config.json").exists()

