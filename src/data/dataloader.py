# ------------------------------------------------------------------------
# Copyright (c) 2023 CandleLabAI. All Rights Reserved.
# ------------------------------------------------------------------------

"""
dataloader for lolv1 dataset
"""
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os


import numpy as np # 必须导入 numpy

class Lolv1Dataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.low_light_images = os.listdir(opt["low_images"])
        self.low_light_images = [image for image in self.low_light_images if image.endswith(".png")]
        self.normal_light_images = os.listdir(opt["normal_images"])
        self.normal_light_images = [image for image in self.normal_light_images if image.endswith(".png")]
        self.transform = transforms.Compose([
            transforms.Resize((opt["img_size_h"], opt["img_size_w"])),
            transforms.ToTensor(),
        ])
        # 预计算文件的根目录
        self.precomputed_root = "/content/local_data/precomputed"

    def __len__(self):
        return len(self.low_light_images)

    def __getitem__(self, index):
        # 1. 加载常规图片
        low_img_name = self.low_light_images[index]
        low_img_path = os.path.join(self.opt["low_images"], low_img_name)
        low_image_rgb = Image.open(low_img_path)
        
        normal_img_name = self.normal_light_images[index]
        normal_img_path = os.path.join(self.opt["normal_images"], normal_img_name)
        normal_image_rgb = Image.open(normal_img_path)
        normal_image_gray = normal_image_rgb.convert('L')

        low_image_rgb = self.transform(low_image_rgb)
        normal_image_rgb = self.transform(normal_image_rgb)
        normal_image_gray = self.transform(normal_image_gray)

        # 2. 加载预计算的 T 和 A (直接读取硬盘，速度极快)
        file_id = low_img_name.split('.')[0]
        T_path = os.path.join(self.precomputed_root, "T_map", f"{file_id}.npy")
        A_path = os.path.join(self.precomputed_root, "A_light", f"{file_id}.npy")
        
        # 加载并转为 Tensor
        # squeeze() 确保维度正确，float() 确保数据类型为 float32
        orig_transmission_map = torch.from_numpy(np.load(T_path)).float().squeeze(0)
        orig_atmosphere_light = torch.from_numpy(np.load(A_path)).float().squeeze(0)

        # 🌟 返回 5 个值！
        return low_image_rgb, normal_image_rgb, normal_image_gray, orig_transmission_map, orig_atmosphere_light

# 1. 启用pin_memory，加速数据从CPU到GPU的传输
def get_data(opt):
    train_opt = opt["datasets"]["train"]
    val_opt = opt["datasets"]["val"]

    train_dataset = Lolv1Dataset(opt=train_opt)
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_opt["batch_size"],
        shuffle=train_opt["use_shuffle"],
        num_workers=train_opt["num_workers"],
        pin_memory=True,  # 新增：加速GPU传输
        drop_last=True    # 可选：丢弃最后一个不完整批次，避免训练波动
    )
    
    val_dataset = Lolv1Dataset(opt=val_opt)
    val_loader = DataLoader(
        val_dataset, 
        batch_size=val_opt["batch_size"], 
        shuffle=val_opt["use_shuffle"],
        pin_memory=True   # 新增：加速GPU传输
    )

    return train_loader, val_loader