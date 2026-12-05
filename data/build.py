# --------------------------------------------------------
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------

import os
import torch
import numpy as np
import torch.distributed as dist
# from sympy.matrices.densetools import augment
from torchvision import datasets, transforms
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import Mixup
from timm.data import create_transform
# from timm.data.transforms import _pil_interp
from data.data_fusion_ffd import *
# from data.data_fusion_vitl import *
# from data.data_fusion_woprompt import *
# from data.data_fusion_lb import *
# from data.data_fusion_s import *
# from .cached_image_folder import CachedImageFolder
from .samplers import SubsetRandomSampler
import torchvision.transforms as T
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw

class RandomHighlight:
    """
    在图像上叠加一个或多个柔和高光斑（模拟反光/高亮区域）。
    仅做弱增强：避免覆盖整张脸。
    """
    def __init__(self, p=0.3, num_spots=(1, 2), alpha=(0.15, 0.35), radius=(30, 80)):
        self.p = p
        self.num_spots = num_spots
        self.alpha = alpha
        self.radius = radius

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        w, h = img.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        n = random.randint(self.num_spots[0], self.num_spots[1])
        for _ in range(n):
            r = random.randint(self.radius[0], self.radius[1])
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            a = random.uniform(self.alpha[0], self.alpha[1])

            # 画一个白色圆形光斑，然后模糊使其柔和
            bbox = (cx - r, cy - r, cx + r, cy + r)
            draw.ellipse(bbox, fill=(255, 255, 255, int(255 * a)))

        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(1, int(min(w, h) * 0.02))))
        out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        return out


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

tf_train = T.Compose([
    # T.Resize((224, 224)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2),
    T.Resize((224, 224)),    ### for ablation study
    T.ToTensor(), 
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    # T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.48145466, 0.4578275, 0.40821073]),
])

tf_val = T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    # T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.48145466, 0.4578275, 0.40821073]),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])



def _pad_tokens_2d(tokens_list, pad_value=0.0):
    # tokens_list: list of (Mi, D)
    B = len(tokens_list)
    D = tokens_list[0].shape[1]
    Mmax = max(t.shape[0] for t in tokens_list)

    out = tokens_list[0].new_full((B, Mmax, D), pad_value)          # (B,Mmax,D)
    mask = torch.zeros((B, Mmax), dtype=torch.bool)                 # True=valid
    for i, t in enumerate(tokens_list):
        m = t.shape[0]
        out[i, :m] = t
        mask[i, :m] = True
    return out, mask

def fas_train_collate_fn(batch):
    # batch: [(video_tensor, label, visual_token(Mi,2560), semantic_token(2560,)), ...]
    videos, labels, v_tokens, s_tokens = zip(*batch)

    videos = torch.stack([v.contiguous() for v in videos], dim=0)           # (B,T,3,224,224)
    labels = torch.as_tensor(labels, dtype=torch.long)                      # (B,)

    # visual: pad + mask
    v_tokens = [torch.as_tensor(t).contiguous() for t in v_tokens]          # each (Mi,2560)
    v_pad, v_mask = _pad_tokens_2d(v_tokens, pad_value=0.0)                 # (B,Mmax,2560), (B,Mmax)

    # semantic: 固定 (2560,) 直接 stack
    s_tokens = torch.stack([torch.as_tensor(t).contiguous() for t in s_tokens], dim=0)  # (B,2560)

    return videos, labels, v_pad, v_mask, s_tokens


def build_loader(config):
    config.defrost()
    
    # dataset_train = FasDataset(mode = 'train', DATA_ROOT='/nvme/data/oulu-npu', data_path='oulu-npu.txt', frame_len=config.DATA.FRAME_LEN, augment=tf_train, balance=False)
    # sum_data = len(dataset_train)
    # dataset_tmp = FasDataset(mode = 'train', DATA_ROOT='/nvme/data/MSU-MFSD/crop', data_path='msu_mfsd.txt', frame_len=config.DATA.FRAME_LEN, augment=tf_train, balance=False)
    # sum_tmp = len(dataset_tmp)
    # dataset_train += dataset_tmp
    # sum_data += sum_tmp
    # dataset_tmp = FasDataset(mode='train', DATA_ROOT='/nvme/data/Re-At/crop/crop', data_path='re-at.txt', frame_len=config.DATA.FRAME_LEN, augment=tf_train, balance=False)
    # sum_tmp = len(dataset_tmp)
    # dataset_train += dataset_tmp
    # sum_data += sum_tmp
    #
    # # dataset_train = FasMsu(mode = 'train', DATA_ROOT='/nvme/data/MSU-MFSD/crop', data_path='msu_mfsd.txt', frame_len=config.DATA.FRAME_LEN, augment=transform, balance=False)
    # # sum_data = len(dataset_train)
    # # dataset_tmp = FasReat(mode='train', DATA_ROOT='/nvme/data/Re-At/crop/crop', data_path='re-at.txt', frame_len=config.DATA.FRAME_LEN, augment=transform, balance=False)
    # # sum_tmp = len(dataset_tmp)
    # # dataset_train += dataset_tmp
    # # sum_data += sum_tmp
    # # dataset_tmp = FasCasia(mode = 'train', DATA_ROOT='/nvme/data/CASIA-MFSD-all', data_path='casia-mfsd.txt', frame_len=config.DATA.FRAME_LEN, augment=transform, balance=False)
    # # sum_tmp = len(dataset_tmp)
    # # dataset_train += dataset_tmp
    # # sum_data += sum_tmp
    #
    # config.freeze()
    #
    # dataset_val = FasDataset(mode='val', DATA_ROOT='/nvme/data/CASIA-MFSD-all', data_path='casia-mfsd.txt', frame_len=config.DATA.FRAME_LEN, val_len=config.DATA.FRAME_LEN, augment=tf_val, balance=False)
    # # dataset_val = FasOulu(mode = 'val', DATA_ROOT='/nvme/data/oulu-npu', data_path='oulu-npu.txt', frame_len=config.DATA.FRAME_LEN, val_len=config.DATA.FRAME_LEN, augment=transform, balance=False)


    ##### FFD
    dataset_train = FF(mode='train', DATA_ROOT='/nvme/data/DeepFakeBench/FaceForensics', data_path='ff_ytb.txt', frame_len=config.DATA.FRAME_LEN, augment=tf_train, balance=False)
    sum_data = len(dataset_train)
    dataset_tmp = FFD(mode = 'train', DATA_ROOT='/nvme/data/DeepFakeBench/FaceForensics', data_path='ff_act.txt', frame_len=config.DATA.FRAME_LEN, augment=tf_train, balance=False)
    sum_tmp = len(dataset_tmp)
    dataset_train += dataset_tmp
    sum_data += sum_tmp

    config.freeze()

    # dataset_val = CDF(mode='val', DATA_ROOT='/nvme/data/DeepFakeBench/Celeb-DF-v2', data_path='testing_videos.txt', frame_len=config.DATA.FRAME_LEN, val_len=config.DATA.FRAME_LEN, augment=tf_val, balance=False)
    # dataset_val = CDF(mode='val', DATA_ROOT='/nvme/data/DeepFakeBench/DFDC/test', data_path='dfdc.txt', frame_len=config.DATA.FRAME_LEN, val_len=config.DATA.FRAME_LEN, augment=tf_val, balance=False)
    dataset_val = CDF(mode='val', DATA_ROOT='/nvme/data/DeepFakeBench/DFDCP', data_path='dfdcp.txt', frame_len=config.DATA.FRAME_LEN, val_len=config.DATA.FRAME_LEN, augment=tf_val, balance=False)

    # dataset_val, _ = build_dataset(is_train=False, config=config)
    # print(f"local rank {config.LOCAL_RANK} / global rank {dist.get_rank()} successfully build val dataset")

    # num_tasks = dist.get_world_size()
    # global_rank = dist.get_rank()
    # if config.DATA.ZIP_MODE and config.DATA.CACHE_MODE == 'part':
    #     indices = np.arange(dist.get_rank(), len(dataset_train), dist.get_world_size())
    #     sampler_train = SubsetRandomSampler(indices)
    # else:
    # sampler_train = torch.utils.data.DistributedSampler(
    #     dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    # )

    # indices = np.arange(dist.get_rank(), len(dataset_val), dist.get_world_size())
    # sampler_val = SubsetRandomSampler(indices)

    # data_loader_train = torch.utils.data.DataLoader(
    #     dataset_train, sampler=torch.utils.data.DistributedSampler(dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True),
    #     sampler = sampler_train,
    #     batch_size=config.DATA.BATCH_SIZE,
    #     num_workers=config.DATA.NUM_WORKERS,
    #     pin_memory=config.DATA.PIN_MEMORY,
    #     drop_last=True,
    # )
    data_loader_train = torch.utils.data.DataLoader(dataset_train, shuffle=True, batch_size = config.DATA.BATCH_SIZE, drop_last = True, num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY)
    # data_loader_train = torch.utils.data.DataLoader(
    #     dataset_train,
    #     batch_size=config.DATA.BATCH_SIZE,
    #     shuffle=True,
    #     num_workers=config.DATA.NUM_WORKERS,
    #     pin_memory=True,
    #     drop_last=True,
    #     collate_fn=fas_train_collate_fn,
    # )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, #sampler=sampler_val,
        batch_size=1,
        shuffle=False,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=False
    )

    # # setup mixup / cutmix
    # mixup_fn = None
    # mixup_active = config.AUG.MIXUP > 0 or config.AUG.CUTMIX > 0. or config.AUG.CUTMIX_MINMAX is not None
    # if mixup_active:
    #     mixup_fn = Mixup(
    #         mixup_alpha=config.AUG.MIXUP, cutmix_alpha=config.AUG.CUTMIX, cutmix_minmax=config.AUG.CUTMIX_MINMAX,
    #         prob=config.AUG.MIXUP_PROB, switch_prob=config.AUG.MIXUP_SWITCH_PROB, mode=config.AUG.MIXUP_MODE,
    #         label_smoothing=config.MODEL.LABEL_SMOOTHING, num_classes=config.MODEL.NUM_CLASSES)

    return data_loader_train, data_loader_val#, mixup_fn


def build_dataset(is_train, config):
    transform = build_transform(is_train, config)
    if config.DATA.DATASET == 'imagenet':
        prefix = 'train' if is_train else 'val'
        if config.DATA.ZIP_MODE:
            ann_file = prefix + "_map.txt"
            prefix = prefix + ".zip@/"
            dataset = CachedImageFolder(config.DATA.DATA_PATH, ann_file, prefix, transform,
                                        cache_mode=config.DATA.CACHE_MODE if is_train else 'part')
        else:
            root = os.path.join(config.DATA.DATA_PATH, prefix)
            dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    else:
        raise NotImplementedError("We only support ImageNet Now.")

    return dataset, nb_classes


def build_transform(is_train, config):
    resize_im = config.DATA.IMG_SIZE > 32
    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=config.DATA.IMG_SIZE,
            is_training=True,
            color_jitter=config.AUG.COLOR_JITTER if config.AUG.COLOR_JITTER > 0 else None,
            auto_augment=config.AUG.AUTO_AUGMENT if config.AUG.AUTO_AUGMENT != 'none' else None,
            re_prob=config.AUG.REPROB,
            re_mode=config.AUG.REMODE,
            re_count=config.AUG.RECOUNT,
            interpolation=config.DATA.INTERPOLATION,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with
            # RandomCrop
            transform.transforms[0] = transforms.RandomCrop(config.DATA.IMG_SIZE, padding=4)
        return transform

    t = []
    if resize_im:
        if config.TEST.CROP:
            size = int((256 / 224) * config.DATA.IMG_SIZE)
            t.append(
                transforms.Resize(size, interpolation=_pil_interp(config.DATA.INTERPOLATION)),
                # to maintain same ratio w.r.t. 224 images
            )
            t.append(transforms.CenterCrop(config.DATA.IMG_SIZE))
        else:
            t.append(
                transforms.Resize((config.DATA.IMG_SIZE, config.DATA.IMG_SIZE),
                                  interpolation=_pil_interp(config.DATA.INTERPOLATION))
            )

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)
