from utils import *
# from .augmentation_oulu_ts import *
from .prepare_data import *
from PIL import Image
import torch
import random
import re
import os
import glob

def _find_single_npy(folder: str, keyword: str) -> str:
    """
    在 folder 下找唯一一个包含 keyword 的 .npy 文件（忽略大小写）。
    找不到或找到多个都直接报错，避免悄悄读错。
    """
    candidates = []
    for p in glob.glob(os.path.join(folder, "*tokens.npy")):
        if keyword.lower() in os.path.basename(p).lower():
            candidates.append(p)
    if len(candidates) == 0:
        raise FileNotFoundError(f"No npy file containing '{keyword}' found in: {folder}")
    if len(candidates) > 1:
        raise RuntimeError(f"Multiple npy files containing '{keyword}' found in: {folder}\n{candidates}")
    return candidates[0]

class FF(Dataset):
    def __init__(self, mode, image_size=224, DATA_ROOT=None, data_path=None, patch_size=48, frame_len=120, val_len=120,
                 augment=None, balance=False):
        super(FF, self).__init__()

        self.augment = augment
        self.mode = mode
        self.balance = balance
        self.data_path = data_path
        self.DATA_ROOT = DATA_ROOT

        self.channels = 3
        self.frame_len = frame_len  # 96
        self.val_len = val_len
        self.image_size = image_size
        self.patch_size = patch_size
        self.METHODS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]

        self.scale = 1.0
        self.set_mode(self.mode)

    def set_mode(self, mode):
        self.mode = mode
        print(mode)

        if self.mode == 'val':
            self.val_list = load_val_list(os.path.join(self.DATA_ROOT, self.data_path))
            self.num_data = len(self.val_list)
            print('set mode: val #%s' % self.num_data)

        elif self.mode == 'train':
            self.train_list = load_train_list_pos(os.path.join(self.DATA_ROOT, self.data_path))
            random.shuffle(self.train_list)
            self.num_data = len(self.train_list)
            print('set mode: train #%s' % self.num_data)

    def __getitem__(self, index):

        if self.mode == 'train':
            pos = random.randint(0, len(self.train_list) - 1)
            label, videoname, fake_id = self.train_list[pos]
            if int(label) > 0:
                label = 1
            else:
                label = 0

        elif self.mode == 'val':
            # video
            label, videoname, fake_id = self.val_list[index]
            if int(label) > 0:
                label = 1
            else:
                label = 0

        if self.mode == 'train':
            real_path = os.path.join(self.DATA_ROOT, videoname)
            # print(real_path)
            ## 1v1 real-fake face video pair
            pat = re.compile(
                # r'.*original_sequences[\\/](?P<src>[^\\/]+)[\\/](?P<ctag>c\d{2})[\\/]frames[\\/](?P<rid>\d+)(?:,(?P<suffix>\d{3}))?\s*$'
                r'.*original_sequences[\\/](?P<src>[^\\/]+)[\\/](?P<ctag>c\d{2})[\\/]frames/crop[\\/](?P<rid>\d+)(?:,(?P<suffix>\d{3}))?\s*$'
            )
            m = pat.match(real_path)
            ctag, rid = m.group("ctag"), m.group("rid")  # e.g., c23, 000
            method = random.choice(self.METHODS)
            fake_path = f"manipulated_sequences/{method}/{ctag}/frames/crop/{rid}_{fake_id}"
            fake_path = os.path.join(self.DATA_ROOT, fake_path)
            # print("fake path : ", fake_path)
            # print("frame len : ", self.frame_len)
            image_x = []
            label_list = []
            real_list = []
            fake_list = []
            sem_tokens = []

            ## operations for real-face
            # ---------- 真脸 读取 token（每个视频文件夹只读一次） ----------
            semantic_npy_path = _find_single_npy(real_path, "hidden")
            semantic_token_np = np.load(semantic_npy_path, allow_pickle=False)

            # 强制成标准 ndarray
            semantic_np = np.asarray(semantic_token_np)
            
            # squeeze 掉所有 size=1 的维度
            # semantic_np = np.squeeze(semantic_np)
            semantic_np = semantic_np.reshape([-1])
            if semantic_np.shape[0] != 2560:
                print(real_path)

            # # 如果仍然不是 1D，说明你的 token 文件里有别的形状（例如 (T,2560)）
            # # 这里给出一个稳健策略：如果是 2D 且最后一维为 2560，则对第一维做平均，得到 (2560,)
            # if semantic_np.ndim == 2 and semantic_np.shape[-1] == 2560:
            #     semantic_np = semantic_np.mean(axis=0)
            # # 最终强制要求都是 (2560,)
            # assert semantic_np.ndim == 1 and semantic_np.shape[0] == 2560, f"bad semantic shape: {semantic_np.shape}"
            semantic_token_real = torch.tensor(semantic_np, dtype=torch.float16)  # (2560,)

            for name in os.listdir(real_path):
                if os.path.isfile(os.path.join(real_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        real_list.append(os.path.join(real_path, name))
            frames_total = len(real_list)
            ## sample real-face images for trainging
            for idx in range(self.frame_len):
                img_idx = 0 if frames_total <= 1 else np.random.randint(0, frames_total)
                img_dir = real_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                # if random.random() <= 0.3:
                #     color = augumentor_neg(color)
                color = self.augment(color)
                image_x.append(color)
                label_list.append(1)
                sem_tokens.append(semantic_token_real)

            ## operations for fake-face
            # ---------- 假脸 读取 token（每个视频文件夹只读一次） ----------
            semantic_npy_path = _find_single_npy(fake_path, "hidden")
            semantic_token_np = np.load(semantic_npy_path, allow_pickle=False)

            # 强制成标准 ndarray
            semantic_np = np.asarray(semantic_token_np)

            # squeeze 掉所有 size=1 的维度
            # semantic_np = np.squeeze(semantic_np)
            semantic_np = semantic_np.reshape([-1])
            if semantic_np.shape[0] != 2560:
                print(fake_path)

            # 如果仍然不是 1D，说明你的 token 文件里有别的形状（例如 (T,2560)）
            # 这里给出一个稳健策略：如果是 2D 且最后一维为 2560，则对第一维做平均，得到 (2560,)
            if semantic_np.ndim == 2 and semantic_np.shape[-1] == 2560:
                semantic_np = semantic_np.mean(axis=0)
            # 最终强制要求都是 (2560,)
            assert semantic_np.ndim == 1 and semantic_np.shape[
                0] == 2560, f"bad semantic shape: {semantic_np.shape}"
            semantic_token_fake = torch.tensor(semantic_np, dtype=torch.float16)  # (2560,)

            for name in os.listdir(fake_path):
                if os.path.isfile(os.path.join(fake_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        fake_list.append(os.path.join(fake_path, name))
            frames_total = len(fake_list)
            # print(self.frame_len)
            # print("*****************************")
            ## sample real-face images for trainging
            for idx in range(self.frame_len):
                img_idx = 0 if frames_total <= 1 else np.random.randint(0, frames_total)
                img_dir = fake_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                # if random.random() <= 0.3:
                #     color = augumentor_neg(color)
                color = self.augment(color)
                image_x.append(color)
                label_list.append(0)
                sem_tokens.append(semantic_token_fake)

            video_tensor = torch.stack(image_x)
            token_tensor = torch.stack(sem_tokens)

            return video_tensor, torch.LongTensor(np.asarray(label_list).reshape([-1])), token_tensor

        if self.mode == 'val':
            val_path = os.path.join(self.DATA_ROOT, videoname)
            image_x = []
            label_list = []
            name_list = []
            for name in os.listdir(val_path):
                if os.path.isfile(os.path.join(val_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        name_list.append(os.path.join(val_path, name))
            frames_total = len(name_list)
            # frames_total = len([name for name in os.listdir(val_path) if os.path.isfile(os.path.join(val_path, name))])
            for idx in range(self.val_len):  # in range(self.frame_len):
                img_idx = 0 if frames_total <= 1 else np.random.randint(0, frames_total)
                img_dir = name_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                color = self.augment(color)
                image_x.append(color)
                label_list.append(int(label))

            video_tensor = torch.stack(image_x)

            return video_tensor, torch.LongTensor(np.asarray(label_list).reshape([-1]))

    def __len__(self):
        return self.num_data

class FFD(Dataset):
    def __init__(self, mode, image_size=224, DATA_ROOT=None, data_path=None, patch_size=48, frame_len=120, val_len=120,
                 augment=None, balance=False):
        super(FFD, self).__init__()

        self.augment = augment
        self.mode = mode
        self.balance = balance
        self.data_path = data_path
        self.DATA_ROOT = DATA_ROOT

        self.channels = 3
        self.frame_len = frame_len  # 96
        self.val_len = val_len
        self.image_size = image_size
        self.patch_size = patch_size

        self.scale = 1.0
        self.set_mode(self.mode)

    def set_mode(self, mode):
        self.mode = mode
        print(mode)

        if self.mode == 'val':
            self.val_list = load_val_list(os.path.join(self.DATA_ROOT, self.data_path))
            self.num_data = len(self.val_list)
            print('set Oulu mode: val #%s' % self.num_data)

        elif self.mode == 'train':
            self.train_list = load_val_list(os.path.join(self.DATA_ROOT, self.data_path))  # load all videos for train
            random.shuffle(self.train_list)
            self.num_data = len(self.train_list)
            self.pos_list, self.neg_list = divide_list(self.train_list)
            print('set Oulu mode: train #%s' % self.num_data)

    def __getitem__(self, index):

        if self.mode == 'train':
            pos1 = random.randint(0, len(self.pos_list) - 1)
            pos2 = random.randint(0, len(self.neg_list) - 1)
            _, videoname1 = self.pos_list[pos1]
            _, videoname2 = self.neg_list[pos2]
            # if int(label1) > 0:
            #     label1 = 1
            # else:
            #     label1 = 0
            # if int(label2) > 0:
            #     label2 = 1
            # else:
            #     label2 = 0

        elif self.mode == 'val':
            # video
            label, videoname = self.val_list[index]
            if int(label) > 0:
                label = 1
            else:
                label = 0

        if self.mode == 'train':
            real_path = os.path.join(self.DATA_ROOT, videoname1)
            fake_path = os.path.join(self.DATA_ROOT, videoname2)

            image_x = []
            label_list = []
            real_list = []
            fake_list = []
            sem_tokens = []

            ## operations for real-face
            # ---------- 读取 token（每个视频文件夹只读一次） ----------
            semantic_npy_path = _find_single_npy(real_path, "hidden")
            semantic_token_np = np.load(semantic_npy_path, allow_pickle=False)

            # 强制成标准 ndarray
            semantic_np = np.asarray(semantic_token_np)

            # squeeze 掉所有 size=1 的维度
            semantic_np = np.squeeze(semantic_np)
            if semantic_np.shape[0] != 2560:
                raise RuntimeError("BAD TOKEN:", semantic_np.shape, fake_path)

            # 如果仍然不是 1D，说明你的 token 文件里有别的形状（例如 (T,2560)）
            # 这里给出一个稳健策略：如果是 2D 且最后一维为 2560，则对第一维做平均，得到 (2560,)
            if semantic_np.ndim == 2 and semantic_np.shape[-1] == 2560:
                semantic_np = semantic_np.mean(axis=0)
            # 最终强制要求都是 (2560,)
            assert semantic_np.ndim == 1 and semantic_np.shape[0] == 2560, f"bad semantic shape: {semantic_np.shape}"
            semantic_token_real = torch.tensor(semantic_np, dtype=torch.float16)  # (2560,)

            for name in os.listdir(real_path):
                if os.path.isfile(os.path.join(real_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        real_list.append(os.path.join(real_path, name))
            frames_total = len(real_list)
            ## sample real-face images for trainging
            for idx in range(self.frame_len):
                img_idx = 0 if frames_total <= 1 else np.random.randint(0, frames_total)
                img_dir = real_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                # if random.random() <= 0.3:
                #     color = augumentor_neg(color)
                color = self.augment(color)
                image_x.append(color)
                label_list.append(1)
                sem_tokens.append(semantic_token_real)

            ## operations for fake-face
            # ---------- 假脸 读取 token（每个视频文件夹只读一次） ----------
            semantic_npy_path = _find_single_npy(fake_path, "hidden")
            semantic_token_np = np.load(semantic_npy_path, allow_pickle=False)

            # 强制成标准 ndarray
            semantic_np = np.asarray(semantic_token_np)

            # squeeze 掉所有 size=1 的维度
            # semantic_np = np.squeeze(semantic_np)
            semantic_np = semantic_np.reshape([-1])
            if semantic_np.shape[0] != 2560:
                print(fake_path)

            # 如果仍然不是 1D，说明你的 token 文件里有别的形状（例如 (T,2560)）
            # 这里给出一个稳健策略：如果是 2D 且最后一维为 2560，则对第一维做平均，得到 (2560,)
            if semantic_np.ndim == 2 and semantic_np.shape[-1] == 2560:
                semantic_np = semantic_np.mean(axis=0)
            # 最终强制要求都是 (2560,)
            assert semantic_np.ndim == 1 and semantic_np.shape[
                0] == 2560, f"bad semantic shape: {semantic_np.shape}"
            semantic_token_fake = torch.tensor(semantic_np, dtype=torch.float16)  # (2560,)
            for name in os.listdir(fake_path):
                if os.path.isfile(os.path.join(fake_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        fake_list.append(os.path.join(fake_path, name))
            frames_total = len(fake_list)
            ## sample real-face images for trainging
            for idx in range(self.frame_len):
                img_idx = 0 if frames_total <= 1 else np.random.randint(0, frames_total)
                img_dir = fake_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                # if random.random() < 0.3:
                #     color = augumentor_neg(color)
                color = self.augment(color)
                image_x.append(color)
                label_list.append(0)
                sem_tokens.append(semantic_token_fake)

            video_tensor = torch.stack(image_x)
            token_tensor = torch.stack(sem_tokens)

            return video_tensor, torch.LongTensor(np.asarray(label_list).reshape([-1])), token_tensor

        if self.mode == 'val':
            val_path = os.path.join(self.DATA_ROOT, videoname)
            image_x = []
            label_list = []
            name_list = []

            for name in os.listdir(val_path):
                if os.path.isfile(os.path.join(val_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        name_list.append(os.path.join(val_path, name))
            frames_total = len(name_list)
            # frames_total = len([name for name in os.listdir(val_path) if os.path.isfile(os.path.join(val_path, name))])
            for idx in range(self.val_len):  # in range(self.frame_len):
                img_idx = np.random.randint(1, frames_total)
                img_dir = name_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                color = self.augment(color)
                image_x.append(color)
                label_list.append(int(label))

            video_tensor = torch.stack(image_x)

            return video_tensor, torch.LongTensor(np.asarray(label_list).reshape([-1]))

    def __len__(self):
        return self.num_data

class CDF(Dataset):
    def __init__(self, mode, image_size=224, DATA_ROOT=None, data_path=None, patch_size=48, frame_len=120, val_len=120,
                 augment=None, balance=False):
        super(CDF, self).__init__()

        self.augment = augment
        self.mode = mode
        self.balance = balance
        self.data_path = data_path
        self.DATA_ROOT = DATA_ROOT

        self.channels = 3
        self.frame_len = frame_len  # 96
        self.val_len = val_len
        self.image_size = image_size
        self.patch_size = patch_size

        self.scale = 1.0
        self.set_mode(self.mode)

    def set_mode(self, mode):
        self.mode = mode
        print(mode)

        if self.mode == 'val':
            self.val_list = load_val_list(os.path.join(self.DATA_ROOT, self.data_path))
            self.num_data = len(self.val_list)
            print('set Oulu mode: val #%s' % self.num_data)

        elif self.mode == 'train':
            self.train_list = load_train_list(os.path.join(self.DATA_ROOT, self.data_path))
            random.shuffle(self.train_list)
            self.num_data = len(self.train_list)
            print('set Oulu mode: train #%s' % self.num_data)

    def __getitem__(self, index):

        if self.mode == 'train':
            pos = random.randint(0, len(self.train_list) - 1)
            label, videoname = self.train_list[pos]
            if int(label) > 0:
                label = 1
            else:
                label = 0

        elif self.mode == 'val':
            # video
            label, videoname = self.val_list[index]
            if int(label) > 0:
                label = 1
            else:
                label = 0

        if self.mode == 'val':
            val_path = os.path.join(self.DATA_ROOT, videoname)
            image_x = []
            label_list = []
            name_list = []
            for name in os.listdir(val_path):
                if os.path.isfile(os.path.join(val_path, name)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        name_list.append(os.path.join(val_path, name))
            frames_total = len(name_list)
            # frames_total = len([name for name in os.listdir(val_path) if os.path.isfile(os.path.join(val_path, name))])
            for idx in range(self.val_len):  # in range(self.frame_len):
                img_idx = 0 if frames_total <= 1 else np.random.randint(0, frames_total)
                img_dir = name_list[img_idx]
                color = Image.open(img_dir).convert('RGB')
                # color = augumentor_pos(color) # dfdc
                color = self.augment(color)
                image_x.append(color)
                label_list.append(int(label))

            video_tensor = torch.stack(image_x)

            return video_tensor, torch.LongTensor(np.asarray(label_list).reshape([-1]))

    def __len__(self):
        return self.num_data