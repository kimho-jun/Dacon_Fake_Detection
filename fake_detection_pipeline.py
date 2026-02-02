
import pandas as pd
import glob
import os
import cv2
import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import warnings
warnings.filterwarnings('ignore')

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from transformers import ViTForImageClassification, ViTImageProcessor

import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from PIL import Image
from sklearn.metrics import roc_auc_score

from retinaface.pre_trained_models import get_model

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(device)

model_checkpoint = "prithivMLmods/Deep-Fake-Detector-v2-Model"


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False # 똑같은 알고리즘 사용 위해 (= 알고리즘 탐색 비활성화)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    
    np.random.seed(seed)
    random.seed(seed)

    os.environ['PYTHONHASHSEED'] = str(seed)  # 해시 - 데이터를 고유한 숫자로 바꿔서 빠르게 찾게 해주는 기술 (ex- 도서관의 책 = 데이터)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


set_seed(43)

print(f"Transformer Version: =={transformers.__version__}==")
print(f"Pytorch Version: =={torch.__version__}==")
print(f"Numpy Version: =={np.__version__}==")
print(f"Pandas Version: =={pd.__version__}==")
print(f"RetinaFace Version: =={retinaface.__version__}==")

################

face_detector = get_model('resnet50_2020-07-20', max_size=2048, device=device)
face_detector.eval()

def face_detect_func(path:str): # Face Crop (margin = 0.15)

    img_bgr = cv2.imread(path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    with torch.no_grad():
       faces = face_detector.predict_jsons(img_rgb)

    if len(faces) == 0 or not faces[0].get('bbox'):
        print('===face detect failed===')
        return img_rgb 
        
    else:
        face = faces[0]
        bbox = face['bbox']
    
        x1, y1, x2, y2 = bbox
    
        w = x2-x1
        h = y2-y1
    
        margin_w = w * 0.15
        margin_h = h * 0.15
    
        nx1 = max(0, int(x1 - margin_w))
        ny1 = max(0, int(y1 - margin_h))
        nx2 = min(img_rgb.shape[1], int(x2+margin_w))
        ny2 = min(img_rgb.shape[0], int(y2+margin_h))
    
        face_crop = img_rgb[ny1:ny2, nx1:nx2]

        return face_crop


def pre_crop(df, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    new_path = []

    for i, row in tqdm(df.iterrows(), total = len(df), desc ='pre_crop'):
        path = row['path']
        face = face_detect_func(path)

        filename =  os.path.basename(path)
        save_path = os.path.join(save_dir, filename)

        face_to_save = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
        
        cv2.imwrite(save_path, face_to_save)
        new_path.append(save_path)

    df['path'] = new_path

    return df

pre_crop(tr_df, "new_crop_image/")

################

def path_to_img(path): # 이미지 경로 데이터프레임 저장
    img_extensions = ('.jpg', '.jpeg', '.png', '.jfif')
    img = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith(img_extensions):
                img.append(os.path.join(root, file))

crop_img_path = "new_crop_image/"
crop_img_path_list = path_to_img(crop_img_path)

label = []
for root, dirs, files in os.walk(crop_img_path):
    for file in files:
        if file.lower().startswith("fake"):
             label.append(int(1))
        if file.lower().startswith("real"):
             label.append(int(0))

crop_df = pd.DataFrame({'path': crop_img_path_list, 'label': label})
crop_df = crop_df.sample(frac=1, random_state=43, ignore_index=True) 

# 16,303개 이미지, 레이블 비율 5:5


tr, val = train_test_split(crop_df, test_size=0.1, random_state=43, stratify=crop_df['label'])
tr.reset_index(drop=True, inplace=True)
val.reset_index(drop=True, inplace=True)

################

def img_get_YCrCb_channel(crop_img):
    ycbcr_temp = cv2.cvtColor(crop_img, cv2.COLOR_RGB2YCrCb)
    ycbcr_img = processor(ycbcr_temp, return_tensors='pt')
    
    return ycbcr_img.pixel_values


processor = ViTImageProcessor.from_pretrained(model_checkpoint)

class image_dataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        read_img = cv2.imread(self.df.loc[idx,'path'])
        rgb_img = cv2.cvtColor(read_img, cv2.COLOR_BGR2RGB)
        
    
        rgb_inputs = processor(read_img, return_tensors='pt')
        ycrcb_inputs = img_get_YCrCb_channel(read_img)

        inputs = torch.cat([rgb_inputs.pixel_values.squeeze(0), ycrcb_inputs.squeeze(0)], dim = 0)
        
        item = dict()
        item['inputs'] = torch.tensor(inputs, dtype=torch.float)
        item['label'] = torch.tensor(self.df.loc[idx, 'label'], dtype=torch.float)

        return item
        
   
tr_dataset = image_dataset(tr)
val_dataset = image_dataset(val)

tr_dataloader = DataLoader(tr_dataset, batch_size=32,shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=32,shuffle=False)

################

class early_stop:
    def __init__(self, patience, delta):
        self.perform = float('inf')
        self.delta = delta
        self.patience = patience
        self.counter = 0

    def __call__(self, perform):
        if perform < self.perform - self.delta:
            self.perform = perform
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

################

def chage_model_channel(checkpoint:str):  # 기존 RGB에 YCbCr 추가  Channel 3 -> 6
    set_seed(43)

    model = ViTForImageClassification.from_pretrained(checkpoint)
    
    old_embed = model.vit.embeddings.patch_embeddings.projection
    
    new_embed = nn.Conv2d(
        in_channels=6, # 입력 채널 추가
        out_channels=old_embed.out_channels,
        kernel_size=old_embed.kernel_size,
        stride=old_embed.stride,
        padding=old_embed.padding
    )

    with torch.no_grad():
        new_embed.weight[:, :3, : , :] = old_embed.weight
        
        mean_weight = old_embed.weight.mean(dim=1, keepdim=True) # keepdim 옵션은 연산 후에도 해당 차원 유지
        # new_embed.weight[:, 3 , : , :] = mean_weight
        # new_embed.weight[:, 4 , : , :] = mean_weight
        # new_embed.weight[:, 5 , : , :] = mean_weight

        new_embed.weight[:, 3:6, :, :] = mean_weight.repeat(1, 3, 1, 1)  # repeat은 복사의 개념이고, 1 -> 차원 유지, 3 -> 복사할 만큼의 수
        new_embed.bias = old_embed.bias

    model.vit.embeddings.patch_embeddings.projection = new_embed

    model.config.num_channels = 6  # 채널 수 변경 명시
    model.vit.embeddings.patch_embeddings.num_channels = 6
    
    return model.to(device)

use_model = chage_model_channel(model_checkpoint)

################

class vit(nn.Module):
    def __init__(self, lr, my_model):
        super(vit, self).__init__()
    
        self.transformer = my_model

        self.optimizer = torch.optim.AdamW(
            [
             {'params': self.transformer.parameters(), 'lr': lr}
            ]    
        )
        
        self.early_stop = early_stop(5, 0.01)

        self.criterion = nn.BCEWithLogitsLoss()
        
    def model_predict(self, inputs, label=None):
        output = self.transformer(inputs)
        
        return output.logits, output.logits[:,1]


    def train_model(self):
        self.train()
        epochs = 30
        valid_loss = float('inf')
        path = "best_model.pth"

        for epoch in range(epochs):
            prior_roc_auc = -float('inf')
            val_preds = []
            val_tures = []
            tr_loss = 0
            model_val_loss = 0
            
            for i, tr_data in tqdm(enumerate(tr_dataloader), total = len(tr_dataloader), desc = 'Training'):
                self.optimizer.zero_grad()
                tr_batch = {k:v.to(device) for k,v in tr_data.items()}
                
                _, preds = self.model_predict(tr_batch['inputs'])
                loss = self.criterion(preds, tr_batch['label'])

                tr_loss += loss.item()
                loss.backward()

                self.optimizer.step()

            print(f'훈련 손실: {tr_loss}')

            self.eval()
            with torch.no_grad():
                for val_data in val_dataloader:
                    val_batch = {k:v.to(device) for k,v in val_data.items()}
                    temp_prob, val_pred = self.model_predict(val_batch['inputs'])
                               
                    val_probs = F.softmax(temp_prob, dim = -1)

                    val_preds.extend(torch.argmax(val_probs, dim =-1).cpu().numpy())
                    val_tures.extend(val_batch['label'].cpu().numpy())
                    
                    val_temp_loss = self.criterion(val_pred, val_batch['label'])
                    model_val_loss += val_temp_loss.item()

            print(f'검증 손실: {model_val_loss}')
            
            current_acc = accuracy_score(val_tures, val_preds)
            print(f"====ACCURACY====:{current_acc}") # 정확도 부가로 확인하는 용도
            print()

            if model_val_loss < valid_loss:
                valid_loss = model_val_loss
                weight_checkpoint = {
                    'model_state_dict': self.transformer.state_dict(),
                }
                torch.save(weight_checkpoint, path)
                print(f"====검증 성능 개선!!====")
            
            if self.early_stop(model_val_loss):
                print("=============================")
                print("===학습 종료===")
                print(f"===최종 loss:{valid_loss}===")
                
                break


vit_obj_class = vit(1e-4, use_model)
vit_obj_class.train_model()


################ TEST ################

# 주최측에서 제공된 테스트 데이터는 이미지, 영상으로 혼재되어 있어, 영상의 경우 10개 프레임을 추출하여 예측에 활용
# 경로 -> 이미지, face crop, YCrCb_channel 추출, channel 변경(3->6) 등은 훈련 단계 메서드 동일하게 사용

# 영상 데이터의 경우 프레임을 하나의 리스트로 반환하여 사용 
def frame_decision(total_frames :int, num_frames : int) -> np.ndarray:
    if total_frames <= 0:
        return np.array([], dtype=int)
    if total_frames <= num_frames:
        return np.arange(total_frames, dtype=int)
    return np.linspace(0, total_frames-1, num_frames, dtype=int) # 전체를 지정한 프레임 수 만큼 끊어서 return


def video_frame_sampling(video_path : str, num_frame : int = 10):
    vr = VideoReader(video_path, ctx = cpu(0))
    total_frames = len(vr)

    indices = frame_decision(total_frames, num_frames)
    frames = vr.get_batch(indices).asnumpy()

    return list(frames)

class FakeDetector(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

        tuning_weight = torch.load(weight_path)
        self.model.load_state_dict(tuning_weight['model_state_dict'])

    def forward(self, x):

        with torch.no_grad():
            pred_logit = self.model(x)

            
            if len(pred_logit.logits) > 1: # 영상의 경우 로짓 값의 평균을 최종 로짓값으로 사용
                
                per_prob = F.softmax(pred_logit.logits)[:, 1]
                video_prob = torch.mean(per_prob)
                return video_prob
                # return pred_logit.logits
                
            else:  # 이미지는 단일 로짓값
                img_prob = F.softmax(pred_logit.logits[0])[1]
                return img_prob
            
use_model = FakeDetector(model)


def model_predict(path):
    if path.lower().endswith(img_extensions):
        crop_img = img_face_detect_func(path)
   
        i_rgb_input = image_to_input(crop_img)
        i_vcrcb_input = img_get_YCrCb_channel(crop_img)
        
        i_last_input = torch.cat([i_rgb_input, i_vcrcb_input], dim = 1)

        img_output = use_model.forward(i_last_input)
  
        return img_output.cpu().numpy()

    if path.lower().endswith(video_extensions):
        crop_list = video_face_detect_func(path)

        v_rgb_input = video_to_input(crop_list)
        v_ycrcb_input = video_get_YCrCb_channel(crop_list)

        v_last_input = torch.cat([v_ycrcb_input, v_rgb_input], dim = 1)

        video_output = use_model.forward(v_last_input)
        
        return video_output.cpu().numpy()


# 최종 예측 
set_seed(43)
results = []
for i in range(len(test_df)):
    per_result = model_predict(test_df.loc[i, 'path'])
    results.append(per_result.item())

sub = pd.read_csv('sample_submission.csv') 
sub['prob'] = results

# sub -> 제출 파일
