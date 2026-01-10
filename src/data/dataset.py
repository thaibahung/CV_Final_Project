import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class AgeDataset(Dataset):
    def __init__(self, csv_file, root_dir, split='train', transform=None):
        self.df = pd.read_csv(csv_file)
        self.df = self.df[self.df['split'] == split]
        self.root_dir = root_dir
        self.transform = transform
        
        # Check column names from previous steps
        self.file_col = 'file' if 'file' in self.df.columns else 'file_path'

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.root_dir, self.df.iloc[idx][self.file_col])
        image = Image.open(img_name).convert('RGB')
        
        age = self.df.iloc[idx]['age']
        gender = self.df.iloc[idx]['gender']
        
        # Targets
        # Age: LongTensor for CrossEntropy (0-116)
        age = torch.tensor(int(age), dtype=torch.long)
        # Gender: FloatTensor for BCE (0 or 1)
        gender = torch.tensor(float(gender), dtype=torch.float32).unsqueeze(0) 

        if self.transform:
            image = self.transform(image)

        return image, {'age': age, 'gender': gender}
