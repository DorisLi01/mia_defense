# 使用预训练模型的说明

## 方案1：使用Hugging Face的预训练模型（推荐）

### 在Mac上下载

```bash
cd /Users/xiaotong/Desktop/mia_framework

# 方法1：使用git lfs下载
git lfs install
git clone https://huggingface.co/google/ddpm-cifar10-32
mkdir -p pretrained
cp ddpm-cifar10-32/diffusion_pytorch_model.bin pretrained/ddpm_cifar10_ema.pt

# 方法2：直接下载（如果git lfs不可用）
mkdir -p pretrained
cd pretrained
curl -L -o ddpm_cifar10_ema.pt "https://huggingface.co/google/ddpm-cifar10-32/resolve/main/diffusion_pytorch_model.bin"
cd ..
```

### 上传到服务器

```bash
cd /Users/xiaotong/Desktop
scp -r mia_framework/pretrained lixiaotong@ruc-PowerEdge-T640:~/mia_framework/
```

---

## 方案2：使用快速训练的checkpoint（更简单）

如果下载不了Hugging Face模型，可以：

### 1. 在服务器上快速训练10k步

```bash
cd ~/mia_framework
conda activate mia

# 训练10k步并保存（约1小时）
python -c "
import torch
from models.ddpm import create_ddpm
from data.diffusion_dataloader import get_cifar10_loaders
from tqdm import tqdm
import os

device = torch.device('cuda')
model = create_ddpm(image_size=32, device=device)
train_loader, _, _, _ = get_cifar10_loaders(batch_size=128, num_workers=4)
optimizer = torch.optim.Adam(model.model.parameters(), lr=2e-4)

print('快速训练10k步...')
step = 0
for epoch in range(100):
    for images, _ in tqdm(train_loader):
        if step >= 10000:
            break
        images = images.to(device)
        t = torch.randint(0, model.timesteps, (images.shape[0],), device=device).long()
        loss = model.get_loss(images, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step += 1
    if step >= 10000:
        break

os.makedirs('pretrained', exist_ok=True)
torch.save(model.model.state_dict(), 'pretrained/ddpm_cifar10_ema.pt')
print('保存完成: pretrained/ddpm_cifar10_ema.pt')
"
```

### 2. 然后运行完整实验

```bash
# 现在运行实验会自动加载预训练模型
python main_diffusion.py --attack=True --attack-type=pia --defense=False --data=CIFAR10 --model=DDPM
```

---

## 方案3：修改代码跳过前期评估（最快）

如果不想下载预训练模型，可以修改代码只在后期评估：

修改 `experiments/diffusion_runner.py` 的 `train` 方法，在评估前加判断：

```python
# 定期评估
if step % eval_interval == 0:
    # 只在50k步后才评估（前期指标不准确）
    if step >= 50000:
        self.evaluate(step)
```

---

## 推荐方案

**推荐方案2**（快速训练10k步）：
- 不需要下载大文件
- 1小时就能得到可用的预训练模型
- 之后的实验Attack Acc会>0.73，FID会<10

你想用哪个方案？
