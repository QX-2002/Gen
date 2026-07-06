import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import numpy as np

# 超参数设置
LATENT_DIM = 128  # 潜在空间维度
BIT_DEPTH = 4     # 量化比特数 (4-bit, 范围 0-15)
BIT_STREAM_LEN = LATENT_DIM * BIT_DEPTH # 512 bits
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"当前运行设备: {DEVICE}")

# ==========================================
# 1. 数据准备 (使用 MNIST)
# ==========================================
transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = datasets.MNIST(root='Genesis/datasets/image_classification', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='Genesis/datasets/image_classification', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# ==========================================
# 2. 自编码器模型定义 (含两种解码器)
# ==========================================
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 256),
            nn.ReLU(),
            nn.Linear(256, LATENT_DIM),
            nn.Sigmoid() # 限制输出在 0-1 之间，便于量化
        )
    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 28*28),
            nn.Sigmoid() # 重建图像像素在 0-1 之间
        )
    def forward(self, x):
        x = self.net(x)
        return x.view(-1, 1, 28, 28)


# ==========================================
# 3. 量化与二进制转换模块 (串联编码与解码)
# ==========================================
def quantize_and_encode(latent_tensor, mode):
    """
    将潜在特征量化并转化为01比特流
    mode=0: 稠密量化
    mode=1: 稀疏量化 (模拟不同格式)
    """
    latent = latent_tensor.detach().cpu().numpy()
    batch_size = latent.shape[0]
    bitstreams = []

    for i in range(batch_size):
        vec = latent[i].copy()
        if mode == 1:
            # 模式 1: 人为制造稀疏性，将小于 0.4 的值清零
            vec[vec < 0.4] = 0.0
            
        # 量化到 0 到 15 之间的整数
        quantized = np.round(vec * (2**BIT_DEPTH - 1)).astype(int)
        
        # 转换为二进制字符串
        bit_str = "".join([f"{val:04b}" for val in quantized])
        bitstreams.append(bit_str)
        
    return bitstreams

def decode_and_dequantize(bitstreams):
    """将二进制比特流还原为浮点数张量"""
    batch_size = len(bitstreams)
    latents = []
    for i in range(batch_size):
        bit_str = bitstreams[i]
        # 每 4 位解析为一个整数
        vals = [int(bit_str[j:j+4], 2) for j in range(0, len(bit_str), 4)]
        # 反量化到 0.0 - 1.0
        vec = np.array(vals, dtype=np.float32) / (2**BIT_DEPTH - 1)
        latents.append(vec)
    return torch.tensor(np.array(latents)).to(DEVICE)


# ==========================================
# 4. 训练自编码器
# ==========================================
encoder = Encoder().to(DEVICE)
decoder_mode0 = Decoder().to(DEVICE)
decoder_mode1 = Decoder().to(DEVICE)

ae_optimizer = optim.Adam(
    list(encoder.parameters()) + list(decoder_mode0.parameters()) + list(decoder_mode1.parameters()), 
    lr=0.001
)
criterion_mse = nn.MSELoss()

print("开始训练自编码器...")
encoder.train()
decoder_mode0.train()
decoder_mode1.train()

for epoch in range(5):  # 训练5个 epoch 即可初见效果
    total_loss = 0
    for imgs, _ in train_loader:
        imgs = imgs.to(DEVICE)
        
        # 训练模式 0
        latents_0 = encoder(imgs)
        # 模拟前向传播中的量化误差，进行直通估计（STE）简化：直接用量化前特征训练
        recon_0 = decoder_mode0(latents_0)
        loss_0 = criterion_mse(recon_0, imgs)
        
        # 训练模式 1
        latents_1 = encoder(imgs)
        recon_1 = decoder_mode1(latents_1 * (latents_1 > 0.4).float()) # 模拟稀疏化特征
        loss_1 = criterion_mse(recon_1, imgs)
        
        loss = loss_0 + loss_1
        ae_optimizer.zero_grad()
        loss.backward()
        ae_optimizer.step()
        
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/5, AE Loss: {total_loss/len(train_loader):.4f}")


# ==========================================
# 5. 采集比特流数据，准备训练 1D CNN 分类器
# ==========================================
print("正在生成比特流分类训练数据集...")
encoder.eval()

def collect_bitstream_dataset(loader, num_batches=150):
    X_bits = []
    y_labels = []
    
    with torch.no_grad():
        for i, (imgs, _) in enumerate(loader):
            if i >= num_batches: break
            imgs = imgs.to(DEVICE)
            latents = encoder(imgs)
            
            # 生成模式 0 比特流 (标签 0)
            bits_0 = quantize_and_encode(latents, mode=0)
            for b in bits_0:
                X_bits.append([float(char) for char in b])
                y_labels.append(0)
                
            # 生成模式 1 比特流 (标签 1)
            bits_1 = quantize_and_encode(latents, mode=1)
            for b in bits_1:
                X_bits.append([float(char) for char in b])
                y_labels.append(1)
                
    return torch.tensor(X_bits), torch.tensor(y_labels, dtype=torch.long)

X_train_bits, y_train_labels = collect_bitstream_dataset(train_loader)
bit_dataset = TensorDataset(X_train_bits, y_train_labels)
bit_loader = DataLoader(bit_dataset, batch_size=64, shuffle=True)


# ==========================================
# 6. 定义与训练 1D CNN 隐式分类器
# ==========================================
class Bitstream1DCNN(nn.Module):
    def __init__(self):
        super(Bitstream1DCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3), # 512 -> 256
            nn.ReLU(),
            nn.MaxPool1d(2), # 256 -> 128
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2), # 128 -> 64
            nn.ReLU(),
            nn.MaxPool1d(2) # 64 -> 32
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = x.unsqueeze(1) # 增加通道维度 (Batch, 1, 512)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

classifier = Bitstream1DCNN().to(DEVICE)
clf_optimizer = optim.Adam(classifier.parameters(), lr=0.001)
criterion_clf = nn.CrossEntropyLoss()

print("开始训练 1D CNN 隐式分类器...")
classifier.train()
for epoch in range(5):
    clf_loss = 0
    correct = 0
    total = 0
    for batch_x, batch_y in bit_loader:
        batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
        
        outputs = classifier(batch_x)
        loss = criterion_clf(outputs, batch_y)
        
        clf_optimizer.zero_grad()
        loss.backward()
        clf_optimizer.step()
        
        clf_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
        
    print(f"Classifier Epoch {epoch+1}/5, Loss: {clf_loss/len(bit_loader):.4f}, Acc: {correct/total*100:.2f}%")


# ==========================================
# 7. 端到端 Demo 演示 (盲解码测试)
# ==========================================
print("\n--- 开始端到端测试 (盲解码) ---")
encoder.eval()
decoder_mode0.eval()
decoder_mode1.eval()
classifier.eval()

# 从测试集中取一张图
test_img, _ = test_dataset[0]
test_img = test_img.unsqueeze(0).to(DEVICE)

# 随机选择一种编码格式进行压缩
chosen_mode = np.random.choice([0, 1])
print(f"[编码端] 实际选择的压缩模式: 模式 {chosen_mode} ({'稠密' if chosen_mode == 0 else '稀疏'}模式)")

# 编码端输出比特流
latent = encoder(test_img)
bitstream_list = quantize_and_encode(latent, mode=chosen_mode)
transmitted_bitstream = bitstream_list[0]  # 模拟在信道中传输的 512-bit 字符串
print(f"[信道传输] 传输的比特流 (前40位): {transmitted_bitstream[:40]}...")

# ------------------------------------------
# 解码端启动（此时解码端完全不知道 chosen_mode 是多少）
# ------------------------------------------

# 1. 转换比特流为张量，送入分类器
eval_tensor = torch.tensor([float(char) for char in transmitted_bitstream], dtype=torch.float32).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    clf_output = classifier(eval_tensor)
    _, predicted_mode = torch.max(clf_output, 1)
    predicted_mode = predicted_mode.item()

print(f"[解码端 - 隐式分类器识别成功] 预测得到的编码模式为: 模式 {predicted_mode}")

# 2. 根据识别结果，反量化并选择对应的解码器进行图像重建
dequantized_latent = decode_and_dequantize([transmitted_bitstream])

with torch.no_grad():
    if predicted_mode == 0:
        reconstructed_img = decoder_mode0(dequantized_latent)
    else:
        reconstructed_img = decoder_mode1(dequantized_latent)

# 计算重建误差 (MSE)
mse_error = criterion_mse(reconstructed_img, test_img).item()
print(f"[解码端 - 重建完成] 重建误差 (MSE): {mse_error:.6f}")
if predicted_mode == chosen_mode:
    print(">> 测试结论: 隐式分类准确，图像成功恢复。")
else:
    print(">> 测试结论: 分类错误，图像可能恢复失败。")