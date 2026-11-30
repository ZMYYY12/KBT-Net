# Deep Learning for Urban Visual Pollution Classification


> 官方PyTorch实现 | 论文处于投刊阶段，标题：《A Novel Deep Learning Framework for Urban Visual Pollution Classification in Urban Governance》  


> 提出改进模型，基于PyTorch框架实现三类城市视觉污染（垃圾堆积、道路坑洼、破损广告牌）的高精度识别，助力城市治理中的智能化巡检与精细化视觉污染管理。  


## 1. 研究背景与模型定位  

城市视觉污染是城市治理的重要问题，垃圾堆积、道路坑洼、破损广告牌等问题影响市容并带来安全隐患，传统人工巡检效率低、覆盖有限。现有深度学习方法多针对单一污染类型，且模型参数量大，在光照变化、遮挡和复杂建筑背景下鲁棒性不足，难以部署到巡检车、无人机等边缘设备。  

本文提出**Improved ViT+KAN+BiFormer**，通过KAN的非线性函数逼近与BiFormer双向动态稀疏注意力，解决城市视觉污染“多类别区分难、复杂背景干扰大”的问题。模型基于PyTorch框架实现，采用简化Vision Transformer架构，集成KAN与BiFormer，实现多尺度特征高效建模，在三类城市视觉污染数据集上取得93.1%总体识别准确率，为城市治理智能化巡检提供高效方案。  


## 2. 核心创新点  

 
1.**双重模块协同机制**：
- **KAN非线性前馈网络**：基于Kolmogorov-Arnold表示理论，以可学习的B样条函数替代传统MLP中的线性层，实现更灵活的非线性特征变换；
- **BiFormer注意力模块**：在Transformer Block的自注意力位置引入双向注意力结构建模token间相关性，配合残差连接完成全局特征交互；

2. **分层特征学习架构**：
- **多层Transformer Block堆叠**：共6个Block，每层依次包含LayerNorm、注意力机制与前馈网络，逐步抽象语义特征；
- **Patch Embedding预处理**：将224×224图像按16×16分辨率分块，经卷积线性投影得到序列化token表示；
- **残差与层归一化**：每个Block通过残差连接 + LayerNorm，实现特征的稳定传递与跨层融合。

3. **训练优化策略**：
- **渐进式学习率调度**：采用 CosineAnnealingWarmRestarts 余弦退火重启策略，训练过程中动态衰减学习率；
- **分层参数优化**：KAN 层与主干网络采用分组参数、独立学习率（主干 3e-4，KAN 层 1e-5），避免预训练特征被破坏；
- **类别平衡损失**：针对三类样本不均衡，在交叉熵损失中按各类样本数反比设置类别权重，缓解多数类偏置。



## 3. 实验数据集：三类城市视觉污染数据集  

### 3.1 数据集概况  

本研究基于三类城市视觉污染数据集，包含垃圾堆积、道路坑洼、破损广告牌三类城市治理典型场景，共5000张图像，图像原始分辨率多为1920×1080，训练时统一缩放裁剪至 224×224以适配模型输入。

| 数据集名称 | 包含类别 | 图像总数 | 图像分辨率 | 数据分布（训练:验证:测试） |
|------------|-------------------------|----------|------------|-----------------------|
| 三类城市视觉污染数据集 | 垃圾堆积（GARBAGE）、路面坑洼（POTHOLES）、破损广告牌（BAD_BILLBOARD）| 5,000 | 原始1920×1080，统一resize至224×224 | 3:1:1 |  


### 3.2 数据集结构    

1. **文件夹组织**：  
```  
datasets/  
├── BAD_BILLBOARD/       # 破损广告牌图像  
├── GARBAGE/          # 垃圾堆积图像  
├── POTHOLES/         # 路面坑洼图像  
            
```  


## 4. 实验环境配置  

### 4.1 依赖安装  

推荐使用Anaconda创建虚拟环境，确保依赖版本匹配（PyTorch框架核心依赖）：  

```bash  
# 1. 创建并激活虚拟环境  
conda create -n VKB-torch python=3.9
conda activate VKB-torch  

# 2. 安装PyTorch（支持GPU/CPU，示例为CPU版本）  
pip install torch==2.8.0+cpu torchvision==0.23.0+cpu
# 3. 安装其他依赖库   
pip install numpy==1.23.5 pillow==11.3.0 matplotlib==3.5.2
pip install pandas==1.4.4 scikit-learn==1.0.2 opencv-python==4.13.0
pip install tqdm==4.67.1 tensorboard==2.11.2
```  

## 5 代码使用说明  

### 5.1 模型训练  

运行`train.py`脚本启动训练，支持通过参数调整训练配置，示例命令：  

```bash  
#启用KAN和BiFormer
python train.py \
  --use-biformer \
  --use-kan \
  --num_classes 3 \
  --data-path ./datasets \   # 数据集根目录
  --batch-size 2 \
  --epochs 50 \
  --lr 3e-4 \
  --kan-lr 1e-5 \
  --device cpu
#冻结训练
python train.py \
  --use-biformer \
  --use-kan \
  --freeze-kan \
  --freeze-biformer \
  --num_classes 3 \
  --data-path ./datasets \   # 数据集根目录
  --batch-size 2 \
  --epochs 50 \
  --lr 3e-4 \
  --device cpu
```  


#### 关键参数说明：  

| 参数名 | 含义 | 默认值 |
|-----------------|---------------------------------------|-----------------|
| `--data_dir` | 数据集根目录路径 | `./datasets` |
| `--epochs` | 训练轮数 | 50 |
| `--batch_size` | 批次大小（根据显存调整，8/16/32） |8 |
| `--lr` | 初始学习率 | 1e-4 |
| `--save_dir` | 训练权重保存目录（.pyh格式） | `./weights` |
| `--device` | 训练设备（`GPU`或`CPU`） | `CPU` |  



### 5.2 模型预测  

使用训练好的权重进行单张大豆叶片图像预测，运行`predict.py`脚本，示例命令：  

```bash  
python predict.py\
--image-path ./examples/datasets/test/BAD_BILLBOARD/BAD_BILLBOARD_001jpg\  # 输入图像路径
--weight_path ./weights/best_model.pth \  # 预训练权重路径
--device CPU  
```  


#### 预测输出示例：  

```  
输入图像路径： ./examples/datasets/test/BAD_BILLBOARD/BAD_BILLBOARD_001jpg\  
预测类别：BAD_BILLBOARD  
置信度：0.9662  
```  


## 6. 项目文件结构  
 
```  
KBTNet/
├── datasets/                    # 三类城市视觉污染数据集
├── vit_model.py                 # 整体模型实现（ViT + KAN + BiFormer）
├── ViT_base_model.py            # 原始 ViT 模型参考实现
├── biformer.py                  # BiFormer 注意力机制实现
├── kan.py                       # KAN（Kolmogorov-Arnold 网络）实现
├── my_dataset.py                # 自定义数据集加载器
├── class_indices.json           # 类别编号映射表
├── utils.py                     # 训练/验证工具函数与混淆矩阵统计
├── train.py                     # 模型训练脚本（PyTorch）
├── predict.py                   # 模型预测脚本（PyTorch）
├── vit_base_patch16_224_in21k.pth  # ImageNet-21k 预训练权重
├── weights_pothole/             # 训练保存的最优权重 best_model.pth
└── README.md                    # 项目说明文档
```

## 7. 已知问题与注意事项  

1. **框架适配**：本项目基于PyTorch 2.8.0 + torchvision 0.23.0和 Vision Transformer 架构；
2.**输入尺寸**：模型固定输入为224×224×3，训练和预测时会自动进行resize和中心裁剪；
3.**模块配置**：通过命令行--use-biformer、--use-kan灵活启用BiFormer注意力与KAN前馈网络；不指定时使用标准ViT主干；
4.**数据集扩展**：新增类别时，需补充对应图像、更新class_indices.json，并将--num_classes改为新类别数；
5.**训练策略**：支持分层冻结（--freeze-kan / --freeze-biformer / --freeze-all）、迁移学习（加载ImageNet-21k预训练权重）、分组学习率（主干与KAN层分别设学习率）及余弦退火重启调度。

## 8. 引用与联系方式  

### 8.1 引用方式  

论文处于投刊阶段，正式发表后将更新BibTeX引用格式，当前可临时引用：  

```bibtex  
@article{Improved ViT+KAN+BiFormer_Urban_Visual_Pollution,  
title={A Novel Deep Learning Framework for Urban Visual Pollution Classification in Urban Governance},  
  author={[作者姓名，待发表时补充]},  
  journal={[期刊名称，待录用后补充]},  
  year={2026},  
  note={Manuscript submitted for publication}  
}  
```  


### 8.2 联系方式  

若遇到代码运行问题或学术交流需求，请联系：  
- 邮箱：zhumengyuan@huuc.edu.cn 
- GitHub Issue：直接在本仓库提交Issue，会在1-3个工作日内回复。
