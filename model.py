import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
from torchvision.ops import DeformConv2d, Conv2dNormActivation, MultiScaleRoIAlign
import torch.nn.functional as F


# 1. 可变形卷积模块（适配不规则缺陷）
class DeformableConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.stride = stride
        self.padding = padding
        # 预测偏移量（2*k*k个通道，k为卷积核大小）
        self.offset_conv = Conv2dNormActivation(
            in_channels, 2 * kernel_size * kernel_size,
            kernel_size=kernel_size, stride=stride, padding=padding,
            activation_layer=nn.ReLU
        )
        # 可变形卷积层
        self.deform_conv = DeformConv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 预测偏移量
        offset = self.offset_conv(x)
        # 可变形卷积计算
        x = self.deform_conv(x, offset)
        x = self.relu(x)
        return x


# 2. 改进ResNet-50主干网络（添加可变形卷积）
class ResNet50Deformable(nn.Module):
    def __init__(self):
        super().__init__()
        # 加载预训练ResNet-50（适配TorchVision 0.13+）
        resnet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        # 提取基础层
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        # 保持layer1不变，替换layer2-layer4的3×3卷积为可变形卷积
        self.layer1 = resnet.layer1
        self.layer2 = self._replace_conv(resnet.layer2)
        self.layer3 = self._replace_conv(resnet.layer3)
        self.layer4 = self._replace_conv(resnet.layer4)

    def _replace_conv(self, layer):
        """替换layer中的普通3×3卷积为可变形卷积"""
        for block in layer:
            for name, module in block.named_modules():
                if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
                    # 构建可变形卷积块
                    deform_block = DeformableConvBlock(
                        in_channels=module.in_channels,
                        out_channels=module.out_channels,
                        stride=module.stride,
                        padding=module.padding
                    )
                    # 复制预训练权重
                    deform_block.deform_conv.weight = module.weight
                    if module.bias is not None:
                        deform_block.deform_conv.bias = module.bias
                    # 替换原卷积层
                    setattr(block, name, deform_block)
        return layer

    def forward(self, x):
        # 前向传播，输出多尺度特征图
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)  # 256通道
        x2 = self.layer2(x1)  # 512通道
        x3 = self.layer3(x2)  # 1024通道
        x4 = self.layer4(x3)  # 2048通道
        return x1, x2, x3, x4


# 3. CBAM注意力模块（后续可用于box_head，暂不用于RPN）
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        # 空间注意力
        self.spatial_conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道注意力计算
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att

        # 空间注意力计算
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial = torch.max(x, dim=1, keepdim=True)[0]
        spatial_att = self.sigmoid(self.spatial_conv(torch.cat([avg_spatial, max_spatial], dim=1)))
        x = x * spatial_att
        return x


# 4. 自定义主干网络（包含ResNet50+可变形卷积+FPN）
class ResNet50FPNDeformable(nn.Module):
    def __init__(self):
        super().__init__()
        # 基础主干（ResNet50+可变形卷积）
        self.base_backbone = ResNet50Deformable()
        # FPN特征金字塔（输出通道数256）
        self.fpn = torchvision.ops.FeaturePyramidNetwork(
            in_channels_list=[256, 512, 1024, 2048],
            out_channels=256
        )
        # 关键：指定FPN输出通道数（Faster-RCNN要求）
        self.out_channels = 256

    def forward(self, x):
        # 基础主干输出多尺度特征
        x1, x2, x3, x4 = self.base_backbone(x)
        # FPN融合特征（返回字典：{0: 尺度0, 1: 尺度1, 2: 尺度2, 3: 尺度3}）
        fpn_features = self.fpn({
            '0': x1, '1': x2, '2': x3, '3': x4
        })
        # 返回字典格式特征图
        return fpn_features


# 5. 构建改进Faster-RCNN模型（简化RPN头部，用默认实现）
# 5. 构建改进Faster-RCNN模型（简化RPN头部，用默认实现）
def build_improved_faster_rcnn(num_classes=6):
    # 主干网络：返回字典格式特征图（4个尺度）
    backbone = ResNet50FPNDeformable()

    # 关键修改：AnchorGenerator参数格式改为嵌套元组，与4个特征图尺度匹配
    anchor_generator = AnchorGenerator(
        # sizes：4组锚点尺寸，对应4个特征图（从大到小），每组2个尺寸覆盖不同缺陷大小
        sizes=((8, 16), (16, 32), (32, 64), (64, 128)),
        # aspect_ratios：每个尺度都用3种宽高比（0.5→窄长，1.0→正方形，2.0→宽扁）
        aspect_ratios=((0.5, 1.0, 2.0), (0.5, 1.0, 2.0), (0.5, 1.0, 2.0), (0.5, 1.0, 2.0))
    )

    # ROI池化层（多尺度ROI对齐）
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=['0', '1', '2', '3'],  # 与FPN输出的4个尺度键一致
        output_size=7,
        sampling_ratio=2
    )

    # 用TorchVision默认的RPNHead（自动处理多尺度特征图）
    rpn_head = RPNHead(
        in_channels=backbone.out_channels,
        num_anchors=anchor_generator.num_anchors_per_location()[0]
    )

    # Box头部（分类和回归头，保留CBAM优化）
    box_head = nn.Sequential(
        Conv2dNormActivation(256, 256, 3, padding=1, activation_layer=nn.ReLU),
        CBAM(256),
        nn.Flatten(),
        nn.Linear(256 * 7 * 7, 1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(1024, 1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5)
    )

    # 构建Faster-RCNN（num_classes设为None，由box_predictor指定）
    model = FasterRCNN(
        backbone=backbone,
        num_classes=None,
        rpn_anchor_generator=anchor_generator,
        rpn_head=rpn_head,
        box_roi_pool=roi_pooler,
        box_head=box_head,
        box_predictor=torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_channels=1024,
            num_classes=num_classes
        )
    )
    return model

# 测试模型构建（可选运行）
if __name__ == '__main__':
    model = build_improved_faster_rcnn(num_classes=6)
    # 模拟输入（batch_size=2，3通道，200×200图像）
    x = [torch.randn(3, 200, 200), torch.randn(3, 200, 200)]
    # 训练模式输出（损失字典）
    targets = [
        {'boxes': torch.randn(2, 4), 'labels': torch.tensor([0, 1], dtype=torch.int64)},
        {'boxes': torch.randn(1, 4), 'labels': torch.tensor([2], dtype=torch.int64)}
    ]
    loss_dict = model(x, targets)
    print('模型训练模式输出（损失）：', {k: v.item() for k, v in loss_dict.items()})

    # 评估模式输出（检测结果）
    model.eval()
    with torch.no_grad():
        outputs = model(x)
    print('模型评估模式输出（检测结果）：', outputs[0].keys())