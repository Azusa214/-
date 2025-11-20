import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import os
from model import build_improved_faster_rcnn
from data_loader import get_data_loaders
from torchmetrics.detection.mean_ap import MeanAveragePrecision

# 环境配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f'使用设备：{device}')
if torch.cuda.is_available():
    print(f'GPU数量：{torch.cuda.device_count()}')

# 超参数配置
BATCH_SIZE = 1
EPOCHS = 4
LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0001
STEP_SIZE = 1  # 学习率衰减步长
GAMMA = 0.5
# 学习率衰减系数
SAVE_PATH = 'best_model.pth'  # 最优模型保存路径


# 4. 训练函数
def train_one_epoch(model, optimizer, loader, device, epoch):
    model.train()
    total_loss = 0.0
    for batch_idx, (images, targets) in enumerate(loader):
        # 数据移至设备
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # 前向传播计算损失
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # 反向传播与优化
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        # 打印训练信息
        if (batch_idx + 1) % 10 == 0:
            print(f'Epoch [{epoch}/{EPOCHS}], Batch [{batch_idx + 1}/{len(loader)}], '
                  f'Loss: {losses.item():.4f}, Avg Loss: {total_loss / (batch_idx + 1):.4f}')

    avg_loss = total_loss / len(loader)
    print(f'Epoch [{epoch}] 训练完成，平均损失：{avg_loss:.4f}')
    return avg_loss


# 5. 评估函数（计算mAP）
def evaluate_model(model, loader, device, epoch):
    model.eval()
    metric = MeanAveragePrecision(class_metrics=True)  # 计算每类AP

    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # 模型推理
            outputs = model(images)

            # 转换为CPU张量（适配torchmetrics）
            outputs_cpu = [{
                'boxes': out['boxes'].cpu(),
                'labels': out['labels'].cpu(),
                'scores': out['scores'].cpu()
            } for out in outputs]
            targets_cpu = [{
                'boxes': t['boxes'].cpu(),
                'labels': t['labels'].cpu()
            } for t in targets]

            # 更新指标
            metric.update(outputs_cpu, targets_cpu)

    # 计算指标
    results = metric.compute()
    mAP = results['map'].item()
    class_ap = results['map_per_class'].numpy()

    # 打印评估结果
    print(f'\nEpoch [{epoch}] 验证集评估结果：')
    print(f'整体mAP：{mAP:.4f}')
    class_names = ['RS', 'Pa', 'Cr', 'PS', 'In', 'Sc']
    for cls_name, ap in zip(class_names, class_ap):
        print(f'{cls_name} AP：{ap:.4f}')
    print('-' * 60)

    return mAP, class_ap


# ========== 关键：添加主函数保护 ==========
if __name__ == '__main__':
    # 1. 加载数据
    train_loader, val_loader, test_loader = get_data_loaders(
        train_txt='train.txt',
        val_txt='val.txt',
        test_txt='test.txt',
        batch_size=BATCH_SIZE
    )
    print(f'数据加载完成：训练集{len(train_loader)}批，验证集{len(val_loader)}批，测试集{len(test_loader)}批')

    # 2. 构建模型
    model = build_improved_faster_rcnn(num_classes=6).to(device)
    # 多GPU训练（如果有多个GPU）
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # 3. 配置优化器与学习率调度器
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)

    # 6. 主训练流程
    best_mAP = 0.0
    print('开始训练...')
    for epoch in range(1, EPOCHS + 1):
        # 训练一个epoch
        train_one_epoch(model, optimizer, train_loader, device, epoch)

        # 验证集评估
        current_mAP, _ = evaluate_model(model, val_loader, device, epoch)

        # 学习率衰减
        scheduler.step()

        # 保存最优模型
        if current_mAP > best_mAP:
            best_mAP = current_mAP
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_mAP': best_mAP
            }, SAVE_PATH)
            print(f'保存最优模型（mAP：{best_mAP:.4f}）到 {SAVE_PATH}')

    # 7. 测试集最终评估
    print('\n训练完成！开始测试集最终评估...')
    checkpoint = torch.load(SAVE_PATH)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_mAP, test_class_ap = evaluate_model(model, test_loader, device, epoch='Final')

    # 打印测试集最终结果
    print(f'\n测试集最终结果：')
    print(f'测试集mAP：{test_mAP:.4f}')
    class_names = ['RS', 'Pa', 'Cr', 'PS', 'In', 'Sc']
    for cls_name, ap in zip(class_names, test_class_ap):
        print(f'{cls_name} AP：{ap:.4f}')