import torch
import cv2
import os
from model import build_improved_faster_rcnn
from data_loader import REVERSE_CLASS_MAP
from PIL import Image
from torchvision import transforms

# 配置
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_PATH = 'best_model.pth'  # 训练好的模型路径
CONF_THRESHOLD = 0.5  # 置信度阈值（筛选有效检测结果）
OUTPUT_DIR = 'infer_results'  # 推理结果保存目录

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. 加载模型
model = build_improved_faster_rcnn(num_classes=6).to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f'模型加载完成，最优mAP：{checkpoint["best_mAP"]:.4f}')


# 2. 图像预处理函数
def preprocess_image(image_path):
    """预处理单张图像"""
    image = Image.open(image_path).convert('RGB')
    # 转换为tensor并归一化
    img_tensor = transforms.ToTensor()(image).unsqueeze(0).to(DEVICE)
    return image, img_tensor


# 3. 推理函数
def infer_single_image(image_path):
    """对单张图像进行缺陷检测"""
    # 预处理
    image, img_tensor = preprocess_image(image_path)
    img_width, img_height = image.size

    # 推理
    with torch.no_grad():
        outputs = model(img_tensor)

    # 解析结果（筛选置信度>阈值的检测框）
    boxes = outputs[0]['boxes'].cpu().numpy()
    labels = outputs[0]['labels'].cpu().numpy()
    scores = outputs[0]['scores'].cpu().numpy()
    valid_idx = scores > CONF_THRESHOLD

    # 有效检测结果
    valid_boxes = boxes[valid_idx]
    valid_labels = labels[valid_idx]
    valid_scores = scores[valid_idx]

    # 绘制检测结果
    image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    for box, label, score in zip(valid_boxes, valid_labels, valid_scores):
        x1, y1, x2, y2 = map(int, box)
        cls_name = REVERSE_CLASS_MAP[label]
        # 绘制边界框（黄色）
        cv2.rectangle(image_np, (x1, y1), (x2, y2), (0, 255, 255), 2)
        # 绘制标签（蓝色背景+白色文字）
        label_text = f'{cls_name} {score:.2f}'
        cv2.putText(
            image_np, label_text, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

    # 保存结果图像
    img_name = os.path.basename(image_path)
    save_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(save_path, image_np)

    # 输出文字结果
    results = []
    for box, label, score in zip(valid_boxes, valid_labels, valid_scores):
        results.append({
            '缺陷类别': REVERSE_CLASS_MAP[label],
            '置信度': round(score.item(), 4),
            '锚点框坐标（x1,y1,x2,y2）': list(map(round, box.tolist()))
        })

    return results, save_path


# 4. 批量推理函数
def batch_infer(image_dir):
    """对文件夹内所有图像进行批量推理"""
    image_ext = ['bmp', 'jpg', 'jpeg', 'png']
    image_paths = [
        os.path.join(image_dir, f) for f in os.listdir(image_dir)
        if f.split('.')[-1].lower() in image_ext
    ]

    print(f'发现 {len(image_paths)} 张图像，开始批量推理...')
    all_results = {}
    for img_path in image_paths:
        img_name = os.path.basename(img_path)
        results, save_path = infer_single_image(img_path)
        all_results[img_name] = results
        print(f'已处理：{img_name}，结果保存至：{save_path}')

    # 保存文字结果到JSON文件
    import json
    json_save_path = os.path.join(OUTPUT_DIR, 'infer_results.json')
    with open(json_save_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f'\n所有推理结果已保存至：{OUTPUT_DIR}')
    return all_results


# 5. 示例调用
if __name__ == '__main__':
    # 方式1：单张图像推理
    single_image_path = 'IMAGES/scratch_001.jpg'  # 替换为实际图像路径
    if os.path.exists(single_image_path):
        results, save_path = infer_single_image(single_image_path)
        print(f'\n单张图像推理结果：')
        for res in results:
            print(res)
        print(f'结果图像保存至：{save_path}')

    # 方式2：批量推理（IMAGES文件夹内所有图像）
    # batch_results = batch_infer('IMAGES')