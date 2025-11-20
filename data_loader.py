import torch
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image, ImageDraw
import numpy as np
from torchvision import transforms
from lxml import etree

# 关键修改：CLASS_MAP 适配XML中的类别名称（NEU数据集标准类别）
CLASS_MAP = {
    'crazing': 0,  # 开裂（对应XML中的crazing）
    'inclusion': 1,  # 夹杂（对应XML中的inclusion）
    'patches': 2,  # 斑块（对应XML中的patches）
    'pitted_surface': 3,  # 点蚀（对应XML中的pitted_surface）
    'rolled-in_scale': 4,  # 氧化铁皮压入（对应XML中的rolled_in_scale）
    'scratches': 5  # 划痕（对应XML中的scratches）
}
REVERSE_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}


class SteelDefectDataset(Dataset):
    def __init__(self, txt_path, transform=None, train=True):
        """
        读取txt文件中的图像与标注路径，解析XML标注
        :param txt_path: 训练/验证/测试集的txt文件路径
        :param transform: 数据增强变换
        :param train: 是否为训练集（控制数据增强和无标注过滤）
        """
        self.file_list = self._read_txt(txt_path)
        # 训练集过滤无标注的文件（仅保留有标注的图像路径）
        if train:
            self.file_list = self._filter_empty_annotations(self.file_list)
        self.transform = transform
        self.train = train

    def _read_txt(self, txt_path):
        """读取txt文件，返回（图像路径，XML路径）列表"""
        file_list = []
        with open(txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if line:
                    img_path, xml_path = line.split()
                    file_list.append((img_path, xml_path))
        return file_list

    def _filter_empty_annotations(self, file_list):
        """过滤无标注的文件（仅保留有缺陷的样本）"""
        filtered_list = []
        for img_path, xml_path in file_list:
            # 解析XML，判断是否有有效标注
            boxes, _ = self._parse_xml(xml_path)
            if len(boxes) > 0:
                filtered_list.append((img_path, xml_path))
            else:
                print(f'训练集跳过无标注图像：{os.path.basename(img_path)}')
        print(f'过滤后训练集有效样本数：{len(filtered_list)}')
        return filtered_list

    def _parse_xml(self, xml_path):
        """解析XML文件，获取缺陷类别与边界框坐标（x1,y1,x2,y2）"""
        try:
            tree = etree.parse(xml_path)
            root = tree.getroot()
        except Exception as e:
            print(f'警告：解析XML文件 {xml_path} 失败，{e}')
            return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

        boxes = []
        labels = []
        for obj in root.findall('object'):
            try:
                # 获取类别（与XML中的name完全一致）
                cls_name = obj.find('name').text.strip()
                if cls_name not in CLASS_MAP:
                    print(f'警告：XML文件 {xml_path} 中存在未知类别 {cls_name}，跳过')
                    continue
                labels.append(CLASS_MAP[cls_name])

                # 获取边界框（xmin, ymin, xmax, ymax）
                bndbox = obj.find('bndbox')
                x1 = float(bndbox.find('xmin').text)
                y1 = float(bndbox.find('ymin').text)
                x2 = float(bndbox.find('xmax').text)
                y2 = float(bndbox.find('ymax').text)

                # 校验边界框坐标合法性
                if x1 >= x2 or y1 >= y2:
                    print(f'警告：{xml_path} 中边界框坐标异常（x1={x1}, y1={y1}, x2={x2}, y2={y2}），跳过该缺陷')
                    continue
                boxes.append([x1, y1, x2, y2])
            except Exception as e:
                print(f'警告：解析XML文件 {xml_path} 中的某个缺陷失败，{e}')
                continue

        return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path, xml_path = self.file_list[idx]

        # 读取图像（XML中depth=1为灰度图，convert('RGB')转为3通道适配模型）
        image = Image.open(img_path).convert('RGB')
        # 解析标注（训练集已过滤，boxes非空）
        boxes, labels = self._parse_xml(xml_path)

        # 数据增强（仅训练集）
        if self.train and self.transform:
            image, boxes, labels = self.transform(image, boxes, labels)

        # 转换为tensor
        image = transforms.ToTensor()(image)
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'labels': torch.tensor(labels, dtype=torch.int64)
        }

        return image, target



class DefectTransform:
    def __call__(self, image, boxes, labels):
        # 随机水平翻转
        if np.random.random() > 0.5:
            image = transforms.RandomHorizontalFlip(p=1)(image)
            w = image.width
            # 翻转边界框x坐标（boxes已非空）
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        # 随机旋转（-15°~15°）
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            image, boxes = self._rotate_image_and_boxes(image, boxes, angle)

        return image, boxes, labels

    def _rotate_image_and_boxes(self, image, boxes, angle):
        """无cv2实现图像旋转和边界框调整"""
        w, h = image.size
        center = (w / 2, h / 2)

        # 1. 旋转图像（用PIL）
        image_rotated = image.rotate(angle, center=center, expand=True)
        new_w, new_h = image_rotated.size

        # 2. 计算旋转矩阵（仿射变换）
        angle_rad = np.radians(angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        # 旋转矩阵（包含平移，使图像居中）
        M = np.array([
            [cos_a, -sin_a, center[0] - center[0] * cos_a + center[1] * sin_a],
            [sin_a, cos_a, center[1] - center[0] * sin_a - center[1] * cos_a]
        ])

        # 3. 调整边界框坐标
        rotated_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box
            # 边界框四个顶点
            points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            # 应用旋转矩阵（添加齐次坐标）
            points_hom = np.hstack([points, np.ones((4, 1))])
            points_rot = M @ points_hom.T
            points_rot = points_rot.T

            # 重新计算边界框
            x_min = max(0, np.min(points_rot[:, 0]))
            y_min = max(0, np.min(points_rot[:, 1]))
            x_max = min(new_w, np.max(points_rot[:, 0]))
            y_max = min(new_h, np.max(points_rot[:, 1]))
            rotated_boxes.append([x_min, y_min, x_max, y_max])

        return image_rotated, np.array(rotated_boxes, dtype=np.float32)


# 数据加载函数（供训练/测试调用）
def get_data_loaders(train_txt, val_txt, test_txt, batch_size=8):
    # 训练集数据增强
    train_transform = DefectTransform()
    train_dataset = SteelDefectDataset(
        txt_path=train_txt,
        transform=train_transform,
        train=True
    )
    val_dataset = SteelDefectDataset(
        txt_path=val_txt,
        train=False
    )
    test_dataset = SteelDefectDataset(
        txt_path=test_txt,
        train=False
    )

    # 定义collate_fn处理不同样本的缺陷数量差异
    def collate_fn(batch):
        return tuple(zip(*batch))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # 禁用多进程，避免Windows冲突
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


# 测试数据加载
if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_data_loaders(
        train_txt='train.txt',
        val_txt='val.txt',
        test_txt='test.txt',
        batch_size=2
    )
    print(f'训练集批次数量：{len(train_loader)}')
    print(f'验证集批次数量：{len(val_loader)}')
    print(f'测试集批次数量：{len(test_loader)}')

    # 查看单个样本
    for images, targets in train_loader:
        print(f'图像形状：{images[0].shape}')
        print(f'边界框：{targets[0]["boxes"]}')
        print(f'类别标签：{targets[0]["labels"]}')
        break