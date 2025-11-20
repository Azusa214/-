
import os
import random

# 要读的文件（配置路径）
path = '.'
image_path = path + '/IMAGES'
# 要写的文件
ftrainval = open(path + '/trainval.txt', 'w')
ftest = open(path + '/test.txt', 'w')
ftrain = open(path + '/train.txt', 'w')
fval = open(path + '/val.txt', 'w')

trainval_percent = 0.1
train_percent = 0.9

total_images = []
for x in os.listdir(image_path):
    # 判断是否为图片格式
    if x[-3:] == 'bmp' or x[-3:]=='jpg':
        total_images.append(x)

num = len(total_images)
list = range(num)
tv = int(num * trainval_percent)
tr = int(tv * train_percent)
trainval = random.sample(list, tv)
train = random.sample(trainval, tr)

def get_annotation_path(name):
    name = name.replace('/IMAGES', '/ANNOTATIONS')
    temp_index = name.rindex('.')
    name = name[0:temp_index] + ".xml"
    return name

for i in list:
    #name = total_images[i] + '\n'
    #name = image_path + '/' +name
    name = image_path + '/' + total_images[i]
    if i in trainval: # 10%
        ftrainval.write(name + ' ' + get_annotation_path(name) + '\n')
        if i in train:
            ftest.write(name + ' ' + get_annotation_path(name) + '\n')
        else:
            fval.write(name + ' ' + get_annotation_path(name) + '\n')
    else: # 90%
        ftrain.write(name + ' ' +get_annotation_path(name) + '\n')
ftrainval.close()
ftrain.close()
fval.close()
ftest.close()
print('数据集切分生成完成')