import os
import cv2
import matplotlib
matplotlib.use('agg')
import argparse
import shutil


os.environ["CUDA_VISIBLE_DEVICES"] = '0'
parser = argparse.ArgumentParser(description='Training')
parser.add_argument('--input_data_dir',default=r'D:\Datasets\University1652\test_multiheight\Long',type=str, help='./test_data')
parser.add_argument('--save_data_dir',default=r'D:\Datasets\University1652\test_multiheight\Long_plus150',type=str, help='./test_data')
opt = parser.parse_args()


img_class_list = os.listdir(os.path.join(opt.input_data_dir,'query_drone')) # len(img_class_list)=701
# img_name_list = os.listdir(os.path.join(opt.input_data_dir,'query_drone','0000'))


for i in img_class_list:
    img_name_list = os.listdir(os.path.join(opt.input_data_dir, 'query_drone', i))
    for img_n in img_name_list:
        # print(i)
        print(img_n)
        imgpath = os.path.join(opt.input_data_dir, 'query_drone' + '/' + i)
        imgpath = os.path.join(imgpath, img_n)
        # print(imgpath)
        img = cv2.imread(imgpath)  # 用cv2加载原始图像


        # for short
        # img = img[150:362,150:362]
        # img = cv2.resize(img, (512,512))

        # for long
        img = cv2.copyMakeBorder(img,150,150,150,150,cv2.BORDER_REFLECT)
        img = cv2.resize(img, (512, 512))


        if not os.path.exists(opt.save_data_dir + '/' + "query_drone" + '/' + i):
            os.makedirs(opt.save_data_dir + '/' + "query_drone" + '/' + i)
        cv2.imwrite(opt.save_data_dir + '/' + "query_drone" + '/' + i + '/' + img_n, img)


# copy other imageCD

# filename_list = ["gallery_drone","gallery_satellite","query_satellite"]
# for i in filename_list:
#     source_path = os.path.join(opt.input_data_dir,i)
#     target_path = os.path.join(opt.save_data_dir,i)
#     shutil.copytree(source_path, target_path)