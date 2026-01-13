from PIL import Image
import os


def merge_images(folder1, folder2, output_folder):
    # 遍历第一个文件夹，获取所有图书图片文件
    files1 = os.listdir(folder1)
    # 遍历第二个文件夹，获取所有图书图片文件
    files2 = os.listdir(folder2)

    # 比较两个文件夹中的图片文件，找到名称相同的图片
    common_files = set(files1) & set(files2)

    for file in common_files:
        # 使用Pillow加载这两张名称相同的图片
        image1 = Image.open(os.path.join(folder1, file))
        image2 = Image.open(os.path.join(folder2, file))

        # 创建一个新的空白图片，宽度为两张图片的宽度之和，高度为其中任意一张图片的高度
        new_width = image1.width + image2.width
        new_height = max(image1.height, image2.height)
        new_image = Image.new("RGB", (new_width, new_height))

        # 将第一张图片绘制到新图片的左侧
        new_image.paste(image1, (0, 0))

        # 将第二张图片绘制到新图片的右侧
        new_image.paste(image2, (image1.width, 0))

        # 保存新图片到指定的位置
        new_image.save(os.path.join(output_folder, file))


# 使用示例
folder1 = r"/data/vllm/hunyuan_ocr_results"
folder2 = r"/data/vllm/paddleocr_results"
output_folder = r"/data/vllm/contact_results"

if not os.path.exists(output_folder):
    os.mkdir(output_folder)

merge_images(folder1, folder2, output_folder)
