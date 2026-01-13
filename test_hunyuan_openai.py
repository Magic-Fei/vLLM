from openai import OpenAI
import base64
import os
import time
import cv2
from pathlib import Path
from typing import List


class HunyuanOCRClient:
    """使用 OpenAI SDK 调用混元 OCR 服务"""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8210", 
                 model_name: str = "HunyuanOCR"):
        """
        初始化客户端
        
        Args:
            server_url: vLLM 服务地址（不含 /v1）
            model_name: 模型名称
        """
        self.server_url = server_url.rstrip('/')
        self.model_name = model_name
        self.supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')
        
        # 初始化 OpenAI 客户端
        self.client = OpenAI(
            api_key="EMPTY",  # vLLM 不需要真实的 API key
            base_url=f"{self.server_url}/v1",
            timeout=3600
        )
        
        # 测试连接
        self._check_service()
    
    def _check_service(self):
        """检查服务是否可用"""
        try:
            # 尝试获取模型列表
            models = self.client.models.list()
            print(f"✅ 服务连接成功: {self.server_url}")
            print(f"   可用模型: {', '.join([m.id for m in models.data])}")
        except Exception as e:
            print(f"❌ 无法连接到服务: {e}")
            print(f"   请确保 vLLM 服务已启动在 {self.server_url}")
    
    def image_to_base64(self, image_path: str) -> str:
        """将图片转换为 base64 编码"""
        with open(image_path, "rb") as f:
            image_data = f.read()
            return base64.b64encode(image_data).decode('utf-8')
    
    def recognize_image(self, image_path: str, 
                       task_type: str = "general",
                       custom_prompt: str = None) -> dict:
        """
        识别单张图片
        
        Args:
            image_path: 图片文件路径
            task_type: 任务类型 (general/table/formula/chart/markdown)
            custom_prompt: 自定义提示词（如果提供，会覆盖 task_type）
            
        Returns:
            识别结果字典
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        # 转换图片为 base64
        image_base64 = self.image_to_base64(image_path)
        
        # 获取图片格式
        ext = Path(image_path).suffix.lower().lstrip('.')
        if ext == 'jpg':
            ext = 'jpeg'
        
        # 根据任务类型选择提示词
        prompts = {
            "general": "识别图片中的所有文字内容",
            "table": "识别图片中的表格，使用 HTML 格式输出",
            "formula": "识别图片中的公式，使用 LaTeX 格式输出",
            "chart": "识别并描述图片中的图表内容",
            "markdown": (
                "Extract all information from the main body of the document image "
                "and represent it in markdown format, ignoring headers and footers. "
                "Tables should be expressed in HTML format, formulas in the document "
                "should be represented using LaTeX format, and the parsing should be "
                "organized according to the reading order."
            )
        }
        
        # 使用自定义提示词或预设提示词
        prompt = custom_prompt if custom_prompt else prompts.get(task_type, prompts["general"])
        
        # 构建消息
        messages = [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{ext};base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
        
        # 发送请求
        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                extra_body={
                    "top_k": 1,
                    "repetition_penalty": 1.0
                }
            )
            elapsed_ms = (time.time() - start_time) * 1000
            
            # 提取结果
            text = response.choices[0].message.content
            
            return {
                "success": True,
                "text": text,
                "elapsed_ms": elapsed_ms,
                "task_type": task_type,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                "raw_response": response
            }
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            return {
                "success": False,
                "error": str(e),
                "elapsed_ms": elapsed_ms,
                "task_type": task_type
            }
    
    def recognize_with_url(self, image_url: str, 
                          task_type: str = "general",
                          custom_prompt: str = None) -> dict:
        """
        使用在线图片 URL 识别
        
        Args:
            image_url: 图片 URL
            task_type: 任务类型
            custom_prompt: 自定义提示词
            
        Returns:
            识别结果字典
        """
        # 根据任务类型选择提示词
        prompts = {
            "general": "Extract the text in the image",
            "markdown": (
                "Extract all information from the main body of the document image "
                "and represent it in markdown format, ignoring headers and footers. "
                "Tables should be expressed in HTML format, formulas in the document "
                "should be represented using LaTeX format, and the parsing should be "
                "organized according to the reading order."
            )
        }
        
        prompt = custom_prompt if custom_prompt else prompts.get(task_type, prompts["general"])
        
        # 构建消息
        messages = [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    },
                    {
                        "type": "text",
                        "text": "Extract the text in the image"
                    }
                ]
            }
        ]
        
        # 发送请求
        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                extra_body={
                    "top_k": 1,
                    "repetition_penalty": 1.0
                }
            )
            elapsed_ms = (time.time() - start_time) * 1000
            
            text = response.choices[0].message.content
            
            return {
                "success": True,
                "text": text,
                "elapsed_ms": elapsed_ms,
                "task_type": task_type,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            }
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            return {
                "success": False,
                "error": str(e),
                "elapsed_ms": elapsed_ms,
                "task_type": task_type
            }
    
    def draw_text_on_image(self, img, text):
        """在图片下部1/3区域绘制文字"""
        # 定义字体参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4  # 字体大小
        thickness = 1     # 文字粗细
        color = (205, 40, 0)  # 文字颜色（蓝色，BGR格式）
        
        # 获取图片尺寸
        height, width = img.shape[:2]
        # 计算文字绘制区域（下部1/3）
        text_area_height = height // 3
        text_y = height - text_area_height // 2  # 垂直居中于下部1/3区域
        
        # 自动换行处理（避免文字超出图片宽度）
        max_text_width = width - 20  # 左右留20像素边距
        words = text.split(' ')
        lines = []
        current_line = ""
        
        for word in words:
            # 预测当前行加上新单词的宽度
            (line_width, _), _ = cv2.getTextSize(current_line + word + ' ', font, font_scale, thickness)
            if line_width <= max_text_width:
                current_line += word + ' '
            else:
                lines.append(current_line.strip())
                current_line = word + ' '
        if current_line:
            lines.append(current_line.strip())
        
        # 绘制多行文字
        for i, line in enumerate(lines):
            # 每行文字Y坐标递增（根据字体高度调整）
            line_y = text_y + i * 15  # 行间距15像素
            # 文字左对齐，左边距10像素
            cv2.putText(
                img,
                line,
                (10, line_y),
                font,
                font_scale,
                color,
                thickness
            )
        
        return img
    
    def get_image_files(self, folder_path: str) -> List[str]:
        """获取文件夹中的所有图片文件"""
        if not os.path.isdir(folder_path):
            raise ValueError(f"路径 {folder_path} 不是有效的文件夹")
        
        image_files = []
        for file in os.listdir(folder_path):
            if file.lower().endswith(self.supported_extensions):
                image_files.append(os.path.join(folder_path, file))
        
        if not image_files:
            print(f"警告：在文件夹 {folder_path} 中未找到任何支持的图片文件")
        
        return sorted(image_files)
    
    def process_folder(self, folder_path: str, output_dir: str = "hunyuan_ocr_results",
                      task_type: str = "text", custom_prompt: str = None):
        """
        批量处理文件夹中的图片
        
        Args:
            folder_path: 图片文件夹路径
            output_dir: 输出结果文件夹
            task_type: 任务类型
            custom_prompt: 自定义提示词
        """
        os.makedirs(output_dir, exist_ok=True)
        
        image_files = self.get_image_files(folder_path)
        total = len(image_files)
        
        if total == 0:
            print("没有找到图片文件，退出处理")
            return
        
        print(f"\n找到 {total} 个图片文件，开始处理...\n")
        print("=" * 60)
        
        results = []
        total_time = 0
        success_count = 0
        error_count = 0
        
        for i, img_path in enumerate(image_files, 1):
            img_name = Path(img_path).name
            print(f"\n[{i}/{total}] 处理: {img_name}")
            
            try:
                result = self.recognize_image(img_path, task_type, custom_prompt)
                
                if result['success']:
                    text = result['text']
                    elapsed_ms = result['elapsed_ms']
                    
                    print(f"✅ 成功 - 耗时: {elapsed_ms:.0f} ms")
                    print(f"📊 Token 使用: {result['usage']['total_tokens']}")
                    print(f"📝 识别结果: {text[:150]}{'...' if len(text) > 150 else ''}")
                    
                    # 读取原图
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"⚠️  无法读取图片: {img_path}")
                        continue
                    
                    # 在图片上绘制文字
                    print(f"🎨 图片尺寸: {img.shape[1]}x{img.shape[0]} (宽x高)")
                    # img_with_text = self.draw_text_on_image(img, text)
                    
                    # 保存结果图片
                    image_name = Path(img_path).stem
                    output_path = Path(output_dir) / f"{image_name}_result.jpg"
                    # success = cv2.imwrite(str(output_path), img_with_text)
                    # if success:
                    #     print(f"💾 保存成功: {output_path}")
                    # else:
                    #     print(f"❌ 保存失败: {output_path}")
                    
                    results.append({
                        "file": img_name,
                        "text": text,
                        "elapsed_ms": elapsed_ms,
                        "usage": result['usage']
                    })
                    
                    total_time += elapsed_ms
                    success_count += 1
                else:
                    error_count += 1
                    error_msg = result['error'][:100]
                    print(f"❌ 识别失败: {error_msg}")
                    results.append({
                        "file": img_name,
                        "error": result['error'],
                        "elapsed_ms": result.get('elapsed_ms', 0)
                    })
                    
            except Exception as e:
                error_count += 1
                print(f"❌ 处理出错: {str(e)[:100]}")
                results.append({
                    "file": img_name,
                    "error": str(e)
                })
            
            # 每处理 50 张图片，显示一次进度
            if i % 50 == 0:
                print(f"\n📊 进度: {i}/{total} ({i*100//total}%) | 成功: {success_count} | 失败: {error_count}")
        
        # 保存文本结果到文件
        print(f"\n{'=' * 60}")
        output_txt = Path(output_dir) / "ocr_results.txt"
        print(f"💾 保存文本结果到: {output_txt}")
        
        with open(output_txt, 'w', encoding='utf-8') as f:
            f.write(f"混元 OCR 识别结果报告\n")
            f.write(f"{'=' * 60}\n\n")
            
            for result in results:
                f.write(f"{'=' * 60}\n")
                f.write(f"文件: {result['file']}\n")
                if 'text' in result:
                    f.write(f"耗时: {result['elapsed_ms']:.0f} ms\n")
                    f.write(f"Token 使用: {result['usage']['total_tokens']}\n")
                    f.write(f"识别结果:\n{result['text']}\n")
                else:
                    f.write(f"错误: {result.get('error', '未知错误')}\n")
                f.write("\n")
        
        # 保存失败的图片列表
        if error_count > 0:
            error_file = Path(output_dir) / "ocr_errors.txt"
            with open(error_file, 'w', encoding='utf-8') as f:
                f.write(f"失败的图片列表 (共 {error_count} 个)\n")
                f.write("=" * 60 + "\n\n")
                for result in results:
                    if 'error' in result:
                        f.write(f"{result['file']}\n")
                        f.write(f"  错误: {result['error']}\n\n")
            print(f"❌ 失败图片列表已保存到: {error_file}")
        
        # 打印统计信息
        print(f"\n{'=' * 60}")
        print(f"📊 处理完成统计:")
        print(f"   总文件数: {total}")
        print(f"   成功处理: {success_count}")
        print(f"   失败数量: {error_count}")
        print(f"   成功率: {success_count*100//total if total > 0 else 0}%")
        if success_count > 0:
            avg_time = total_time / success_count
            print(f"   总推理耗时: {total_time:.0f} ms ({total_time/1000:.1f} 秒)")
            print(f"   平均推理耗时: {avg_time:.0f} ms/张")
        print(f"   结果图片保存到: {output_dir}")
        print(f"   文本结果保存到: {output_txt}")
        print(f"{'=' * 60}")


def test_online_image():
    """测试在线图片识别"""
    print("=" * 60)
    print("测试 1: 在线图片识别（Markdown 格式）")
    print("=" * 60)
    
    client = HunyuanOCRClient(
        server_url="http://127.0.0.1:8210",
        model_name="HunyuanOCR"
    )
    
    # 使用在线图片
    image_url = "https://hugging-face.cn/datasets/huggingface/documentation-images/resolve/main/chat-ui/tools-dark.png"
    
    print(f"\n📸 图片 URL: {image_url}")
    print("🔄 开始识别...")
    
    result = client.recognize_with_url(
        image_url=image_url,
        task_type="text"
    )
    
    if result['success']:
        print(f"\n✅ 识别成功！")
        print(f"⏱️  耗时: {result['elapsed_ms']:.0f} ms")
        print(f"📊 Token 使用: {result['usage']['total_tokens']}")
        print(f"\n📝 识别结果:")
        print("-" * 60)
        print(result['text'])
        print("-" * 60)
    else:
        print(f"\n❌ 识别失败: {result['error']}")


def test_folder_processing(folder_path: str, output_markdown: bool = True):
    """
    测试批量处理文件夹
    
    Args:
        folder_path: 图片文件夹路径
        output_markdown: 是否输出 Markdown 格式的识别结果（默认 True）
    """
    print("\n" + "=" * 60)
    print("测试 2: 批量处理文件夹（带画图保存）")
    print("=" * 60)
    
    if not os.path.exists(folder_path):
        print(f"❌ 文件夹不存在: {folder_path}")
        return
    
    client = HunyuanOCRClient(
        server_url="http://127.0.0.1:8210",
        model_name="HunyuanOCR"
    )
    
    output_dir = "hunyuan_ocr_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 批量处理文件夹
    client.process_folder(
        folder_path=folder_path,
        output_dir=output_dir,
        task_type="general",  # 可选: general/markdown/table/formula/chart
        custom_prompt=None  # 或自定义提示词
    )
    
    # 输出 Markdown 格式的识别结果
    if output_markdown:
        print("\n" + "=" * 60)
        print("📝 生成 Markdown 格式识别结果...")
        print("=" * 60)
        
        image_files = client.get_image_files(folder_path)
        markdown_output_path = Path(output_dir) / "ocr_results.md"
        
        with open(markdown_output_path, 'w', encoding='utf-8') as md_file:
            # 写入 Markdown 标题
            md_file.write("# 混元 OCR 识别结果\n\n")
            md_file.write(f"> 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            md_file.write(f"> 图片来源: `{folder_path}`\n\n")
            md_file.write("---\n\n")
            
            # 生成目录
            md_file.write("## 📑 目录\n\n")
            for i, img_path in enumerate(image_files, 1):
                img_name = Path(img_path).name
                # 生成锚点链接
                anchor = img_name.replace('.', '-').replace(' ', '-').lower()
                md_file.write(f"{i}. [{img_name}](#{anchor})\n")
            md_file.write("\n---\n\n")
            
            # 逐个处理图片并写入 Markdown
            md_file.write("## 📄 识别结果\n\n")
            
            for i, img_path in enumerate(image_files, 1):
                img_name = Path(img_path).name
                print(f"[{i}/{len(image_files)}] 处理: {img_name}")
                
                # 使用 markdown 任务类型进行识别
                result = client.recognize_image(img_path, task_type="markdown")
                
                # 写入图片标题
                md_file.write(f"### {i}. {img_name}\n\n")
                
                if result['success']:
                    text = result['text']
                    elapsed_ms = result['elapsed_ms']
                    usage = result['usage']
                    
                    # 写入元信息
                    md_file.write(f"**⏱️ 耗时:** {elapsed_ms:.0f} ms | ")
                    md_file.write(f"**📊 Tokens:** {usage['total_tokens']}\n\n")
                    
                    # 写入识别结果
                    md_file.write("**识别内容:**\n\n")
                    md_file.write(f"{text}\n\n")
                    
                    print(f"  ✅ 成功 - 耗时: {elapsed_ms:.0f} ms")
                else:
                    md_file.write(f"**❌ 识别失败:** {result['error']}\n\n")
                    print(f"  ❌ 失败: {result['error'][:50]}")
                
                md_file.write("---\n\n")
        
        print(f"\n✅ Markdown 结果已保存到: {markdown_output_path}")


def test_custom_prompt(image_path: str):
    """测试自定义提示词"""
    print("\n" + "=" * 60)
    print("测试 3: 自定义提示词")
    print("=" * 60)
    
    if not os.path.exists(image_path):
        print(f"❌ 图片文件不存在: {image_path}")
        return
    
    client = HunyuanOCRClient(
        server_url="http://127.0.0.1:8210",
        model_name="HunyuanOCR"
    )
    
    # 自定义提示词示例
    custom_prompts = [
        "识别图片中的所有数字和金额",
        "提取图片中的日期和时间信息",
        "识别图片中的表格，并以 JSON 格式输出",
    ]
    
    for i, prompt in enumerate(custom_prompts, 1):
        print(f"\n--- 自定义提示 {i} ---")
        print(f"提示词: {prompt}")
        
        result = client.recognize_image(
            image_path=image_path,
            custom_prompt=prompt
        )
        
        if result['success']:
            print(f"✅ 识别成功")
            print(f"⏱️  耗时: {result['elapsed_ms']:.0f} ms")
            print(f"📝 结果: {result['text'][:150]}...")
        else:
            print(f"❌ 识别失败: {result['error']}")


def main():
    """主函数"""
    import sys
    
    print("=" * 60)
    print("🚀 混元 OCR (HunyuanOCR) 测试程序")
    print("=" * 60)
    print("服务地址: http://127.0.0.1:8210")
    print("模型名称: HunyuanOCR")
    print("=" * 60)
    
    # 默认测试流程
    # 测试 1: 在线图片
    # test_online_image()
    
    # 测试 2: 批量处理文件夹（请修改为你的文件夹路径）
    image_folder = "../img_data/pdf"
    
    print(f"\n💡 提示: 可以使用 'python test_hunyuan_openai.py <文件夹路径>' 批量处理")
    print("=" * 60)
    
    if os.path.exists(image_folder):
        test_folder_processing(image_folder)
    else:
        print(f"\n⚠️  文件夹不存在: {image_folder}")
        print("   请修改 image_folder 变量为实际的文件夹路径")
    
    print("\n" + "=" * 60)
    print("✅ 所有测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

