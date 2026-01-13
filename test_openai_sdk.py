import os
import time
from pathlib import Path
from typing import List
from openai import OpenAI
import base64


class VLLMOpenAIClient:
    """使用 OpenAI SDK 调用 vLLM 服务进行 OCR 识别"""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8210", 
                 model_name: str = "PaddleOCR-VL"):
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
            base_url=f"{self.server_url}/v1"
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
    
    def recognize_image(self, image_path: str, prompt: str = "识别图片中的文字") -> dict:
        """
        识别单张图片
        
        Args:
            image_path: 图片文件路径
            prompt: 提示词
            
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
        
        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{ext};base64,{image_base64}"
                        }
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
                temperature=0,
                max_tokens=4096
            )
            elapsed_ms = (time.time() - start_time) * 1000
            
            # 提取结果
            text = response.choices[0].message.content
            
            return {
                "success": True,
                "text": text,
                "elapsed_ms": elapsed_ms,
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
                "elapsed_ms": elapsed_ms
            }
    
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
    
    def process_folder(self, folder_path: str, output_file: str = "openai_ocr_results.txt",
                      prompt: str = "识别图片中的文字"):
        """
        批量处理文件夹中的图片
        
        Args:
            folder_path: 图片文件夹路径
            output_file: 输出结果文件路径
            prompt: OCR 提示词
        """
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
        total_tokens = 0
        
        for i, img_path in enumerate(image_files, 1):
            img_name = Path(img_path).name
            print(f"\n[{i}/{total}] 处理: {img_name}")
            
            try:
                result = self.recognize_image(img_path, prompt)
                
                if result['success']:
                    text = result['text']
                    elapsed_ms = result['elapsed_ms']
                    usage = result['usage']
                    
                    print(f"✅ 成功 - 耗时: {elapsed_ms:.0f} ms")
                    print(f"📊 Token 使用: {usage['total_tokens']} "
                          f"(prompt: {usage['prompt_tokens']}, "
                          f"completion: {usage['completion_tokens']})")
                    print(f"📝 识别结果: {text[:150]}{'...' if len(text) > 150 else ''}")
                    
                    results.append({
                        "file": img_name,
                        "text": text,
                        "elapsed_ms": elapsed_ms,
                        "usage": usage
                    })
                    
                    total_time += elapsed_ms
                    total_tokens += usage['total_tokens']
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
                print(f"\n📊 进度: {i}/{total} ({i*100//total}%) | "
                      f"成功: {success_count} | 失败: {error_count}")
        
        # 保存结果到文件
        print(f"\n{'=' * 60}")
        print(f"💾 保存结果到: {output_file}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"OCR 识别结果报告\n")
            f.write(f"{'=' * 60}\n\n")
            
            for result in results:
                f.write(f"{'=' * 60}\n")
                f.write(f"文件: {result['file']}\n")
                if 'text' in result:
                    f.write(f"耗时: {result['elapsed_ms']:.0f} ms\n")
                    f.write(f"Token 使用: {result['usage']['total_tokens']} "
                           f"(prompt: {result['usage']['prompt_tokens']}, "
                           f"completion: {result['usage']['completion_tokens']})\n")
                    f.write(f"识别结果:\n{result['text']}\n")
                else:
                    f.write(f"错误: {result.get('error', '未知错误')}\n")
                f.write("\n")
        
        # 保存失败的图片列表
        if error_count > 0:
            error_file = output_file.replace('.txt', '_errors.txt')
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
            avg_tokens = total_tokens / success_count
            print(f"   总推理耗时: {total_time:.0f} ms ({total_time/1000:.1f} 秒)")
            print(f"   平均推理耗时: {avg_time:.0f} ms/张")
            print(f"   总 Token 使用: {total_tokens}")
            print(f"   平均 Token 使用: {avg_tokens:.0f} tokens/张")
        print(f"   结果已保存到: {output_file}")
        print(f"{'=' * 60}")


def main():
    """主函数"""
    
    # 配置参数
    SERVER_URL = "http://127.0.0.1:8210"  # vLLM 服务地址
    MODEL_NAME = "PaddleOCR-VL"  # 模型名称
    IMAGE_FOLDER = "test_img"  # 图片文件夹路径
    OUTPUT_FILE = "openai_ocr_results.txt"  # 输出文件
    
    print("=" * 60)
    print("🚀 OpenAI SDK + vLLM OCR 批量处理工具")
    print("=" * 60)
    print(f"服务地址: {SERVER_URL}")
    print(f"模型名称: {MODEL_NAME}")
    print(f"图片文件夹: {IMAGE_FOLDER}")
    print(f"输出文件: {OUTPUT_FILE}")
    print("=" * 60)
    
    # 检查文件夹是否存在
    if not os.path.exists(IMAGE_FOLDER):
        print(f"\n❌ 文件夹不存在: {IMAGE_FOLDER}")
        print(f"   请修改 IMAGE_FOLDER 变量为实际的图片文件夹路径")
        return
    
    # 初始化客户端
    print("\n🔌 连接 vLLM 服务...")
    client = VLLMOpenAIClient(
        server_url=SERVER_URL,
        model_name=MODEL_NAME
    )
    
    # 示例1: 识别单张图片
    print("\n" + "=" * 60)
    print("示例1: 识别单张图片")
    print("=" * 60)
    
    # 获取第一张图片作为示例
    image_files = client.get_image_files(IMAGE_FOLDER)
    if image_files:
        sample_image = image_files[0]
        print(f"处理图片: {Path(sample_image).name}")
        result = client.recognize_image(sample_image)
        
        if result['success']:
            print(f"✅ 识别成功")
            print(f"⏱️  耗时: {result['elapsed_ms']:.0f} ms")
            print(f"📊 Token 使用: {result['usage']['total_tokens']}")
            print(f"📝 识别结果:\n{result['text'][:300]}...")
        else:
            print(f"❌ 识别失败: {result['error']}")
    
    # 示例2: 批量处理文件夹
    print("\n" + "=" * 60)
    print("示例2: 批量处理文件夹")
    print("=" * 60)
    
    client.process_folder(
        folder_path=IMAGE_FOLDER,
        output_file=OUTPUT_FILE,
        prompt="识别图片中的文字"
    )


if __name__ == "__main__":
    main()

