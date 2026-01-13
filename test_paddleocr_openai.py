from openai import OpenAI
import base64
import os
import time
import cv2
from pathlib import Path
from typing import List


class PaddleOCRClient:
    """使用 OpenAI SDK 调用 PaddleOCR 服务"""
    
    def __init__(self, server_url: str = "http://localhost:8210", 
                 model_name: str = "PaddlePaddle/PaddleOCR-VL",
                 request_timeout: float = 1.0):
        """
        初始化客户端
        
        Args:
            server_url: vLLM 服务地址（不含 /v1）
            model_name: 模型名称
            request_timeout: 单次请求超时时间（秒），默认 1.0 秒
        """
        self.server_url = server_url.rstrip('/')
        self.model_name = model_name
        self.request_timeout = request_timeout
        self.supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')
        
        # 初始化 OpenAI 客户端
        self.client = OpenAI(
            api_key="EMPTY",  # vLLM 不需要真实的 API key
            base_url=f"{self.server_url}/v1",
            timeout=3600
        )
        
        # Task-specific base prompts
        self.TASKS = {
            "ocr": "OCR:",
            "table": "Table Recognition:",
            "formula": "Formula Recognition:",
            "chart": "Chart Recognition:",
        }
        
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
                       task_type: str = "ocr") -> dict:
        """
        识别单张图片
        
        Args:
            image_path: 图片文件路径
            task_type: 任务类型 (ocr/table/formula/chart)
            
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
        
        # 获取任务提示词
        prompt = self.TASKS.get(task_type, self.TASKS["ocr"])
        
        # 构建消息（使用 base64 格式）
        messages = [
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
        
        # 发送请求（带超时控制）
        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                timeout=self.request_timeout  # 设置单次请求超时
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
        except TimeoutError as e:
            elapsed_ms = (time.time() - start_time) * 1000
            return {
                "success": False,
                "error": f"请求超时 ({self.request_timeout}s): {str(e)}",
                "elapsed_ms": elapsed_ms,
                "task_type": task_type,
                "timeout": True
            }
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            error_msg = str(e)
            # 检查是否是超时相关的异常
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                return {
                    "success": False,
                    "error": f"请求超时 ({self.request_timeout}s): {error_msg}",
                    "elapsed_ms": elapsed_ms,
                    "task_type": task_type,
                    "timeout": True
                }
            return {
                "success": False,
                "error": error_msg,
                "elapsed_ms": elapsed_ms,
                "task_type": task_type,
                "timeout": False
            }
    
    def recognize_with_url(self, image_url: str, 
                          task_type: str = "ocr") -> dict:
        """
        使用在线图片 URL 识别
        
        Args:
            image_url: 图片 URL
            task_type: 任务类型 (ocr/table/formula/chart)
            
        Returns:
            识别结果字典
        """
        # 获取任务提示词
        prompt = self.TASKS.get(task_type, self.TASKS["ocr"])
        
        # 构建消息（直接使用 URL）
        messages = [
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
                        "text": prompt
                    }
                ]
            }
        ]
        
        # 发送请求（带超时控制）
        start_time = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                timeout=self.request_timeout  # 设置单次请求超时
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
        except TimeoutError as e:
            elapsed_ms = (time.time() - start_time) * 1000
            return {
                "success": False,
                "error": f"请求超时 ({self.request_timeout}s): {str(e)}",
                "elapsed_ms": elapsed_ms,
                "task_type": task_type,
                "timeout": True
            }
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            error_msg = str(e)
            # 检查是否是超时相关的异常
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                return {
                    "success": False,
                    "error": f"请求超时 ({self.request_timeout}s): {error_msg}",
                    "elapsed_ms": elapsed_ms,
                    "task_type": task_type,
                    "timeout": True
                }
            return {
                "success": False,
                "error": error_msg,
                "elapsed_ms": elapsed_ms,
                "task_type": task_type,
                "timeout": False
            }
    
    def draw_text_on_image(self, img, text):
        """在图片下部1/3区域绘制文字"""
        # 定义字体参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4  # 字体大小
        thickness = 1     # 文字粗细
        color = (255, 0, 0)  # 文字颜色（蓝色，BGR格式）
        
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
    
    def process_folder(self, folder_path: str, output_dir: str = "paddleocr_results",
                      task_type: str = "ocr"):
        """
        批量处理文件夹中的图片
        
        Args:
            folder_path: 图片文件夹路径
            output_dir: 输出结果文件夹
            task_type: 任务类型 (ocr/table/formula/chart)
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
        timeout_count = 0
        
        for i, img_path in enumerate(image_files, 1):
            img_name = Path(img_path).name
            print(f"\n[{i}/{total}] 处理: {img_name}")
            
            try:
                result = self.recognize_image(img_path, task_type)
                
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
                    img_with_text = self.draw_text_on_image(img, text)
                    
                    # 保存结果图片
                    image_name = Path(img_path).stem
                    output_path = Path(output_dir) / f"{image_name}_result.jpg"
                    success = cv2.imwrite(str(output_path), img_with_text)
                    if success:
                        print(f"💾 保存成功: {output_path}")
                    else:
                        print(f"❌ 保存失败: {output_path}")
                    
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
                    is_timeout = result.get('timeout', False)
                    if is_timeout:
                        timeout_count += 1
                        print(f"⏱️  超时跳过 ({self.request_timeout}s) - 继续下一张")
                    else:
                        error_msg = result['error'][:100]
                        print(f"❌ 识别失败: {error_msg}")
                    
                    results.append({
                        "file": img_name,
                        "error": result['error'],
                        "elapsed_ms": result.get('elapsed_ms', 0),
                        "timeout": is_timeout
                    })
                    
            except Exception as e:
                error_count += 1
                print(f"❌ 处理出错: {str(e)[:100]}")
                results.append({
                    "file": img_name,
                    "error": str(e),
                    "timeout": False
                })
            
            # 每处理 50 张图片，显示一次进度
            if i % 50 == 0:
                print(f"\n📊 进度: {i}/{total} ({i*100//total}%) | 成功: {success_count} | 失败: {error_count} (超时: {timeout_count})")
        
        # 保存文本结果到 Markdown 文件
        print(f"\n{'=' * 60}")
        output_md = Path(output_dir) / "ocr_results.md"
        print(f"💾 保存 Markdown 结果到: {output_md}")
        
        with open(output_md, 'w', encoding='utf-8') as f:
            f.write(f"# PaddleOCR 识别结果报告\n\n")
            f.write(f"## 📊 统计摘要\n\n")
            f.write(f"| 项目 | 数值 |\n")
            f.write(f"|------|------|\n")
            f.write(f"| 总文件数 | {total} |\n")
            f.write(f"| 成功处理 | {success_count} |\n")
            f.write(f"| 失败数量 | {error_count} |\n")
            if timeout_count > 0:
                f.write(f"| 超时数量 | {timeout_count} (>{self.request_timeout}s) |\n")
            f.write(f"| 成功率 | {success_count*100//total if total > 0 else 0}% |\n")
            if success_count > 0:
                avg_time = total_time / success_count
                f.write(f"| 总推理耗时 | {total_time:.0f} ms ({total_time/1000:.1f}s) |\n")
                f.write(f"| 平均耗时 | {avg_time:.0f} ms/张 |\n")
            f.write(f"\n---\n\n")
            
            f.write(f"## 📝 识别结果详情\n\n")
            
            for i, result in enumerate(results, 1):
                f.write(f"### {i}. {result['file']}\n\n")
                if 'text' in result:
                    f.write(f"- **状态**: ✅ 成功\n")
                    f.write(f"- **耗时**: {result['elapsed_ms']:.0f} ms\n")
                    f.write(f"- **Token 使用**: {result['usage']['total_tokens']}\n\n")
                    f.write(f"**识别结果**:\n\n")
                    f.write(f"```\n{result['text']}\n```\n\n")
                else:
                    is_timeout = result.get('timeout', False)
                    if is_timeout:
                        f.write(f"- **状态**: ⏱️ 超时\n")
                        f.write(f"- **错误**: 请求超时 (>{self.request_timeout}s)\n\n")
                    else:
                        f.write(f"- **状态**: ❌ 失败\n")
                        f.write(f"- **错误**: {result.get('error', '未知错误')}\n\n")
                f.write(f"---\n\n")
        
        # 保存失败的图片列表（Markdown 格式）
        if error_count > 0:
            error_file = Path(output_dir) / "ocr_errors.md"
            with open(error_file, 'w', encoding='utf-8') as f:
                f.write(f"# ❌ 失败的图片列表\n\n")
                f.write(f"**总计**: {error_count} 个失败，其中超时 {timeout_count} 个\n\n")
                f.write(f"| 序号 | 文件名 | 错误类型 | 错误信息 |\n")
                f.write(f"|------|--------|----------|----------|\n")
                idx = 1
                for result in results:
                    if 'error' in result:
                        is_timeout = result.get('timeout', False)
                        error_type = "⏱️ 超时" if is_timeout else "❌ 错误"
                        # 截断过长的错误信息，并转义管道符
                        error_msg = result['error'][:80].replace('|', '\\|').replace('\n', ' ')
                        if len(result['error']) > 80:
                            error_msg += "..."
                        f.write(f"| {idx} | {result['file']} | {error_type} | {error_msg} |\n")
                        idx += 1
            print(f"❌ 失败图片列表已保存到: {error_file}")
        
        # 打印统计信息
        print(f"\n{'=' * 60}")
        print(f"📊 处理完成统计:")
        print(f"   总文件数: {total}")
        print(f"   成功处理: {success_count}")
        print(f"   失败数量: {error_count}")
        if timeout_count > 0:
            print(f"   - 其中超时: {timeout_count} (超过 {self.request_timeout}s)")
        print(f"   成功率: {success_count*100//total if total > 0 else 0}%")
        if success_count > 0:
            avg_time = total_time / success_count
            print(f"   总推理耗时: {total_time:.0f} ms ({total_time/1000:.1f} 秒)")
            print(f"   平均推理耗时: {avg_time:.0f} ms/张")
        print(f"   结果图片保存到: {output_dir}")
        print(f"   Markdown 结果保存到: {output_md}")
        print(f"{'=' * 60}")


def main():
    """主函数 - 批量处理文件夹中的图片"""
    print("=" * 60)
    print("🚀 PaddleOCR-VL 批量 OCR 测试程序")
    print("=" * 60)
    print("服务地址: http://localhost:8210")
    print("模型名称: PaddlePaddle/PaddleOCR-VL")
    print("=" * 60)

    image_folder = "../img_data/test_img"
    
    if not os.path.exists(image_folder):
        print(f"\n❌ 文件夹不存在: {image_folder}")
        print("   请创建此文件夹并放入图片进行批量测试")
        return
    
    print(f"\n📁 批量处理文件夹: {image_folder}")
    
    client = PaddleOCRClient(
        server_url="http://localhost:8210",
        model_name="PaddlePaddle/PaddleOCR-VL",
        request_timeout=5.0  # 5秒超时
    )
    
    # 批量处理文件夹
    client.process_folder(
        folder_path=image_folder,
        output_dir="paddleocr_results",
        task_type="ocr"
    )
    
    print("\n" + "=" * 60)
    print("✅ 批量处理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

