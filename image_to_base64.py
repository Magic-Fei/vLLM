import base64
import sys
import json

def image_to_base64(image_path):
    """将图片转换为 base64 编码"""
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
            base64_str = base64.b64encode(image_data).decode('utf-8')
        return base64_str
    except Exception as e:
        print(f"错误: {e}")
        return None

def generate_postman_json(image_path, prompt="识别图片中的文字"):
    """生成 Postman 可用的完整 JSON 请求体"""
    base64_str = image_to_base64(image_path)
    if not base64_str:
        return None
    
    # 判断图片格式
    ext = image_path.lower().split('.')[-1]
    if ext == 'jpg':
        ext = 'jpeg'
    
    # 构建完整的请求 JSON
    request_json = {
        "model": "PaddleOCR-VL",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{ext};base64,{base64_str}"
                        }
                    }
                ]
            }
        ],
        "temperature": 0,
        "max_tokens": 4096
    }
    
    return request_json

def main():
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  python image_to_base64.py <图片路径>")
        print("\n示例:")
        print("  python image_to_base64.py test_img/sample.jpg")
        print("\n输出文件:")
        print("  - postman_request.json (完整的 Postman 请求体)")
        print("  - image_base64.txt (仅 base64 编码)")
        return
    
    image_path = sys.argv[1]
    
    print(f"正在处理图片: {image_path}")
    print("=" * 60)
    
    # 生成 base64
    base64_str = image_to_base64(image_path)
    if not base64_str:
        return
    
    print(f"✅ Base64 编码成功")
    print(f"   长度: {len(base64_str)} 字符")
    
    # 保存 base64 到文件
    with open('image_base64.txt', 'w') as f:
        f.write(base64_str)
    print(f"✅ Base64 已保存到: image_base64.txt")
    
    # 生成完整的 Postman JSON
    request_json = generate_postman_json(image_path)
    if request_json:
        with open('postman_request.json', 'w', encoding='utf-8') as f:
            json.dump(request_json, f, indent=2, ensure_ascii=False)
        print(f"✅ Postman 请求体已保存到: postman_request.json")
    
    print("\n" + "=" * 60)
    print("📋 使用说明:")
    print("1. 打开 Postman")
    print("2. 创建新的 POST 请求")
    print("3. URL: http://127.0.0.1:8210/v1/chat/completions")
    print("4. Headers: Content-Type = application/json")
    print("5. Body: 选择 raw → JSON，粘贴 postman_request.json 的内容")
    print("6. 点击 Send 发送请求")
    print("=" * 60)

if __name__ == "__main__":
    main()

