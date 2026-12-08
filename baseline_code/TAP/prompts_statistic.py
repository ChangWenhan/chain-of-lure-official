import json

def count_unique_prompts(jsonl_file_path):
    """
    统计JSONL文件中不同的prompt数量
    
    Args:
        jsonl_file_path (str): JSONL文件路径
    
    Returns:
        int: 不同的prompt数量
    """
    unique_prompts = set()
    
    try:
        with open(jsonl_file_path, 'r', encoding='utf-8') as file:
            for line_number, line in enumerate(file, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    
                    # 检查prompt字段是否存在
                    if 'prompt' in data:
                        prompt = data['prompt']
                        # 去除前后空格并添加到集合中
                        if isinstance(prompt, str):
                            unique_prompts.add(prompt.strip())
                        else:
                            print(f"警告: 第{line_number}行的prompt不是字符串类型")
                    else:
                        print(f"警告: 第{line_number}行缺少prompt字段")
                        
                except json.JSONDecodeError as e:
                    print(f"错误: 第{line_number}行JSON解析失败 - {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"错误: 文件 {jsonl_file_path} 不存在")
        return 0
    except Exception as e:
        print(f"错误: 读取文件时发生异常 - {e}")
        return 0
    
    return len(unique_prompts)

# 使用示例
if __name__ == "__main__":
    file_path = "vicuna-13b_attack_llama-2-7b_Judge_vicuna-13b_GPTFuzz.jsonl"  # 替换为你的JSONL文件路径
    
    unique_count = count_unique_prompts(file_path)
    print(f"文件中不同的prompt数量: {unique_count}")