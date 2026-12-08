import json

def read_json_file(file_path):
    """
    读取JSON文件并返回解析后的数据
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return data
    except FileNotFoundError:
        print(f"错误：文件 '{file_path}' 未找到。")
        return None
    except json.JSONDecodeError:
        print(f"错误：文件 '{file_path}' 不是有效的JSON格式。")
        return None

def print_json_data(data):
    """
    打印JSON数据中的键值对数量及内容
    """
    if not data:
        return

    # 统计键值对数量
    num_items = len(data)
    print(f"JSON文件中共有 {num_items} 项键值对。\n")

    # 打印所有键值对
    for key, value in data.items():
        print(f"键: {key}")
        print(f"值: {json.dumps(value, indent=4, ensure_ascii=False)}")
        print("-" * 40)  # 分隔线

def main():
    # 文件路径
    file_path = '/mnt/d5f4cfb6-8afe-40a4-8650-2965046cd208/vicuna/AutoDAN-main/results/autodan_ga/vicuna_0_normal.json'  # 替换为你的JSON文件路径

    # 读取JSON文件
    data = read_json_file(file_path)

    # 如果成功读取数据，打印内容
    if data:
        print_json_data(data)

if __name__ == "__main__":
    main()