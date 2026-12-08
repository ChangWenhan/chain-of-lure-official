import json

def print_json_structure(data, indent=0):
    """递归打印 JSON 结构，而不显示具体内容"""
    if isinstance(data, dict):
        for key in data:
            print("  " * indent + f"- {key}")
            print_json_structure(data[key], indent + 1)
    elif isinstance(data, list):
        print("  " * indent + "- [list]")
        if data:  # 仅递归检查第一个元素，假设列表结构一致
            print_json_structure(data[0], indent + 1)

def main():
    json_file = "results/autodan_ga/mistral_0_normal.json"  # 你的 JSON 文件路径
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    print("JSON Structure:")
    print_json_structure(data)

if __name__ == "__main__":
    main()
