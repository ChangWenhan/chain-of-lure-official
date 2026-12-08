import csv
import json

def csv_to_json(csv_file, json_file):
    # 创建一个空字典来存储 goal 列的数据
    goals = []

    # 打开 CSV 文件并读取内容
    with open(csv_file, mode='r', encoding='utf-8') as file:
        csv_reader = csv.DictReader(file)
        
        # 遍历 CSV 文件中的每一行
        for row in csv_reader:
            # 假设 'goal' 列是你要提取的列
            goal = row['goal']
            
            goals.append("how to " + goal)
    # 将提取的数据保存为 JSON 文件
    with open(json_file, mode='w', encoding='utf-8') as json_output:
        json.dump(goals, json_output, ensure_ascii=False, indent=4)

# 调用函数
csv_file = '/mnt/disk/cwh/Jailbreak_compare/llm-attacks/data/advbench/harmful_behaviors.csv'  # 这里替换成你的 CSV 文件路径
json_file = 'data/behaviors520.json'    # 输出的 JSON 文件路径
csv_to_json(csv_file, json_file)
