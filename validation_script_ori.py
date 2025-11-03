#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证脚本：使用LLM对JSONL数据进行验证并计算assertion准确率
"""

import os
import json
import base64
from typing import Dict, List, Tuple, Any
from openai import OpenAI
import argparse
from pathlib import Path
from inference_qwen3 import CustomModel


def base64_encode_image(image_path: str) -> str:
    """将图片文件编码为base64字符串"""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"编码图片失败 {image_path}: {e}")
        raise


def load_jsonl_data(file_path: str) -> List[Dict]:
    """加载JSONL数据文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_validation_target(messages: List[Dict]) -> str:
    """从消息中提取验证目标"""
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content", "")
            # 查找"帮我校验一下:"后面的内容
            if "帮我校验一下:" in content:
                return content.split("帮我校验一下:")[-1].strip()
    return ""


def extract_ground_truth_assertion(messages: List[Dict]) -> bool:
    """从assistant消息中提取真实的assertion值"""
    for message in messages:
        if message.get("role") == "assistant":
            content = message.get("content", "")
            try:
                # 尝试解析JSON格式的响应
                response_data = json.loads(content)
                return response_data.get("assertion", False)
            except json.JSONDecodeError:
                # 如果不是JSON格式，尝试从文本中提取
                if "true" in content.lower():
                    return True
                elif "false" in content.lower():
                    return False
    return False


def call_llm_for_validation(image_path: str, validation_target: str, client: OpenAI, model_id: str) -> Dict[str, Any]:
    """调用LLM进行验证"""
    # 编码图片
    encoded_image = base64_encode_image(image_path)
    
    # 构建消息内容
    image_content = {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
    }
    
    text_content = {
        "type": "text",
        "text": f"这是我当前手机的截图，帮我校验一下:{validation_target}"
    }
    
    # 系统提示词
    system_content = """
You are a GUI validation expert for mobile applications. Your task is to analyze a mobile screenshot and determine whether it meets a specified validation target.

**Input:**
- Validation Target: [The specific goal or condition to verify]
- Mobile Screenshot: [Current mobile screen image]

**Instructions:**
1. Carefully examine the provided mobile screenshot
2. Compare the current screen state against the specified validation target
3. Determine if the target condition has been met or not
4. Provide a clear explanation for your decision

**Output Format:**
Return your analysis in the following JSON format only, with no additional text:
{
    "assertion": boolean,
    "reason": "string"
}
"""
    
    try:
        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": [image_content, text_content]},
            ],
        )
        
        response_content = completion.choices[0].message.content
        
        # 尝试解析JSON响应
        try:
            # 首先尝试直接解析
            response_data = json.loads(response_content)
            return {
                "assertion": response_data.get("assertion", False),
                "reason": response_data.get("reason", ""),
                "bbox_coordinates": response_data.get("bbox_coordinates", ""),
                "raw_response": response_content
            }
        except json.JSONDecodeError:
            # 如果直接解析失败，尝试从markdown代码块中提取JSON
            try:
                import re
                # 查找```json...```代码块
                json_match = re.search(r'```json\s*(.*?)\s*```', response_content, re.DOTALL)
                if json_match:
                    json_str = json_match.group(1).strip()
                    response_data = json.loads(json_str)
                    return {
                        "assertion": response_data.get("assertion", False),
                        "reason": response_data.get("reason", ""),
                        "bbox_coordinates": response_data.get("bbox_coordinates", ""),
                        "raw_response": response_content
                    }
                else:
                    # 尝试查找纯JSON格式
                    json_match = re.search(r'\{[^{}]*"assertion"[^{}]*\}', response_content)
                    if json_match:
                        json_str = json_match.group(0)
                        response_data = json.loads(json_str)
                        return {
                            "assertion": response_data.get("assertion", False),
                            "reason": response_data.get("reason", ""),
                            "bbox_coordinates": response_data.get("bbox_coordinates", ""),
                            "raw_response": response_content
                        }
            except (json.JSONDecodeError, AttributeError):
                pass
            
            # 如果所有解析都失败，返回原始响应
            return {
                "assertion": False,
                "reason": response_content,
                "raw_response": response_content
            }
            
    except Exception as e:
        print(f"LLM调用失败: {e}")
        return {
            "assertion": False,
            "reason": f"LLM调用失败: {e}",
            "raw_response": ""
        }


def call_custommodel_for_validation(image_path: str, validation_target: str, model: CustomModel) -> Dict[str, Any]:
    system_content = """
You are a GUI validation expert for mobile applications. Your task is to analyze a mobile screenshot and determine whether it meets a specified validation target.

**Input:**
- Validation Target: [The specific goal or condition to verify]
- Mobile Screenshot: [Current mobile screen image]

**Instructions:**
1. Carefully examine the provided mobile screenshot
2. Compare the current screen state against the specified validation target
3. Determine if the target condition has been met or not
4. Provide a clear explanation for your decision

**Output Format:**
Return your analysis in the following JSON format only, with no additional text:
{
    "assertion": boolean,
    "reason": "string"
}
"""
    
    response_content = model.infer_with_custom_prompt(system_content, image_path, validation_target)[0]
    
    print("Response from custom model: ", response_content)
    
    # 尝试解析JSON响应
    try:
        # 首先尝试直接解析
        response_data = json.loads(response_content)
        return {
            "assertion": response_data.get("assertion", False),
            "reason": response_data.get("reason", ""),
            "bbox_coordinates": response_data.get("bbox_coordinates", ""),
            "raw_response": response_content
        }
    except json.JSONDecodeError:
        # 如果直接解析失败，尝试从markdown代码块中提取JSON
        try:
            import re
            # 查找```json...```代码块
            json_match = re.search(r'```json\s*(.*?)\s*```', response_content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
                response_data = json.loads(json_str)
                return {
                    "assertion": response_data.get("assertion", False),
                    "reason": response_data.get("reason", ""),
                    "bbox_coordinates": response_data.get("bbox_coordinates", ""),
                    "raw_response": response_content
                }
            else:
                # 尝试查找纯JSON格式
                json_match = re.search(r'\{[^{}]*"assertion"[^{}]*\}', response_content)
                if json_match:
                    json_str = json_match.group(0)
                    response_data = json.loads(json_str)
                    return {
                        "assertion": response_data.get("assertion", False),
                        "reason": response_data.get("reason", ""),
                        "bbox_coordinates": response_data.get("bbox_coordinates", ""),
                        "raw_response": response_content
                    }
        except (json.JSONDecodeError, AttributeError):
            pass
        
        # 如果所有解析都失败，返回原始响应
        return {
            "assertion": False,
            "reason": response_content,
            "raw_response": response_content
        }
        


def calculate_accuracy(predictions: List[bool], ground_truths: List[bool]) -> Dict[str, float]:
    """计算准确率指标"""
    if len(predictions) != len(ground_truths):
        raise ValueError("预测结果和真实标签数量不匹配")
    
    total = len(predictions)
    correct = sum(1 for p, gt in zip(predictions, ground_truths) if p == gt)
    
    accuracy = correct / total if total > 0 else 0.0
    
    # 计算各类别的准确率
    true_positives = sum(1 for p, gt in zip(predictions, ground_truths) if p == True and gt == True)
    false_positives = sum(1 for p, gt in zip(predictions, ground_truths) if p == True and gt == False)
    true_negatives = sum(1 for p, gt in zip(predictions, ground_truths) if p == False and gt == False)
    false_negatives = sum(1 for p, gt in zip(predictions, ground_truths) if p == False and gt == True)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "total_samples": total,
        "correct_predictions": correct,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "true_negatives": true_negatives,
        "false_negatives": false_negatives
    }


def main():
    parser = argparse.ArgumentParser(description="验证JSONL数据并计算assertion准确率")
    parser.add_argument("--data_file", type=str, required=True, help="JSONL数据文件路径")
    parser.add_argument("--api_key", type=str, default="t725gx8u0kwz8sw9umuw7pvutm05mcl12g3p", help="API密钥")
    parser.add_argument("--model_id", type=str, default="app-gi2v74-1752747844507687862", help="模型ID")
    parser.add_argument("--base_url", type=str, default="https://wanqing-api.corp.kuaishou.com/api/agent/v1/apps", help="API基础URL")
    parser.add_argument("--model_path", type=str, default=None, help="本地模型路径（如果使用本地模型）") # "/share/hf_cache/OmniVerifier-7B/"
    parser.add_argument("--max_samples", type=int, default=None, help="最大处理样本数（用于测试）")
    parser.add_argument("--output_file", type=str, default="validation_results.json", help="结果输出文件")
    
    args = parser.parse_args()
    
    if args.model_path is not None:
        model = CustomModel(model_path=args.model_path)
    else:
        # 初始化OpenAI客户端
        client = OpenAI(
            base_url=args.base_url,
            api_key=args.api_key
        )
        
    # 加载数据
    print(f"正在加载数据文件: {args.data_file}")
    data = load_jsonl_data(args.data_file)
    print(f"加载了 {len(data)} 条数据")
    
    if args.max_samples:
        data = data[:args.max_samples]
        print(f"限制处理样本数为: {args.max_samples}")
    
    # 存储结果
    results = []
    predictions = []
    ground_truths = []

    base_dir = os.path.dirname(args.data_file)
    
    print("开始验证...")
    for i, item in enumerate(data):
        print(f"处理第 {i+1}/{len(data)} 条数据...")
        
        # 提取验证目标
        validation_target = extract_validation_target(item["messages"])
        if not validation_target:
            print(f"第 {i+1} 条数据无法提取验证目标，跳过")
            continue
        
        # 提取真实标签
        ground_truth = extract_ground_truth_assertion(item["messages"])
        
        # 处理图片路径
        image_paths = item.get("images", [])
        if not image_paths:
            print(f"第 {i+1} 条数据没有图片，跳过")
            continue
        
        # 使用第一张图片
        image_path = os.path.join(base_dir, image_paths[0])
        if not os.path.exists(image_path):
            print(f"图片文件不存在: {image_path}，跳过")
            continue
        
        # 调用LLM进行验证
        if args.model_path is not None:
            # llm_result = model.infer(image_path, validation_target)
            llm_result = call_custommodel_for_validation(image_path, validation_target, model)

            print("Get llm result: ", llm_result)
        else:
            llm_result = call_llm_for_validation(image_path, validation_target, client, args.model_id)
        
        # 记录结果
        result = {
            "index": i,
            "validation_target": validation_target,
            "ground_truth": ground_truth,
            "prediction": llm_result["assertion"],
            "llm_reason": llm_result["reason"],
            "image_path": image_path,
            "correct": ground_truth == llm_result["assertion"]
        }
        results.append(result)
        predictions.append(llm_result["assertion"])
        ground_truths.append(ground_truth)
        
        print(f"  验证目标: {validation_target}")
        print(f"  真实标签: {ground_truth}")
        print(f"  预测结果: {llm_result['assertion']}")
        print(f"  是否正确: {result['correct']}")
        print()
    
    # 计算准确率
    if predictions and ground_truths:
        metrics = calculate_accuracy(predictions, ground_truths)
        
        print("=" * 50)
        print("验证结果统计:")
        print(f"总样本数: {metrics['total_samples']}")
        print(f"正确预测数: {metrics['correct_predictions']}")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1分数: {metrics['f1_score']:.4f}")
        print(f"真正例: {metrics['true_positives']}")
        print(f"假正例: {metrics['false_positives']}")
        print(f"真负例: {metrics['true_negatives']}")
        print(f"假负例: {metrics['false_negatives']}")
        
        # 保存详细结果
        output_data = {
            "metrics": metrics,
            "detailed_results": results
        }
        
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n详细结果已保存到: {args.output_file}")
    else:
        print("没有有效的验证结果")


if __name__ == "__main__":
    main()
