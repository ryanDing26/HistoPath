import random
import numpy as np
from pathlib import Path
from time import perf_counter
from benchmark_utils import *
from histopath.agent import A1
from benchmark_constants import *

def main():
    random.seed(42)

    # random sampling of a subset of "MY" GTEx slide directory
    wsi_files = Path("/shares/sinha/sinha_common/GTEx/images/")
    wsi_files = list(wsi_files.glob("*.svs"))
    # change the second param to do higher sampling if desired
    wsi_files = random.sample(wsi_files, 100)

    # init agent with default parameters
    agent = A1()

    # running metrics
    total_executions = 0
    successful_executions = 0
    total_steps = 0
    correct = 0
    tp = 0
    fp = 0
    fn = 0
    i = 0
    runtimes = []
    accuracy = 0

    for file in wsi_files:
        i += 1
        print(i)
        prompt_index = random.randrange(10)
        selected_prompt = caption_matching_prompts_with_labels[prompt_index]
        final_prompt = selected_prompt.format(path=str(file))
        
        start = perf_counter()
        log, message = agent.go(final_prompt)
        end = perf_counter()
        elapsed_time = end - start
        runtimes.append(elapsed_time)

        # execution tracking
        execution_info = track_failures(log)
        total_executions += execution_info['total']
        successful_executions += execution_info['success']
        
        # step tracking
        total_steps += agent.steps
        
        # tool tracking
        tools_used = set()
        for tool in agent.selected_tools:
            tools_used.add(tool['name'])
            
        # True Positives: correct tools selected
        tp += len(tools_used and caption_matching_tools)
        
        # False Positives: unnecessary tools selected
        fp += len(tools_used - caption_matching_tools)
        
        # False Negatives: correct tools missed
        fn += len(caption_matching_tools - tools_used)

        # Jaccard Similarity of tools as an accuracy metric
        union = len(tools_used | caption_matching_tools)
        accuracy += len(tools_used & caption_matching_tools) / union if union > 0 else 0.0

        # Absolute accuracy as "does the selected toolset encapsulate the required toolset"
        correct += 1.0 if caption_matching_tools.issubset(tools_used) else 0.0


    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy /= 100
    correct /= 100
    avg_steps = total_steps / 100
    avg_runtime = sum(runtimes) / len(runtimes)
    code_succcess_rate = successful_executions / total_executions

    # Output results
    print(f"Average Steps: {avg_steps}")
    print(f"Average Runtime: {avg_runtime}")
    print(f"Tool Precision: {precision}")
    print(f"Tool Recall: {recall}")
    print(f"Tool F1: {f1}")
    print(f"Granular Accuracy (Jaccard): {accuracy}%")
    print(f"Correct Accuracy (Absolute): {correct}")
    print(f"Code Success Rate: {code_succcess_rate}")

if __name__ == "__main__":
    main()