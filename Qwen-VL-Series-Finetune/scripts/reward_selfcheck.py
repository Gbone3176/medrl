#!/usr/bin/env python

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from train.reward_funcs import mcq_accuracy_reward, medvlm_format_reward


def main():
    completions = [
        [{"role": "assistant", "content": "<think>reason</think><answer>D</answer>"}],
        [{"role": "assistant", "content": "<think>reason</think><answer>D.</answer>"}],
        [{"role": "assistant", "content": "<think>reason</think><answer>C</answer>"}],
        [{"role": "assistant", "content": "<think>reason</think>D"}],
    ]
    assistant = ["D", "D", "D", "D"]
    print("mcq_accuracy:", mcq_accuracy_reward(completions, assistant))

    format_completions = [
        [{"role": "assistant", "content": "<think>reason</think><answer>D</answer>"}],
        [{"role": "assistant", "content": "prefix <think>reason</think><answer>D</answer>"}],
    ]
    print("medvlm_format:", medvlm_format_reward(format_completions))


if __name__ == "__main__":
    main()
