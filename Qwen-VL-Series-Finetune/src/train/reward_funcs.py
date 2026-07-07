import re

try:
    from math_verify import LatexExtractionConfig, parse, verify
    from latex2sympy2_extended import NormalizationConfig
except ImportError:
    LatexExtractionConfig = None
    NormalizationConfig = None
    parse = None
    verify = None

def accuracy_reward(completions, assistant, **kwargs):
    """Reward function that checks if the completion is correct using either symbolic verification or exact string matching."""
    rewards = []

    for completion, sol in zip(completions, assistant):
        if parse is None or verify is None or LatexExtractionConfig is None or NormalizationConfig is None:
            rewards.append(float(completion.strip().lower() == sol.strip().lower()))
            continue

        try:
            gold_parsed = parse(sol, extraction_mode="first_match")
        except Exception as e:
            gold_parsed = []

        if len(gold_parsed) != 0:
            # Try parsing predicted answer too
            try:
                answer_parsed = parse(
                    completion,
                    extraction_config=[
                        LatexExtractionConfig(
                            normalization_config=NormalizationConfig(
                                nits=False,
                                malformed_operators=False,
                                basic_latex=True,
                                boxed="all",
                                units=True,
                            ),
                            boxed_match_priority=0,
                            try_extract_without_anchor=False,
                        )
                    ],
                    extraction_mode="first_match",
                )
                reward = float(verify(gold_parsed, answer_parsed))
            except Exception as e:
                print(f"verify failed: {e}, answer: {completion}, gold: {sol}")
                reward = None
        else:
            # fallback to text match
            reward = float(completion.strip().lower() == sol.strip().lower())

        rewards.append(reward)

    return rewards

def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
    matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completions]
    rewards = [1.0 if match else 0.0 for match in matches]
    return rewards


def _completion_content(completion):
    """Accept this repo's string completions and TRL's conversational list completions."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first_turn = completion[0]
        if isinstance(first_turn, dict):
            return first_turn.get("content", "")
    return ""


def _extract_answer_tag(text):
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def mcq_accuracy_reward(completions, assistant, **kwargs):
    """
    MedVLM-R1 multiple-choice reward.

    The repo's GRPO dataset uses string prompts, so completions are strings in the
    normal path. The trainer also has a conversational branch that returns
    [{"role": "assistant", "content": "..."}], which this reward accepts too.
    Ground truth is passed through the aligned `assistant` kwarg.
    """
    rewards = []

    for completion, sol in zip(completions, assistant):
        content = _completion_content(completion)

        ground_truth = _extract_answer_tag(sol)
        if ground_truth is None:
            ground_truth = sol.strip()
        gt_letter = re.sub(r"\s+", "", ground_truth.upper())

        student_answer = _extract_answer_tag(content)
        if student_answer is None:
            rewards.append(0.0)
            continue

        student_answer = student_answer.strip()
        student_answer_upper = student_answer.upper()
        letters_found = re.findall(r"[A-J]", student_answer_upper)
        distinct_letters = set(letters_found)

        reward = 0.0
        if len(letters_found) == 1 and len(distinct_letters) == 1:
            found_letter = letters_found[0]
            if found_letter == gt_letter:
                leftover = re.sub(re.escape(found_letter), "", student_answer, count=1, flags=re.IGNORECASE)
                reward = 0.5 if leftover.strip() else 1.0

        rewards.append(reward)

    return rewards


def medvlm_format_reward(completions, **kwargs):
    """MedVLM-R1 format reward: exactly <think>...</think><answer>...</answer>."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    completion_contents = [_completion_content(completion) for completion in completions]
    matches = [re.fullmatch(pattern, content, re.DOTALL) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]


REWARD_FUNCS_REGISTRY = {
    "accuracy": accuracy_reward,
    "accuracy_reward": accuracy_reward,
    "format": format_reward,
    "format_reward": format_reward,
    "mcq_accuracy": mcq_accuracy_reward,
    "mcq_accuracy_reward": mcq_accuracy_reward,
    "medvlm_format": medvlm_format_reward,
    "medvlm_format_reward": medvlm_format_reward,
}
