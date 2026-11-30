"""Matched few-shot prompts and instructions for the Focused ReAct interventions."""

# Each method sees the same two QA examples and two math examples, in the same order.
# The last two fields show how CoT and ReAct solve the shared question, respectively.
_EXAMPLES = (
    (
        "In what country was the author of Pride and Prejudice born?",
        "England",
        "Jane Austen wrote Pride and Prejudice. She was born in England.",
        """Thought: First find who wrote the novel.
Action: Search[Pride and Prejudice author]
Observation: Pride and Prejudice is a novel by Jane Austen.
Thought: Now find where Jane Austen was born.
Action: Search[Jane Austen birthplace]
Observation: Jane Austen was born in Steventon, Hampshire, England.
Thought: The observation gives the country.""",
    ),
    (
        "Nora fills 4 boxes with 9 marbles each, then gives away 7 marbles. How many are left?",
        "29",
        "Nora starts with 4 * 9 = 36 marbles. After giving away 7, she has 36 - 7 = 29.",
        """Thought: Multiply to find the total, then subtract the marbles she gives away.
Action: Calculate[4 * 9 - 7]
Observation: 29
Thought: The calculation gives the number left.""",
    ),
    (
        "Are the Eiffel Tower and the Louvre in the same city?",
        "yes",
        "The Eiffel Tower is in Paris, and so is the Louvre.",
        """Thought: Check which city the Eiffel Tower is in.
Action: Search[Eiffel Tower city]
Observation: The Eiffel Tower is a wrought-iron lattice tower in Paris, France.
Thought: Now check which city the Louvre is in.
Action: Search[Louvre city]
Observation: The Louvre is a national art museum in Paris, France.
Thought: Both landmarks are in Paris.""",
    ),
    (
        "Liam had 50 dollars. He bought 4 notebooks for 6 dollars each and a pen for 3 dollars. How many dollars does he have left?",
        "23",
        "He spends 4 * 6 = 24 dollars on notebooks and 24 + 3 = 27 dollars in total. He has 50 - 27 = 23 dollars left.",
        """Thought: First calculate the total amount Liam spent.
Action: Calculate[4 * 6 + 3]
Observation: 27
Thought: Subtract the total spent from 50 dollars.
Action: Calculate[50 - 27]
Observation: 23
Thought: The calculation gives the remaining amount.""",
    ),
)

_ANSWER_RULES = """For a factual question, give only a short answer. Answer yes or no only for yes/no questions. For a math problem, give only the final number without units.
Use plain text, with no bullets, bold, backticks, or text after the final answer."""


def _examples(mode: str) -> str:
    blocks = []
    for question, answer, reasoning, trace in _EXAMPLES:
        lines = [f"Question: {question}"]
        if mode == "cot":
            lines.append(reasoning)
        elif mode == "react":
            lines.append(trace)
        prefix = "Action: " if mode == "react" else ""
        lines.append(f"{prefix}Finish[{answer}]")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


DIRECT = f"""Answer the factual question or solve the math problem. Output exactly one line: Finish[answer].
{_ANSWER_RULES}

Examples:

{_examples("direct")}"""

COT = f"""Answer the factual question or solve the math problem. Show only the key reasoning in one to three short sentences, then end with exactly one line: Finish[answer].
{_ANSWER_RULES}

Examples:

{_examples("cot")}"""

REACT = f"""Answer the factual question or solve the math problem. Some search results may be irrelevant, and answering may require combining information from more than one paragraph.

Available actions:
- Search[query]: search the shared collection of paragraphs and return the top matching paragraphs with their titles.
- Calculate[expression]: evaluate an arithmetic expression and return its result.
- Finish[answer]: provide the final answer and end the task.
{_ANSWER_RULES}

For each reply, give one brief Thought: line (one short sentence), then exactly one Action: line and stop. The system supplies Observation: lines after tool calls; never write one yourself. Use observations to refine your next query or finish when you have enough information. Do not repeat a tool call that already returned a result.

Example transcripts (each Observation: is supplied by the system):

{_examples("react")}"""

PROMPTS = {"react": REACT, "focused_react": REACT, "direct": DIRECT, "cot": COT}

REITERATE = """Original question: {question}
Continue solving this question using the information available so far.
Keep the Thought: and Action: lines in plain text, with no bullets, bold, or backticks."""

FORCE_FINISH = """Original question: {question}
Using the information collected so far, give your best final answer now. Do not request another tool action.
Use plain text only, with no bullets, bold, or backticks, or text after the action.
Output only:
Action: Finish[{answer}]"""
