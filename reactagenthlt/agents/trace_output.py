"""Terminal formatting for the interactive ReAct trace."""

from typing import TextIO


class TraceOutput:
    COLORS = {
        "Question:": "\x1b[35m",
        "Thought:": "\x1b[36m",
        "Action:": "\x1b[33m",
        "Observation:": "\x1b[32m",
        "Answer:": "\x1b[94m",
    }
    RESET = "\x1b[0m"

    def __init__(self, output: TextIO, *, color: bool) -> None:
        self.output = output
        self.colors = self.COLORS if color else {}
        self._line_start = True
        self._prefix = ""

    def format_label(self, label: str) -> str:
        color = self.colors.get(label)
        return f"{color}{label}{self.RESET}" if color else label

    def write(self, text: str) -> int:
        # A streaming backend may write one label across several chunks.
        # Hold only a possible label at the start of a line, not the whole line.
        parts = text.split("\n")
        for i, part in enumerate(parts):
            newline = i < len(parts) - 1
            if self._line_start and (part or newline):
                part = self._prefix + part
                self._prefix = ""
                label_text = part.lstrip(" \t")
                for label in self.colors:
                    if label_text.startswith(label):
                        indent = part[:len(part) - len(label_text)]
                        part = f"{indent}{self.format_label(label)}{label_text[len(label):]}"
                        break
                else:
                    if not newline and any(label.startswith(label_text) for label in self.colors):
                        self._prefix = part
                        continue
                self._line_start = False
            self.output.write(part)
            if newline:
                self.output.write("\n")
                self._line_start = True
        return len(text)

    def flush(self) -> None:
        self.output.flush()

    def end_line(self) -> None:
        if not self._line_start or self._prefix:
            self.write("\n")
