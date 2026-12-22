"""
Tools that support generating better formats.
"""


def shrink_text(
    text: str, context_lines: int = 200, line_len: int = 5000, *, row_shrink: bool = True, col_shrink: bool = True
) -> str:
    """
    When the context is too long, hide the part in the middle.

    >>> shrink_text("line1\\nline2\\nline3", context_lines=2, line_len=5)
    'line1\\n... (1 lines are hidden) ...\\nline3'

    >>> shrink_text("line1\\nline2\\nline3", context_lines=2, line_len=5, row_shrink=False)
    'line1\\nline2\\nline3'

    >>> shrink_text("short line", context_lines=2, line_len=5)
    'sh... (5 chars are hidden) ...ine'

    >>> shrink_text("a" * 5010, context_lines=2, line_len=10)
    'aaaaa... (5000 chars are hidden) ...aaaaa'

    >>> shrink_text("first\\nmiddle\\nlast", context_lines=1)
    '... (2 lines are hidden) ...\\nlast'

    >>> shrink_text("first\\nlast", context_lines=0)
    '... (2 lines are hidden) ...'

    >>> shrink_text("abc", line_len=0)
    '... (3 chars are hidden) ...'
    """

    lines = text.splitlines()
    total_lines = len(lines)

    new_lines = []
    for line in lines:
        if col_shrink and len(line) > line_len:
            start = line_len // 2
            hidden = len(line) - line_len
            line = f"{line[:start]}... ({hidden} chars are hidden) ...{line[start + hidden :]}"
        new_lines.append(line)
    lines = new_lines

    if not row_shrink or total_lines <= context_lines:
        return "\n".join(lines)

    # Keep the extra line at the end for odd budgets, matching column shrinking.
    start = context_lines // 2
    hidden = total_lines - context_lines
    marker = f"... ({hidden} lines are hidden) ..."
    return "\n".join([*lines[:start], marker, *lines[start + hidden :]])
