"""Insert XML-backed settings in generated sections without replacing the active geometry."""

import re
from dataclasses import dataclass, field

from .schema import details, normalize_path, setting


@dataclass
class Block:
    name: str = ""
    argument: str = ""
    children: list = field(default_factory=list)

    def lines(self, prefix=""):
        if self.name:
            yield prefix + ("&" + self.name + " " + self.argument).rstrip()
        tab = prefix + "  " if self.name else prefix
        for child in self.children:
            if isinstance(child, str):
                yield (tab + child).rstrip()
            else:
                yield from child.lines(tab)
        if self.name:
            yield prefix + "&END " + self.name


def parse(text):
    root = Block()
    stack = [root]
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("&"):
            stack[-1].children.append(line)
            continue
        name, *argument = line[1:].split(maxsplit=1)
        if name.upper() == "END":
            if len(stack) == 1 or (
                argument
                and not argument[0].startswith(("!", "#"))
                and argument[0].split()[0].upper() != stack[-1].name.upper()
            ):
                raise ValueError(f"Unmatched {line}")
            stack.pop()
        else:
            block = Block(name, argument[0] if argument else "")
            stack[-1].children.append(block)
            stack.append(block)
    if len(stack) != 1:
        raise ValueError(f"Missing &END {stack[-1].name}")
    return root


def select(parent, selector):
    match = re.fullmatch(r"([^@\[\]]+)(?:\[([^\[\]]+)\]|@([1-9]\d*))?", selector)
    if not match:
        raise ValueError(f"Invalid section selector {selector}")
    name, argument, index = match.groups()
    blocks = [b for b in parent.children if isinstance(b, Block) and b.name.upper() == name]
    if argument:
        blocks = [b for b in blocks if re.split(r"[#!]", b.argument)[0].strip().upper() == argument]
    if index:
        if len(blocks) < int(index):
            raise ValueError(f"Missing section {selector}")
        return blocks[int(index) - 1]
    if len(blocks) > 1:
        raise ValueError(f"Multiple &{name} sections. Select e.g. {name}@1 or {name}[O]")
    if blocks:
        return blocks[0]
    if argument or name in {"KIND", "QM_KIND", "MM_KIND"}:
        raise ValueError(f"Unknown or unspecified section parameter in {selector}")
    block = Block(name)
    parent.children.append(block)
    return block


def set_option(root, path, value):
    canonical = normalize_path(path)
    if canonical in {
        "GLOBAL/RUN_TYPE",
        "FORCE_EVAL/METHOD",
        "GLOBAL/PROJECT_NAME",
        "MOTION/PINT/P",
        "MOTION/PINT/PROC_PER_REPLICA",
    } or re.match(r"FORCE_EVAL/SUBSYS/&?(?:COORD|CELL)(?:/|$)", canonical):
        raise ValueError(f"{path} is managed by the main form")
    spec = details(canonical)
    parents = path.upper().replace("%", "/").removeprefix("CP2K_INPUT/").split("/")
    key = parents.pop()
    section = root
    for part in parents:
        section = select(section, part)
    if key.startswith("&"):
        block = select(section, key[1:])
        block.argument = value
        return
    if key == "DEFAULT_KEYWORD":
        section.children.append(value)
        return
    names = {key, *[a.upper() for a in spec["aliases"]]}
    positions = [
        i
        for i, line in enumerate(section.children)
        if isinstance(line, str) and line and line.split()[0].upper() in names
    ]
    if len(positions) > 1:
        raise ValueError(f"{path} occurs more than once. Edit this block in the native template.")
    if positions:
        section.children[positions[0]] = key + " " + value
    else:
        pos = next(
            (i for i, b in enumerate(section.children) if isinstance(b, Block)),
            len(section.children),
        )
        section.children.insert(pos, key + " " + value)


def apply(text, overrides):
    if not overrides.strip():
        return text
    root = parse(text)
    seen = set()
    for line in overrides.splitlines():
        if not line.strip() or line.lstrip().startswith(("#", "!")):
            continue
        path, sep, value = line.partition("=")
        path = path.strip().upper()
        if not sep or path in seen:
            raise ValueError("Use one CP2K path = value per line, without duplicates")
        seen.add(path)
        setting(path, value)
        set_option(root, path, value.strip())
    return "\n".join(root.lines()) + "\n"


def make_template(text):
    """Turn a generated calculation into editable native text, retaining structure links."""
    root = parse(text)
    force = select(root, "FORCE_EVAL")
    subsystem = select(force, "SUBSYS")
    for section in ("CELL", "COORD"):
        matches = [
            b for b in subsystem.children if isinstance(b, Block) and b.name.upper() == section
        ]
        if len(matches) != 1:
            raise ValueError(f"Need one &{section} in &SUBSYS")
        if section == "COORD":
            from .core import SYMBOL_TO_Z

            for line in matches[0].children:
                if not isinstance(line, str) or not line or line.split()[0] not in SYMBOL_TO_Z:
                    raise ValueError("A template needs elemental atom labels")
        subsystem.children[subsystem.children.index(matches[0])] = "{{" + section + "}}"
    if (
        root.children
        and isinstance(root.children[0], str)
        and root.children[0].startswith("# Isolated molecule centered")
    ):
        root.children.pop(0)
    return "\n".join(root.lines()) + "\n"
