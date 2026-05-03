"""
Drain-style template miner — compact educational implementation.

EDUCATIONAL NOTE
----------------
Drain (He et al., 2017, ICWS) is a fast, online log parser. Its tricks:
  * Templates of different LENGTH never collide -> first split by token count.
  * Within the same length, walk a fixed-depth tree using the FIRST few tokens
    as branch keys (those rarely contain variables).
  * At the leaf, compare against existing templates by token-position similarity:
        sim(A, B) = (#positions where A_i == B_i) / len(A)
    If sim >= threshold -> MERGE; positions that differ become "<*>" wildcards.
    Otherwise -> spawn a new template.
Linear time in the number of lines, and the same template_id is stable across
files trained with the same miner.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Template:
    template_id: int
    tokens: List[str]
    count: int = 0
    examples: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


class DrainMiner:
    def __init__(self, depth: int = 4, sim_threshold: float = 0.5,
                 max_children: int = 100):
        self.depth = max(2, depth)
        self.sim = sim_threshold
        self.max_children = max_children
        self._root: dict = {}                 # length -> tree node
        self._templates: List[Template] = []  # by template_id

    def add(self, message: str) -> int:
        tokens = message.split()
        if not tokens:
            tokens = [""]
        leaf = self._descend_or_create(tokens)
        tmpl = self._best_match(leaf, tokens)
        if tmpl is None:
            tmpl = Template(len(self._templates), tokens=list(tokens))
            self._templates.append(tmpl)
            leaf.append(tmpl)
        else:
            # merge: any disagreeing position becomes a wildcard
            for i, (a, b) in enumerate(zip(tmpl.tokens, tokens)):
                if a != b and a != "<*>":
                    tmpl.tokens[i] = "<*>"
        tmpl.count += 1
        if len(tmpl.examples) < 3:
            tmpl.examples.append(message)
        return tmpl.template_id

    @property
    def templates(self) -> List[Template]:
        return list(self._templates)

    # ---------- internals ----------
    def _descend_or_create(self, tokens: List[str]) -> List[Template]:
        node = self._root.setdefault(len(tokens), {})
        for i in range(min(len(tokens), self.depth - 2)):
            tok = tokens[i]
            key = "<*>" if tok.isdigit() else tok
            if key not in node and len(node) >= self.max_children:
                key = "<*>"
            node = node.setdefault(key, {})
        return node.setdefault("__leaf__", [])

    def _best_match(self, leaf: List[Template], tokens: List[str]) -> Optional[Template]:
        best, best_sim = None, 0.0
        for t in leaf:
            if len(t.tokens) != len(tokens):
                continue
            same = sum(1 for a, b in zip(t.tokens, tokens) if a == b or a == "<*>")
            s = same / len(tokens)
            if s > best_sim:
                best, best_sim = t, s
        return best if best_sim >= self.sim else None
