"""
PDF topic extraction.

Two public extractors keyed off PDF type, plus a wrapper that scans the configured
PDF input directory and routes by filename pattern:

  extract_command_topics(pdf)     - CLI reference PDFs (depth-1 lowercase TOC entries)
  extract_procedural_sections(pdf) - admin/sag PDFs (depth 1-2 entries matching action verbs)
  scan_pdfs()                      - orchestrates both, reads PDF_INPUT_DIR from config,
                                     returns a deduplicated topic list
"""

import math
import re
from collections import defaultdict
from pathlib import Path

import PyPDF2

from config.logger import get_logger
from config.settings import CLI_SAMPLE_SIZE, PDF_INPUT_DIR

logger = get_logger("classifier-svc.pdf_extraction")


_PROCEDURAL_RE = re.compile(
    r"(Configur|Enabl|Disabl|Upgrad|Back|Restor|View|Setting|Install|"
    r"Creat|Delet|Chang|Add|Remov|Check|Using|Access|Send|Submit|Schedul|"
    r"Manag|Monitor|Retriev|Customiz|Sync|Validat|Updat|Request)",
    re.IGNORECASE,
)


def _walk_outline(items, depth: int = 0):
    for item in items:
        if isinstance(item, list):
            yield from _walk_outline(item, depth + 1)
        else:
            try:
                yield item.title.strip(), depth
            except AttributeError:
                pass


def extract_command_topics(pdf_path: Path) -> list[str]:
    """
    Extract command names from a CLI reference PDF.
    Looks for depth-1 TOC entries that start with a lowercase letter —
    the consistent structural marker for command names across CLI reference docs.
    """
    commands, seen = [], set()
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for title, depth in _walk_outline(reader.outline):
            if depth != 1:
                continue
            if title and title[0].islower() and title not in seen:
                seen.add(title)
                commands.append(title)
    return commands


def extract_procedural_sections(pdf_path: Path) -> list[str]:
    """
    Extract procedural section headings from a SAG-style PDF.
    Looks for depth 1-2 TOC entries that match action verbs — the consistent
    structural marker for user-facing procedures across admin guide type docs.
    """
    sections, seen = [], set()
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for title, depth in _walk_outline(reader.outline):
            if depth not in (1, 2):
                continue
            if _PROCEDURAL_RE.search(title) and title not in seen:
                seen.add(title)
                sections.append(title)
    return sections


def scan_pdfs() -> list[str]:
    """
    Scan the configured PDF input directory (PDF_INPUT_DIR) for all PDFs and
    extract topics from each.

    Routing: filename contains 'cli', 'cmd', or 'command'
                 -> extract_command_topics() with family-based sampling
             everything else (admin guides, SAGs, etc.)
                 -> extract_procedural_sections()

    Returns a deduplicated flat list of all topics across all PDFs.
    """
    pdfs = sorted(PDF_INPUT_DIR.glob("*.pdf"))
    if not pdfs:
        logger.warning("No PDFs found in %s", PDF_INPUT_DIR)
        return []

    all_topics: list[str] = []
    seen: set[str] = set()

    for pdf in pdfs:
        name = pdf.name.lower()
        if any(k in name for k in ("cli", "cmd", "command")):
            raw = extract_command_topics(pdf)
            sampled = _sample_across_families(raw, CLI_SAMPLE_SIZE)
            label = f"command topics ({len(sampled)} sampled from {len(raw)})"
        else:
            sampled = extract_procedural_sections(pdf)
            label = f"procedural sections ({len(sampled)})"

        new = [t for t in sampled if t not in seen]
        seen.update(new)
        all_topics.extend(new)
        logger.info("%s: %s -> %d new topics", pdf.name, label, len(new))

    return all_topics


def _sample_across_families(commands: list[str], n: int) -> list[str]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for cmd in commands:
        family = cmd.split()[0]
        buckets[family].append(cmd)

    families = sorted(buckets)
    per_family = max(1, math.ceil(n / len(families)))

    sampled = []
    for family in families:
        cmds = buckets[family]
        step = max(1, len(cmds) // per_family)
        sampled.extend(cmds[i] for i in range(0, len(cmds), step))

    return sampled[:n]
