"""Build a shuffled, unlabeled AMI review batch and a separate sampling key."""

import argparse
import csv
import random
import re
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import explore_ami_links as ami
else:
    import explore_ami_links as ami


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "ami_pilot_meetings.csv"
PREVIOUS_REVIEW = ROOT / "evaluation" / "ami_es2008c_pilot.csv"
PER_SOURCE = {"training": 6, "development": 3}
SOURCES = ("action", "decision", "heuristic", "random")
HEURISTIC = re.compile(
    r"\b(should we|could we|can you|would you|did we|have we|what if|"
    r"we should|we could|maybe|already|was going to|haven't decided)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    meeting: str
    source: str
    turns: list[ami.Turn]
    summary_id: str = ""
    hint: str = ""

    @property
    def review_id(self):
        return self.turns[len(self.turns) // 2].act_id

    def review_row(self, split):
        return {
            "text": "\n".join(f"{turn.speaker}: {turn.text}" for turn in self.turns),
            "decision": "",
            "action_item": "",
            "status": "",
            "label_note": "",
            "split": split,
            "meeting_id": self.meeting,
            "start_seconds": self.turns[0].start,
            "end_seconds": max(turn.end for turn in self.turns),
            "review_id": self.review_id,
            "dialogue_act_ids": " ".join(turn.act_id for turn in self.turns),
        }

    def hint_row(self):
        return {
            "review_id": self.review_id,
            "source": self.source,
            "summary_id": self.summary_id,
            "hint": self.hint,
        }


def meeting_candidates(meeting, context):
    summary = ET.parse(ami.CORPUS / "abstractive" / f"{meeting}.abssumm.xml")
    hints = {}
    for section, source in (("decisions", "decision"), ("actions", "action")):
        for sentence in summary.findall(f"{section}/sentence"):
            hints[sentence.attrib[ami.XML_ID]] = (source, sentence.text)

    links = defaultdict(list)
    for summary_id, act_id in ami.summary_links(meeting):
        links[act_id].append(summary_id)

    timeline = ami.read_timeline(meeting)
    if not timeline:
        raise ValueError(f"No timed dialogue for {meeting}")

    for center in range(context, len(timeline) - context):
        anchor = timeline[center]
        turns = timeline[center - context : center + context + 1]
        for summary_id in links.get(anchor.act_id, ()):
            if summary_id in hints:
                source, hint = hints[summary_id]
                yield Candidate(meeting, source, turns, summary_id, hint)

        # Even links to general summaries disqualify an unlinked window.
        if any(turn.act_id in links for turn in turns):
            continue
        match = HEURISTIC.search(anchor.text)
        if match:
            yield Candidate(meeting, "heuristic", turns, hint=match.group())
        yield Candidate(meeting, "random", turns)


def pilot_meetings():
    meetings = {}
    groups = {}
    with PILOT.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            meeting = row["meeting_id"]
            group = row["meeting_group"]
            split = row["split"]
            if split not in PER_SOURCE or meeting in meetings or meeting[:-1] != group:
                raise ValueError(f"Invalid pilot entry for {meeting} in {split}")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Meeting group {group} occurs in both splits")
            meetings[meeting] = split
    return meetings


def sample_batch(context, seed):
    pools = defaultdict(list)
    for meeting, split in sorted(pilot_meetings().items()):
        for candidate in meeting_candidates(meeting, context):
            pools[split, candidate.source].append(candidate)

    used_acts = set()
    with PREVIOUS_REVIEW.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            used_acts.update(row["dialogue_act_ids"].split())

    rng = random.Random(seed)
    batch = []
    used_summaries = set()
    for split, target in PER_SOURCE.items():
        # Draw from scarce linked pools first. Shuffle again to blind the reviewer.
        for source in SOURCES:
            pool = pools[split, source]
            rng.shuffle(pool)
            selected = 0
            for candidate in pool:
                if candidate.summary_id in used_summaries:
                    continue
                act_ids = {turn.act_id for turn in candidate.turns}
                if used_acts.intersection(act_ids):
                    continue
                batch.append((split, candidate))
                used_acts.update(act_ids)
                if candidate.summary_id:
                    used_summaries.add(candidate.summary_id)
                selected += 1
                if selected == target:
                    break
            if selected < target:
                raise ValueError(
                    f"Only {selected}/{target} non-overlapping {split} {source} "
                    "windows available. Try a smaller context or a different seed."
                )
    rng.shuffle(batch)
    return batch


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_batch(batch, output):
    # Publish both files together and protect any labels already entered.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        write_csv(
            folder / "review.csv", [item.review_row(split) for split, item in batch]
        )
        write_csv(folder / "hints.csv", [item.hint_row() for _, item in batch])
        folder.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=5, help="Turns on each side")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "ami_review")
    args = parser.parse_args()
    if args.context < 0:
        parser.error("--context must be nonnegative")
    if args.output.exists():
        parser.error(
            f"{args.output} already exists. Use --output with a new directory."
        )
    try:
        batch = sample_batch(args.context, args.seed)
        write_batch(batch, args.output)
    except (OSError, ValueError, ET.ParseError) as error:
        parser.error(str(error))
    print(f"Ready to label {len(batch)} windows in {args.output / 'review.csv'}")


if __name__ == "__main__":
    main()
