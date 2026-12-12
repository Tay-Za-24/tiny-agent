"""Trace one AMI summary item to its linked dialogue and nearby replies."""

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

CORPUS = Path(__file__).resolve().parents[1] / "data" / "ami_public_manual_1.6.2"
MEETING = "ES2008c"
SUMMARY_ID = "ES2008c.rdhillon.s.17"
CONTEXT_TURNS = 3
NITE = "{http://nite.sourceforge.net/}"
XML_ID = f"{NITE}id"


class Turn(NamedTuple):
    start: float
    end: float
    speaker: str
    text: str
    act_id: str


def split_link(href):
    filename, reference = href.split("#", 1)
    return filename, re.findall(r"id\(([^)]+)\)", reference)


def read_words(href, words_by_file):
    filename, word_ids = split_link(href)
    words, positions = words_by_file[filename]
    first = positions[word_ids[0]]
    last = positions[word_ids[-1]]
    return words[first : last + 1]  # The XML range includes its last word.


def summary_links(meeting):
    links = ET.parse(CORPUS / "extractive" / f"{meeting}.summlink.xml")
    for link in links.findall("summlink"):
        pointers = {p.attrib["role"]: split_link(p.attrib["href"])[1] for p in link}
        for summary_id in pointers["abstractive"]:
            for act_id in pointers["extractive"]:
                yield summary_id, act_id


def read_timeline(meeting=MEETING):
    words_by_file = {}
    for path in (CORPUS / "words").glob(f"{meeting}.*.words.xml"):
        words = list(ET.parse(path).getroot())
        positions = {
            word.attrib[XML_ID]: position for position, word in enumerate(words)
        }
        words_by_file[path.name] = (words, positions)

    timeline = []
    for path in (CORPUS / "dialogueActs").glob(f"{meeting}.*.dialog-act.xml"):
        speaker = path.name.split(".")[1]
        for act in ET.parse(path).iter("dact"):
            words = []
            for child in act.findall(f"{NITE}child"):
                words.extend(read_words(child.attrib["href"], words_by_file))

            timed_words = [
                word
                for word in words
                if "starttime" in word.attrib and "endtime" in word.attrib
            ]
            text = " ".join(
                word.text for word in words if word.tag == "w" and word.text
            )
            if not timed_words or not text:
                continue

            start = float(timed_words[0].attrib["starttime"])
            end = float(timed_words[-1].attrib["endtime"])
            text = re.sub(r"\s+([,.?!:;])", r"\1", text)
            timeline.append(Turn(start, end, speaker, text, act.attrib[XML_ID]))

    return sorted(timeline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-id", default=SUMMARY_ID)
    summary_id = parser.parse_args().summary_id

    summary = ET.parse(CORPUS / "abstractive" / f"{MEETING}.abssumm.xml")
    item = next(
        (
            sentence
            for sentence in summary.iter("sentence")
            if sentence.attrib[XML_ID] == summary_id
        ),
        None,
    )
    if item is None:
        parser.error(f"Summary item {summary_id} is missing from {MEETING}")
    print(f"Summary: {item.text}")

    linked_ids = {
        act_id for item_id, act_id in summary_links(MEETING) if item_id == summary_id
    }

    timeline = read_timeline()
    visible_turns = set()
    for index, (_, _, _, _, act_id) in enumerate(timeline):
        if act_id in linked_ids:
            first = max(0, index - CONTEXT_TURNS)
            stop = min(len(timeline), index + CONTEXT_TURNS + 1)
            visible_turns.update(range(first, stop))

    if not visible_turns:
        print("No timed dialogue linked to this summary item.")
        return

    previous = None
    for index in sorted(visible_turns):
        if previous is not None and index > previous + 1:
            print()
        start, end, speaker, text, act_id = timeline[index]
        marker = "linked" if act_id in linked_ids else "nearby"
        print(f"[{marker}] {start:.2f}–{end:.2f} s | Speaker {speaker}: {text}")
        previous = index


if __name__ == "__main__":
    main()
