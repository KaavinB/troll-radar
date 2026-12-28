import json
import re
import xml.etree.ElementTree as ET

import pytest

from trollradar import facts
from trollradar.facts import FACTS_DIR, ROOT
from trollradar.live.explain import BANNED_WORDS

README = ROOT / "README.md"
ARCHITECTURE_MD = ROOT / "docs" / "architecture.md"
ARCHITECTURE_SVG = ROOT / "docs" / "architecture.svg"

LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")
NOT_A_FILE = re.compile(r"[a-z]+:|#")
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?")
PROJECT_NAME = re.compile(r"troll[ _-]?radar", re.IGNORECASE)
BUZZWORDS = (
    "elevate",
    "unlock",
    "empower",
    "supercharge",
    "seamless",
    "robust",
    "cutting-edge",
    "streamline",
    "revolutionize",
)


def local_links():
    documents = [README, *([ARCHITECTURE_MD] if ARCHITECTURE_MD.exists() else [])]
    return [
        pytest.param(document, target, id=f"{document.name}->{target}")
        for document in documents
        for target in sorted(set(LINK_TARGET.findall(document.read_text())))
        if not NOT_A_FILE.match(target)
    ]


def recorded(section):
    payload = json.loads((FACTS_DIR / f"{section}.json").read_text())
    return {fact["what"]: fact["value"] for fact in payload["facts"]}


def words_starting_with(prefixes, text):
    text = PROJECT_NAME.sub("", text).lower()
    return re.findall(rf"\b(?:{'|'.join(prefixes)})\w*", text)


def test_facts_md_matches_rendered_json():
    assert (ROOT / "FACTS.md").read_text() == facts.render()


@pytest.mark.parametrize(("document", "target"), local_links())
def test_readme_links_resolve(document, target):
    path = target.split("#")[0]

    assert (document.parent / path).exists()


def test_readme_headline_numbers_match_facts():
    backtest = recorded("m1-backtest")
    labels = recorded("m2-label-parity")
    drills = recorded("m3-drills")
    false_alarms = "False alarms when catching 50% of junk, us vs Wikipedia's AI"
    agreement = "Tag + undone by someone else within 48h vs junk: agreement"
    measured = {
        backtest["Random October edits scored by both"],
        backtest["PR-AUC, us"],
        backtest["PR-AUC, Wikipedia's AI"],
        *backtest[false_alarms].split(" vs "),
        f"{labels[agreement]:.1%}",
        str(drills["Crash drill: seconds from checker SIGKILL to caught up"]),
        str(drills["Crash drill: seconds from scorer SIGKILL to caught up"]),
        f"{drills['Replay drill: edits']:,}",
        str(drills["Replay drill: times faster than real time"]),
    }

    headline = README.read_text().split("## Headline results")[1].split("\n## ")[0]

    assert measured - set(NUMBER.findall(headline)) == set()


def test_readme_has_no_banned_words_or_buzzwords():
    assert words_starting_with((*BANNED_WORDS, *BUZZWORDS), README.read_text()) == []


def test_architecture_svg_is_valid_with_viewbox():
    svg = ARCHITECTURE_SVG.read_text()

    root = ET.fromstring(svg)

    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert len(root.get("viewBox", "").split()) == 4
    assert words_starting_with(BANNED_WORDS, svg) == []


def test_license_exists():
    assert "MIT License" in (ROOT / "LICENSE").read_text()


def test_http_user_agent_reads_contact_from_env(monkeypatch):
    from trollradar import http

    monkeypatch.delenv("TROLLRADAR_CONTACT", raising=False)
    assert http.user_agent() == http.DEFAULT_USER_AGENT
    assert "@" not in http.DEFAULT_USER_AGENT

    monkeypatch.setenv("TROLLRADAR_CONTACT", "  ops@example.com  ")
    assert "ops@example.com" in http.user_agent()
    with http.client() as c:
        assert c.headers["User-Agent"] == http.user_agent()
