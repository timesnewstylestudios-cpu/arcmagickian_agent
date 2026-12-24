"""Parser, validator, and canonical formatter for Sigil."""

import pytest

from arcmagickian.sigil import SigilError, format_document, parse, validate, validate_source
from arcmagickian.sigil.ast import ListNode, NumberNode, StringNode, SymbolNode

SAMPLE = """
; a small knowledge note
(sigil cat :is-a animal :unit "noun")
(correspond "gato" cat :lang es)
(fact (likes cat) :confidence 0.8 :source "notes" :agent research1)
(rule warm :when (likes ?x) :then (seeks-sun ?x))
(will nap :seek (rest cat) :done-when (file-exists "notes/nap.txt"))
(ritual review-note
  (research :text "Cats sleep.")
  ->
  (code_review :text "def f():\\n    pass"))
(propose
  (sigil kitten :is-a cat)
  :evidence (0.9)
  :by research1
  :reason "seen in the notes"
  :id p1)
"""


def test_parse_validate_and_round_trip():
    document = validate_source(SAMPLE)
    assert len(document.forms) == 7
    again = parse(format_document(document))
    assert again == document
    assert format_document(parse(format_document(document))) == format_document(document)


def test_comments_strings_numbers_variables_and_arrows():
    document = parse('(fact "a \\"quote\\"" -2 3.5 ?who -> tail)')
    form = document.forms[0]
    assert isinstance(form, ListNode)
    assert isinstance(form.items[1], StringNode)
    assert form.items[1].value == 'a "quote"'
    assert isinstance(form.items[2], NumberNode) and form.items[2].value == -2
    assert isinstance(form.items[3], NumberNode) and form.items[3].value == 3.5


def test_syntax_error_reports_line_and_column():
    with pytest.raises(SigilError, match=r"line 1, column 1: unclosed list"):
        parse("(sigil cat :is-a animal\n")
    with pytest.raises(SigilError, match=r"line 1, column"):
        parse('(fact "oops)')
    with pytest.raises(SigilError, match="unexpected"):
        parse("(fact @)")


def test_crlf_and_empty_document():
    document = validate_source("(sigil cat :is-a animal)\r\n(fact cat :confidence 1)\r\n")
    assert len(document.forms) == 2
    assert parse("") == parse(format_document(parse("")))


def test_semantic_errors():
    with pytest.raises(SigilError, match=":confidence"):
        validate_source("(fact cat :confidence 1.5)")
    with pytest.raises(SigilError, match=":lang"):
        validate_source('(correspond "gato" cat :lang "not a lang")')
    with pytest.raises(SigilError, match="->"):
        validate_source("(ritual r (research :text \"a\") (extract))")
    with pytest.raises(SigilError, match=":by"):
        validate_source('(propose (sigil kitten :is-a cat) :reason "x")')
    with pytest.raises(SigilError, match="unknown form"):
        validate(parse("(dance cat)"))
    with pytest.raises(SigilError, match="duplicate"):
        validate_source("(fact cat :agent a :agent b)")


def test_formatted_ritual_keeps_arrows():
    document = validate_source(
        '(ritual r (research :text "hi") -> (extract :fields (email)))'
    )
    text = format_document(document)
    assert "->" in text
    assert parse(text) == document
    head = document.forms[0]
    assert isinstance(head, ListNode)
    assert isinstance(head.items[0], SymbolNode)
